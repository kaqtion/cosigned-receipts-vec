"""The simulation loop.

Several RSU zones, each with a churning pool of compute nodes and a scheduler that sees only
what a real scheduler could see. The environment is the only component holding ground truth:
which nodes are malicious, what they actually delivered, and when they will leave.

Order within a step matters and is deliberate:

    1. churn      - nodes arrive, and departures either move to another zone or exit
    2. ledger     - due writes commit, the agent's mirror refreshes on its own interval
    3. generate   - vehicles emit tasks
    4. assign     - the policy chooses, reading advertisements and the (stale) mirror
    5. settle     - completions, drops and timeouts produce co-signed receipts and evidence

Steps 2 and 5 are what make trust lag reality by design. A node that defects at t is not
visible as untrustworthy until its receipt commits and the mirror refreshes, which is the
window an attacker operates in.

Zones share one ledger or hold private ones, and that substitution is the whole
contribution-#3 ablation (D-20). Everything else is identical between the arms.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Sequence

from verisched import streams
from verisched.attackers import Behaviour, targets_car
from verisched.baselines import make_policy
from verisched.churn import NodePopulation
from verisched.config import SimConfig
from verisched.enums import AttackerKnowledge, Criticality, Outcome, TrustDim
from verisched.ledger import LedgerStats, OperatorLedgers, make_zone_ledgers
from verisched.metrics import MetricsCollector, RunResult, realised_reward
from verisched.nodes import ComputeNode
from verisched.policy import (KEEP, TRANSFER, CandidateView, DecisionContext,
                              SchedulingPolicy,
                              eligible_candidates)
from verisched.probation import ProbationPolicy
from verisched.probes import ProbeIssuer
from verisched.records import (Assignment, CompletionClaim, Receipt, RescheduleRecord,
                               ResourceCommitment)
from verisched.streams import RngStreams
from verisched.tasks import Task, TaskGenerator
from verisched.trust import evidence_from_receipt
from verisched.twin import DigitalTwin
from verisched.vehicles import RSU_FEATURES, Fleet, LinkModel, car_operator, graph_arrays
from verisched.zones import Zone, ZoneRouter

_ISOLATION_CHECK_INTERVAL_S = 0.1
_KEEPABLE = ("overdue", "vehicle_moved", "distrusted")
"""Reschedule triggers where waiting is still possible, so the agent may choose to keep the task
where it is (D-35). A node that has left cannot be waited for."""

_MAX_GRAPH_VEHICLES = 8
"""Cap on vehicles in one decision's graph: the requester and its seven nearest neighbours.
Measured, 16 cost 45% more update time than 8; contention that matters is local."""


@dataclass
class _TaskMeta:
    """Everything about a task that outlives any one attempt at running it (D-31)."""

    migrations: int = 0
    transfers: int = 0
    counted: bool = False
    """Counted once in the per-class denominators, however many times it is re-decided."""
    malicious_seen: bool = False
    targeted_seen: bool = False
    """Landed on an attacker that cheats this car's operator (equal to malicious_seen unless the
    attacker is operator-selective)."""
    migrating: bool = False
    """The next decision about this task is a migration, not a fresh assignment."""
    deciders: list = field(default_factory=list)
    energy_j: float = 0.0
    imbalance: float = 0.0


@dataclass
class _InFlight:
    task: Task
    assignment: Assignment
    node_id: Optional[str]
    behaviour: Behaviour
    deliver_at: float
    timeout_at: float
    spot_checked: bool
    local: bool = False
    operator_id: str = ""
    """Captured at assignment time, because a departed node is gone from the population by the
    time its orphaned task settles and still has to be attributable to its sponsor."""

    is_malicious: bool = False
    """Ground truth, for metrics only."""

    origin_zone: int = 0
    """Which zone scheduled it. Under agent-local trust, a task settled in another zone never
    reports back here - which is a cost of not sharing, and is measured."""

    compute_start: float = 0.0
    compute_done: float = 0.0
    memory_mb: float = 0.0
    covered: bool = False
    """A colluding verifier vouched for this result (D-33). Ground truth, for metrics only."""
    kept: set = field(default_factory=set)
    """Triggers the agent has already answered with KEEP, so they do not fire again (D-35)."""


class Simulation:
    def __init__(self, cfg: SimConfig, policy: Optional[SchedulingPolicy] = None,
                 policy_name: str = "mct", tracer: Optional[Callable] = None) -> None:
        self.cfg = cfg
        self.tracer = tracer
        """Optional callback(event_name, **fields). Used by the live demo to narrate a run
        event by event. None in every experiment, so it costs nothing there."""

        # One stream per subsystem (D-15), so a sweep over any one parameter leaves every
        # other subsystem's sequence untouched and comparisons are paired by construction.
        self.streams = RngStreams(cfg.seed)
        self._mobility_rng = self.streams.stream(streams.MOBILITY)
        self._attacker_rng = self.streams.stream(streams.ATTACKER)
        self._spot_check_rng = self.streams.stream(streams.SPOT_CHECK)
        self._vehicle_rng = self.streams.stream(streams.VEHICLES)
        self._churn_rng = self.streams.stream(streams.CHURN)
        self._hop_rng = self.streams.stream(streams.HOPS)
        self._routing_rng = self.streams.stream(streams.ROUTING)
        self._placement_rng = self.streams.stream(streams.NODE_PLACEMENT)

        # Vehicles on the ring road, and the radio model between them and the nodes (D-30).
        self.fleet = Fleet(cfg, self.streams.stream(streams.VEHICLE_MOTION))
        self.road = self.fleet.road
        self.links = LinkModel(cfg, self.road)
        self._meta: Dict[str, _TaskMeta] = {}
        self._incoming: List[tuple] = []
        """(ready_at, zone_id, task): transfers in transit over the backhaul (D-31)."""
        self._global_cache: tuple = (-1.0, None)
        self._dag_rng = self.streams.stream(streams.DAG)
        self.task_log: List[tuple] = []
        """(created_at, class, outcome, ever on a malicious node, ran on the car, response s or
        None, the car's energy in J) per finished task, so a run can be split into time windows -
        cold start against steady state (D-46)."""
        self._jobs: Dict[str, dict] = {}
        """Pipelines in progress (D-44): deadline, vehicle, steps done and released."""
        self.twin = DigitalTwin()
        """The RSUs' shared model of every node, from their own observations (D-44)."""
        self._rsu_cache: Dict[int, tuple] = {}
        self._serving: Dict[str, set] = {}
        """vehicle id -> node ids currently holding one of its tasks. What the graph encoder
        sees as contention between vehicles for the same node."""

        n_zones = max(1, cfg.zones.n_zones)
        ledgers = make_zone_ledgers(cfg, n_zones)
        self.zones: List[Zone] = []
        for zone_id in range(n_zones):
            operator = f"op{zone_id % cfg.churn.n_operators:02d}"
            self.zones.append(Zone(
                zone_id=zone_id,
                rsu_id=f"rsu-zone{zone_id}",
                rsu_operator=operator,
                pop=NodePopulation(cfg, self._churn_rng, zone_id=zone_id),
                gen=TaskGenerator(cfg, self.streams.stream(streams.TASKS),
                                  vehicle_prefix=f"z{zone_id}v"),
                policy=policy or make_policy(policy_name, cfg, self.streams),
                ledger=ledgers[zone_id],
                probe=ProbeIssuer(cfg, self.streams.stream(streams.PROBES),
                                  rsu_id=f"rsu-zone{zone_id}", zone_id=zone_id)
                if cfg.probes.enabled else None,
            ))
        self.router = ZoneRouter(self.zones, cfg.zones.move_probability, self._routing_rng)

        self.probation = ProbationPolicy(cfg)
        self.metrics = MetricsCollector(cfg, self.zones[0].policy.name)

        self.inflight: Dict[str, _InFlight] = {}
        self._first_attack_at: Dict[str, float] = {}
        self._isolated: set = set()
        self._graduated: set = set()
        self._promoted: set = set()
        self._awaiting_readmit: Dict[str, float] = {}
        self._last_isolation_check = -1e9

        # Consortium peers, one per sponsoring operator. Attestation has to cross an operator
        # boundary (D-12), so a receipt is filed by a peer that did not sponsor the node.
        self._peer_operators = [f"op{i:02d}" for i in range(cfg.churn.n_operators)]

        # Selfish vehicles withhold counter-signatures for work that was actually delivered.
        selection_rng = self.streams.stream(streams.VEHICLE_SELECTION)
        vehicle_ids = [
            f"{zone.vehicle_prefix}{i:03d}"
            for zone in self.zones for i in range(cfg.tasks.n_vehicles)
        ]
        count = round(cfg.vehicles.selfish_fraction * len(vehicle_ids))
        self._selfish_vehicles = set(selection_rng.sample(vehicle_ids, count)) if count else set()
        collusion_rng = self.streams.stream(streams.COLLUSION)
        count = round(cfg.vehicles.colluding_fraction * len(vehicle_ids))
        self._colluding_vehicles = set(collusion_rng.sample(vehicle_ids, count)) if count else set()
        self._vehicle_selection_rng, self._collusion_rng = selection_rng, collusion_rng
        if self.fleet.trace is not None:
            # The fixed ids above do not exist on a replayed road; its cars are drawn on arrival.
            self._selfish_vehicles, self._colluding_vehicles = set(), set()
        self._seen_vehicles: set = set()
        self._verifier_rng = self.streams.stream(streams.VERIFIER)
        self._timestamp_rng = self.streams.stream(streams.TIMESTAMPS)
        self._last_check_all_colluding = False
        self.witness = {"unsigned": 0, "unsigned_scored": 0, "fakes_blocked": 0, "fakes_passed": 0,
                        "fakes_unsigned": 0, "sybil_jobs": 0, "framed": 0}
        """Step 2 counters: receipts no independent RSU could co-sign, a colluding operator's
        fake successes stopped or let through, and fake jobs from attackers' own cars."""
        self._sybil_due: Dict[str, float] = {}
        self._pair_evidence: Dict[tuple, list] = {}
        self._rater_books: Dict[tuple, tuple] = {}
        self._credibility: Dict[str, tuple] = {}
        """(vehicle, node) -> times of positive evidence, for the ballot-stuffing cap (D-33)."""

        # Ground truth that outlives the population.
        self._was_malicious: Dict[str, bool] = {}

    def _register_arrivals(self) -> None:
        """Replayed cars are not known in advance, so whether one is selfish or colluding is
        drawn when it first appears, from the same streams the fixed fleet uses (D-39)."""
        for v in self.fleet.arrived:
            if v.vehicle_id in self._seen_vehicles:
                continue
            self._seen_vehicles.add(v.vehicle_id)
            if self._vehicle_selection_rng.random() < self.cfg.vehicles.selfish_fraction:
                self._selfish_vehicles.add(v.vehicle_id)
            if self._collusion_rng.random() < self.cfg.vehicles.colluding_fraction:
                self._colluding_vehicles.add(v.vehicle_id)
        self.fleet.arrived = []

    def _trace(self, event: str, **fields) -> None:
        if self.tracer is not None:
            self.tracer(event, **fields)

    # -- main loop ---------------------------------------------------------------------------

    @property
    def ledgers(self) -> List:
        """Distinct ledger objects. Under shared trust this is one; under local, one per zone."""
        seen, out = set(), []
        for zone in self.zones:
            if id(zone.ledger) not in seen:
                seen.add(id(zone.ledger))
                out.append(zone.ledger)
        return out

    def run(self) -> RunResult:
        cfg = self.cfg
        dt = cfg.step_dt
        now = 0.0

        for zone in self.zones:
            for node in zone.pop.seed_initial(now):
                self._place(node, zone)
                zone.ledger.register_node(node.node_id, node.operator_id, now)
                self._carry_in(zone, node)
                self._was_malicious[node.node_id] = node.is_malicious
        for ledger in self.ledgers:
            ledger.bootstrap(now)

        while now < cfg.horizon_s:
            for zone in self.zones:
                arrived, departed = zone.pop.step(now, dt)
                for node in arrived:
                    self._place(node, zone)
                    if not node.is_malicious and zone.ledger.operator_standing(node.operator_id) <= 0.0:
                        self.metrics.honest_refused += 1
                    zone.ledger.register_node(node.node_id, node.operator_id, now)
                    self._carry_in(zone, node)
                    self._was_malicious[node.node_id] = node.is_malicious
                    self._trace("join", now=now, zone=zone.zone_id, node=node,
                                returning=node.has_history_elsewhere)
                for node in departed:
                    self._handle_zone_exit(zone, node, now)

            for ledger in self.ledgers:
                ledger.tick(now)

            self.fleet.step(dt)
            self._register_arrivals()
            self._deliver_transfers(now)
            for zone in self.zones:
                if self.fleet.trace is not None:
                    # Replayed traffic (D-39): each zone's generator speaks for the cars in
                    # that zone right now, however many there are.
                    ids = [v.vehicle_id for v in self.fleet.in_zone(zone.zone_id)]
                    zone.pending.extend(self._pipelines(zone.gen.step(now, dt, ids), now))
                    continue
                # Every zone's generator draws in the same order as before D-30; only where
                # each task is *sent* changes. A vehicle's request goes to the RSU it is
                # currently driving past, not the one it started next to.
                for task in self._pipelines(zone.gen.step(now, dt), now):
                    target = self.fleet.zone_of(task.vehicle_id, zone.zone_id)
                    self.zones[target].pending.append(task)
            for zone in self.zones:
                # Probes go out before vehicle traffic so a stranger's challenge is not stuck
                # behind the real work it is not yet trusted with.
                self._issue_probes(zone, now, dt)
                self._assign_pending(zone, now)

            self._settle(now)
            self._check_migrations(now)
            self._sybil_jobs(now, dt)

            if now - self._last_isolation_check >= _ISOLATION_CHECK_INTERVAL_S:
                self._check_distrust(now)
                self._check_isolation(now)
                self._check_graduation(now)
                self._check_promotion(now)
                self._check_zone_hops(now)
                self._check_whitewash(now)
                self._check_readmission(now)
                self._last_isolation_check = now

            now += dt

        self._drain(now)
        # Relocations still waiting when the run ended are censored, not zero.
        self.metrics.relocations_not_readmitted = len(self._awaiting_readmit)
        return self.metrics.build(
            ledger=self._merged_ledger_stats(),
            mean_population=sum(z.pop.mean_population for z in self.zones),
            malicious_node_fraction=self._malicious_fraction(),
            arrivals=sum(z.pop.arrivals for z in self.zones),
            departures=sum(z.pop.departures for z in self.zones),
            rejected_receipts=sum(l.stats.rejected_receipts for l in self.ledgers),
            reencounter=self.router.stats,
            **self._probe_stats(),
            **self._dispute_outcomes(),
        )

    def _probe_stats(self) -> Dict[str, int]:
        issuers = [z.probe for z in self.zones if z.probe is not None]
        return {
            "probes_issued": sum(p.stats.issued for p in issuers),
            "probes_passed": sum(p.stats.passed for p in issuers),
            "probes_failed": sum(p.stats.failed for p in issuers),
            "probe_nodes": len({n for p in issuers for n in p.issued_to}),
        }

    def _malicious_fraction(self) -> float:
        active = [n for z in self.zones for n in z.pop.active.values()]
        return sum(1 for n in active if n.is_malicious) / len(active) if active else 0.0

    def _merged_ledger_stats(self) -> LedgerStats:
        """Sum across distinct ledgers, so the local arm's cost is reported in full rather
        than as one zone's share of it."""
        ledgers = self.ledgers
        if len(ledgers) == 1:
            return ledgers[0].stats
        merged = LedgerStats()
        for ledger in ledgers:
            st = ledger.stats
            merged.writes_submitted += st.writes_submitted
            merged.writes_committed += st.writes_committed
            merged.reads += st.reads
            merged.mirror_refreshes += st.mirror_refreshes
            merged.storage_bytes += st.storage_bytes
            merged.epochs_sealed += st.epochs_sealed
            merged.records_aggregated += st.records_aggregated
            merged.rejected_receipts += st.rejected_receipts
            merged.commit_delays.extend(st.commit_delays)
            merged.max_pending = max(merged.max_pending, st.max_pending)
        return merged

    def _dispute_outcomes(self) -> Dict[str, int]:
        ledgers = [l for l in self.ledgers if l.enabled]
        if not ledgers:
            return {}
        flagged_nodes, flagged_vehicles = set(), set()
        for ledger in ledgers:
            registry = ledger.dispute_registry  # type: ignore[attr-defined]
            flagged_nodes |= {nid for nid, rec in registry.nodes.items() if rec.flagged}
            flagged_vehicles |= {vid for vid, rec in registry.vehicles.items() if rec.flagged}
        return {
            "flagged_nodes": len(flagged_nodes),
            "flagged_honest_nodes": sum(
                1 for nid in flagged_nodes if not self._was_malicious.get(nid, False)
            ),
            "flagged_vehicles": len(flagged_vehicles),
            "flagged_selfish_vehicles": sum(
                1 for vid in flagged_vehicles if vid in self._selfish_vehicles
            ),
        }

    # -- zone transitions ----------------------------------------------------------------------

    def _handle_zone_exit(self, zone: Zone, node: ComputeNode, now: float) -> None:
        """A node left this zone. It either moves on under the same identity, or exits."""
        target = self.router.on_leave(zone, node, now)
        stranded = [f for f in self.inflight.values() if f.node_id == node.node_id]

        if target is not None and self.cfg.zones.handoff_in_flight:
            # The node drove into the next RSU's coverage still holding work. The task
            # survives and will be settled by whichever zone it is in when it finishes -
            # which under agent-local trust means the zone that *scheduled* it never learns
            # the outcome.
            self.router.stats.handoffs += len(stranded)
        else:
            mig = self.cfg.migration
            for flight in stranded:
                if (mig.enabled and mig.on_node_departure
                        and self._can_migrate(flight, now)):
                    # The node is gone; the task need not be (D-31). The node is scored for the
                    # non-delivery exactly as before, and the task is re-decided.
                    self._migrate(flight, now, "node_departed", Outcome.ORPHANED)
                else:
                    self._record(flight, Outcome.ORPHANED, now)

        if target is not None:
            self._trace("move", now=now, node=node, origin=zone.zone_id, target=target.zone_id)
            self._relocate(node, target, now, self._routing_rng)
            return
        self._trace("leave", now=now, node=node, zone=zone.zone_id)

        # Gone for good.
        for ledger in self.ledgers:
            if not ledger.enabled:
                continue
        if any(l.enabled for l in self.ledgers):
            if not node.is_malicious and node.node_id not in self._graduated:
                self.metrics.departed_probationary += 1
            if node.is_malicious and node.node_id in self._first_attack_at \
                    and node.node_id not in self._isolated:
                self.metrics.attackers_escaped += 1

    def _relocate(self, node: ComputeNode, target: Zone, now: float, rng) -> None:
        origin = self.zones[node.zone_id]
        origin.pop.active.pop(node.node_id, None)
        target.pop.adopt(node, now, rng)
        self._place(node, target)
        target.ledger.register_node(node.node_id, node.operator_id, now)

    def _place(self, node: ComputeNode, zone: Zone) -> None:
        """Park a node somewhere in the zone it just joined (D-30).

        Drawn from NODE_PLACEMENT, never from CHURN, so the node population is identical
        whether or not positions are used - and drawn unconditionally for the same reason.
        """
        offset = self._placement_rng.uniform(0.0, self.road.zone_length)
        memory = self._placement_rng.uniform(2048.0, 8192.0)
        charge = self._placement_rng.uniform(0.05, 1.0)
        if node.static:
            node.x_m = self.road.rsu_x(zone.zone_id)
        else:
            node.x_m = zone.zone_id * self.road.zone_length + offset
        # Memory and battery are drawn once, the first time a node is seen; a relocating node
        # brings what it had (D-32). Mains-powered servers keep the infinite defaults.
        if self.cfg.node_resources and not node.static and math.isinf(node.battery_capacity_j):
            node.memory_mb = memory
            node.battery_capacity_j = 200.0
            node.battery_j = 200.0 * charge
        elif self.cfg.node_resources and node.static and node.memory_mb >= 1e9:
            node.memory_mb = 32768.0

    def _check_zone_hops(self, now: float) -> None:
        """Adversarial mobility (D-22): an attacker that has been burned where it is moves on.

        Random mobility does not test what a shared ledger is for. This attacker defects until
        its trust in the current zone falls below the safety-critical floor, then relocates to
        a zone it has not served in - whitewashing without a new identity, which the operator
        anchor (D-05) does nothing to prevent because the identity never changes.

        It reads its own trust to decide, which is public by construction (D-08, K2). Under
        agent-local trust the destination starts it at the neutral prior; under a shared ledger
        its record is already there.
        """
        spec = self.cfg.tasks.classes[Criticality.SAFETY_CRITICAL]
        for zone in list(self.zones):
            if not zone.ledger.enabled:
                continue
            for node in list(zone.pop.active.values()):
                if not node.profile.hops or node.static:
                    continue
                if now - node.last_hop_at < self.cfg.attack.hop_cooldown_s:
                    continue
                own = zone.ledger.read_own_trust(node.node_id)
                if own is None or own.weighted(spec.trust_weights) >= spec.trust_floor:
                    continue
                unvisited = [z for z in self.zones if z.zone_id not in node.visited_zones]
                candidates = unvisited or [z for z in self.zones if z.zone_id != zone.zone_id]
                if not candidates:
                    continue
                target = self._hop_rng.choice(candidates)
                stranded = [f for f in self.inflight.values() if f.node_id == node.node_id]
                if self.cfg.zones.handoff_in_flight:
                    self.router.stats.handoffs += len(stranded)
                else:
                    for flight in stranded:
                        self._record(flight, Outcome.ORPHANED, now)
                node.last_hop_at = now
                self._relocate(node, target, now, self._hop_rng)
                self.router.stats.hops += 1
                # Start the readmission clock: how long until the destination trusts it with
                # safety-critical work again. A zero re-entry count only means something if
                # these mostly complete before the horizon (D-23).
                self._awaiting_readmit[node.node_id] = now

    def _check_whitewash(self, now: float) -> None:
        """An attacker whose record is now worse than a fresh one's re-registers under a new id
        (D-42). It reads its own trust, which is public (D-08)."""
        if not self.cfg.attack.whitewash:
            return
        spec = self.cfg.tasks.classes[Criticality.SAFETY_CRITICAL]
        prior = self.cfg.trust.prior
        for zone in self.zones:
            if not zone.ledger.enabled:
                continue
            for node in list(zone.pop.active.values()):
                if not node.is_malicious or node.static:
                    continue
                own = zone.ledger.read_own_trust(node.node_id)
                if own is None:
                    continue
                burned = own.violations > 0 or (
                    own.evidence_count >= 3 and own.weighted(spec.trust_weights) < prior)
                if not burned:
                    continue
                for flight in [f for f in self.inflight.values() if f.node_id == node.node_id]:
                    self._record(flight, Outcome.ORPHANED, now)
                fresh = zone.pop.rejoin(node, now, self._hop_rng)
                self._place(fresh, zone)
                zone.ledger.register_node(fresh.node_id, fresh.operator_id, now)
                self._was_malicious[fresh.node_id] = True
                self.metrics.whitewashes += 1

    # -- context, transfer and migration (D-30, D-31) -----------------------------------------

    def _zone_summaries(self, now: float) -> list:
        """One six-number summary per zone, for the centralised critic. Cached per step.

        Built from true state. That is legitimate for a centralised critic - it exists only
        during training and never influences an action at run time - and is the standard MAPPO
        arrangement. The actor never sees it.
        """
        cached_at, summaries = self._global_cache
        if cached_at == now and summaries is not None:
            return summaries
        inflight_by_zone: Dict[int, int] = {}
        for f in self.inflight.values():
            inflight_by_zone[f.origin_zone] = inflight_by_zone.get(f.origin_zone, 0) + 1
        summaries = []
        for zone in self.zones:
            queues = [n.queue_delay_s(now) for n in zone.pop.active.values()]
            summaries.append([
                len(queues) / 30.0,
                min(sum(queues) / len(queues), 1.0) if queues else 0.0,
                min(max(queues), 1.0) if queues else 0.0,
                len(self.fleet.in_zone(zone.zone_id)) / 20.0,
                inflight_by_zone.get(zone.zone_id, 0) / 100.0,
                len(zone.pending) / 20.0,
            ])
        self._global_cache = (now, summaries)
        return summaries

    def _global_state(self, zone: Zone, now: float) -> list:
        summaries = self._zone_summaries(now)
        cols = list(zip(*summaries))
        own = summaries[zone.zone_id]
        return own + [sum(c) / len(c) for c in cols] + [max(c) for c in cols]

    def _rsu_summary(self, zone: Zone, now: float) -> list:
        """What an RSU can observe about its own zone and share with a neighbour (D-35).

        Observable only - this reaches the actor, unlike the critic's global state. Node count,
        the share of nodes the ledger mirror would let near safety-critical work, the mean
        *claimed* queue (lies included, since that is what an RSU hears), backlog, vehicles.
        """
        cached = self._rsu_cache.get(zone.zone_id)
        if cached is not None and cached[0] == now:
            return cached[1]
        spec = self.cfg.tasks.classes[Criticality.SAFETY_CRITICAL]
        nodes = list(zone.pop.active.values())
        trusted, claimed = 0, 0.0
        for node in nodes:
            view = zone.ledger.read_trust(node.node_id) if zone.ledger.enabled else None
            if (view is not None and view.violations == 0
                    and view.weighted(spec.trust_weights)
                    >= self.cfg.feature_floor(Criticality.SAFETY_CRITICAL)):
                trusted += 1
            claimed += min(node.advertise(now).queue_delay_s, 1.0)
        k = max(1, len(nodes))
        summary = [len(nodes) / 30.0, trusted / k, claimed / k, len(zone.pending) / 20.0,
                   len(self.fleet.in_zone(zone.zone_id)) / 20.0]
        self._rsu_cache[zone.zone_id] = (now, summary)
        return summary

    def _rsu_vertices(self, zone: Zone, vehicle, now: float) -> tuple:
        """[own RSU, transfer-target RSU] rows and a mask. The target is the neighbour the
        vehicle is heading into; with a single zone there is none and its row is masked."""
        import numpy as np
        rows = np.zeros((2, RSU_FEATURES), dtype=np.float32)
        mask = np.zeros(2, dtype=bool)
        rows[0] = [1.0, 0.0] + self._rsu_summary(zone, now) + [0.0]
        mask[0] = True
        if vehicle is not None and self.road.has_neighbour(zone.zone_id, vehicle.heading):
            target = self.zones[self.road.neighbour(zone.zone_id, vehicle.heading)]
            hops = self.road.hops(zone.zone_id, target.zone_id)
            rows[1] = [0.0, 1.0] + self._rsu_summary(target, now) + [hops * self.road.backhaul * 100.0]
            mask[1] = True
        return rows, mask

    def _context(self, zone: Zone, task: Task, eligible: Sequence[CandidateView], now: float,
                 meta: _TaskMeta, can_keep: bool = False, reason: str = "",
                 overrun: float = 0.0) -> DecisionContext:
        mig = self.cfg.migration
        vehicle = self.fleet.get(task.vehicle_id)
        can_transfer = (mig.transfer_enabled and vehicle is not None
                        and self.road.has_neighbour(zone.zone_id, vehicle.heading)
                        and self.fleet.mobile and meta.transfers == 0 and not task.is_probe)
        remaining = task.deadline_at - now
        if not zone.policy.wants_graph or vehicle is None:
            return DecisionContext(None, None, None, remaining, meta.migrating, can_transfer,
                                   can_keep=can_keep, reason=reason, overrun=overrun)
        nearby = [v for v in self.fleet.in_zone(zone.zone_id) if v is not vehicle]
        nearby.sort(key=lambda v: abs(self.road.offset(vehicle.x_m, v.x_m)))
        vehicles = [vehicle] + nearby[:_MAX_GRAPH_VEHICLES - 1]
        nodes = [zone.pop.active[c.node_id] for c in eligible]
        contact = [c.predicted_contact_s for c in eligible]
        vfeat, edges = graph_arrays(self.links, vehicles, nodes, contact, self._serving, now,
                                    task.deadline_s, pad_to=_MAX_GRAPH_VEHICLES)
        rsus, rsu_mask = self._rsu_vertices(zone, vehicle, now)
        return DecisionContext(vfeat, edges, self._global_state(zone, now), remaining,
                               meta.migrating, can_transfer, rsus=rsus, rsu_mask=rsu_mask,
                               can_keep=can_keep, reason=reason, overrun=overrun)

    def _transfer(self, zone: Zone, task: Task, now: float, meta: _TaskMeta) -> None:
        """Hand the task to the agent of the zone the vehicle is heading into (D-31)."""
        vehicle = self.fleet.get(task.vehicle_id)
        heading = vehicle.heading if vehicle is not None else 1
        target = self.road.neighbour(zone.zone_id, heading)
        meta.transfers += 1
        self.metrics.transfers += 1
        self._incoming.append((now + self.road.backhaul, target, task))
        self._trace("transfer", now=now, task=task, origin=zone.zone_id, target=target)

    def _deliver_transfers(self, now: float) -> None:
        if not self._incoming:
            return
        waiting = []
        for ready_at, zone_id, task in self._incoming:
            if ready_at <= now:
                self.zones[zone_id].pending.append(task)
            else:
                waiting.append((ready_at, zone_id, task))
        self._incoming = waiting

    def _can_migrate(self, flight: _InFlight, now: float) -> bool:
        mig = self.cfg.migration
        if not mig.enabled or flight.local or flight.task.is_probe or flight.node_id is None:
            return False
        meta = self._meta.get(flight.task.task_id)
        if meta is None or meta.migrations >= mig.max_migrations:
            return False
        return (flight.task.deadline_at - now) > mig.min_remaining_fraction * flight.task.deadline_s

    def _check_migrations(self, now: float) -> None:
        """Overdue and vehicle-moved triggers, checked every step (D-31)."""
        mig = self.cfg.migration
        if not mig.enabled:
            return
        for flight in list(self.inflight.values()):
            if flight.deliver_at <= now or not self._can_migrate(flight, now):
                continue
            if mig.on_vehicle_moved and self.fleet.mobile and now < flight.compute_start:
                if ("vehicle_moved" not in flight.kept and self.fleet.zone_of(
                        flight.task.vehicle_id, flight.origin_zone) != flight.origin_zone):
                    # Not started yet, and the vehicle has left: let its new zone decide.
                    self._reschedule(flight, now, "vehicle_moved", None)
                    continue
            a = flight.assignment
            if (mig.on_overdue and "overdue" not in flight.kept
                    and now > a.assigned_at + mig.overdue_factor * a.promised_completion_s):
                # No result by well over what the node itself promised. From outside this is
                # what an overloaded node looks like, and what a dropped task looks like.
                self._reschedule(flight, now, "overdue", Outcome.DROPPED)

    def _check_distrust(self, now: float) -> None:
        """A node whose attested trust has fallen below the task's floor since it was assigned
        loses the task (D-31). Asks the real eligibility gate, as everything else does."""
        mig = self.cfg.migration
        if not (mig.enabled and mig.on_distrust):
            return
        for flight in list(self.inflight.values()):
            if (flight.deliver_at <= now or "distrusted" in flight.kept
                    or not self._can_migrate(flight, now)):
                continue
            zone = self._zone_of(flight.node_id)
            if zone is None or not zone.ledger.enabled:
                continue
            self._acting_for(flight.task.vehicle_id)
            view = CandidateView(
                node_id=flight.node_id or "",
                advert=flight.assignment.commitment,
                trust=zone.ledger.read_trust(flight.node_id or "", flight.task.criticality),
                predicted_contact_s=math.inf,
                dispute_flagged=zone.ledger.read_dispute_flag(flight.node_id or ""),
            )
            self._acting_for(None)
            if not eligible_candidates(flight.task, [view], self.cfg):
                self._reschedule(flight, now, "distrusted", None)

    def _reschedule(self, flight: _InFlight, now: float, reason: str,
                    verdict: Optional[Outcome]) -> None:
        """A trigger fired on a running task. Rules detect it; the agent decides what to do.

        A learning agent is asked *before* anything is cancelled, with the running node left
        out of the candidates and KEEP available - because the measured failure of rule-driven
        migration (D-31) was moving tasks that would have come back, and only something that
        weighs restart cost against waiting can avoid that. Heuristics keep the rule: a fired
        trigger always moves the task, exactly as before D-35.
        """
        task = flight.task
        zone = self.zones[self.fleet.zone_of(task.vehicle_id, flight.origin_zone)]
        if reason not in _KEEPABLE or not zone.policy.wants_graph:
            self._migrate(flight, now, reason, verdict)
            return
        meta = self._meta.setdefault(task.task_id, _TaskMeta())
        a = flight.assignment
        overrun = (now - a.assigned_at) / max(a.promised_completion_s, 1e-6)
        meta.migrating = True
        self._acting_for(task.vehicle_id)
        choice, eligible = self._decide(zone, task, now, meta, exclude=flight.node_id,
                                        can_keep=True, reason=reason, overrun=overrun)
        self._acting_for(None)
        meta.migrating = False
        if choice is KEEP:
            flight.kept.add(reason)
            self.metrics.kept[reason] = self.metrics.kept.get(reason, 0) + 1
            self._trace("keep", now=now, task=task, node_id=flight.node_id, reason=reason)
            return
        self._cancel(flight, now, reason, verdict, zone.zone_id)
        self._acting_for(task.vehicle_id)
        self._act(zone, task, now, meta, choice, eligible)
        self._acting_for(None)

    def _migrate(self, flight: _InFlight, now: float, reason: str,
                 verdict: Optional[Outcome]) -> None:
        """Cancel the running attempt and queue the task to be re-decided next step."""
        target = self.fleet.zone_of(flight.task.vehicle_id, flight.origin_zone)
        self._cancel(flight, now, reason, verdict, target)
        meta = self._meta.setdefault(flight.task.task_id, _TaskMeta())
        meta.migrating = True
        self.zones[target].pending.append(flight.task)

    def _cancel(self, flight: _InFlight, now: float, reason: str,
                verdict: Optional[Outcome], target: int) -> None:
        """Take a running task off its node and file the rescheduling record.

        ``verdict`` is the outcome the old node is scored for, or None when the move says
        nothing about the node (the vehicle moved, or trust fell for other reasons). Where
        there is one, it goes through the ordinary receipt path, so the evidence is exactly
        what a non-delivery would have produced.
        """
        task = flight.task
        self.inflight.pop(task.task_id, None)
        self._release_vehicle(flight)
        settling = self._zone_of(flight.node_id) or self.zones[flight.origin_zone]
        node = settling.pop.active.get(flight.node_id or "")
        if verdict is not None:
            self._record_attempt(flight, verdict, now)
        elif node is not None:
            node.release()
            node.memory_used_mb = max(0.0, node.memory_used_mb - flight.memory_mb)
        if node is not None and abs(node.queue_free_at - flight.compute_done) < 1e-9:
            # It was the last thing queued: give the capacity back.
            node.queue_free_at = max(now, flight.compute_start)

        meta = self._meta.setdefault(task.task_id, _TaskMeta())
        meta.migrations += 1
        settling.ledger.record_reschedule(RescheduleRecord(
            task_id=task.task_id, from_node=flight.node_id or "", rsu_id=settling.rsu_id,
            reason=reason, at=now, to_zone=target,
        ), now)
        self.metrics.migrations[reason] = self.metrics.migrations.get(reason, 0) + 1
        self._trace("migrate", now=now, task=task, node_id=flight.node_id, reason=reason,
                    target=target)

    def _zone_of(self, node_id: Optional[str]) -> Optional[Zone]:
        for zone in self.zones:
            if node_id in zone.pop.active:
                return zone
        return None

    # -- assignment ---------------------------------------------------------------------------

    def _candidate_views(self, zone: Zone, now: float,
                         criticality: Optional[Criticality] = None,
                         vehicle_id: Optional[str] = None) -> List[CandidateView]:
        """Build what this zone's scheduler is allowed to see. Only nodes in its own coverage,
        and never the node's true state.

        Under class segmentation the views are class-specific, so the same candidate looks
        different to a safety-critical decision than to a best-effort one - which is the point.
        Views are therefore built per task rather than once per tick.
        """
        noise = self.cfg.churn.contact_prediction_noise
        vehicle = self.fleet.get(vehicle_id) if vehicle_id else None
        views = []
        for node in zone.pop.active.values():
            contact = node.predicted_contact_s(now, self._mobility_rng, noise)
            # The node quotes the link it actually has to *this* vehicle, and the scheduler
            # sees that link as the edge between them (D-30).
            link = None
            if vehicle is not None:
                link = self.links.link(vehicle, node, now, node_contact_s=contact)
            views.append(
                CandidateView(
                    node_id=node.node_id,
                    advert=node.advertise(now, link).as_claim(),
                    trust=zone.ledger.read_trust(node.node_id, criticality),
                    predicted_contact_s=contact,
                    # Read separately from trust, never folded into it (D-16).
                    dispute_flagged=zone.ledger.read_dispute_flag(node.node_id),
                    link=link,
                    twin=self.twin.view(node.node_id, node._last_advert.cpu_ghz
                                        if node._last_advert else node.cpu_ghz),
                )
            )
            # Achieved re-encounter, measured on ground truth: how much of what this zone is
            # choosing between has served somewhere else.
            self.router.stats.candidate_observations += 1
            if node.has_history_elsewhere:
                self.router.stats.candidates_with_history += 1
        return views

    def _issue_probes(self, zone: Zone, now: float, dt: float) -> None:
        """Hand out RSU challenge tasks to strangers (D-27).

        Probes deliberately bypass ``eligible_candidates``. That is not a hole in the gate - it
        is the point. The gate exists to keep a stranger away from a *vehicle's* safety-critical
        work; a probe carries no vehicle's work, so the risk of giving one to an unproven node
        is the RSU's own wasted capacity and nothing else. Routing them through the gate would
        reproduce exactly the deadlock this is here to break: ineligible, therefore unscored,
        therefore permanently ineligible.
        """
        if zone.probe is None or not zone.ledger.enabled:
            return
        views = self._candidate_views(zone, now, Criticality.SAFETY_CRITICAL)
        for task, node_id in zone.probe.step(now, dt, views):
            choice = next((v for v in views if v.node_id == node_id), None)
            if choice is None or node_id not in zone.pop.active:
                continue
            self._assign_to_node(zone, task, choice, now)
            self._trace("probe", now=now, task=task, zone=zone.zone_id, node_id=node_id,
                        issued=zone.probe.issued_to.get(node_id, 0))

    def _assign_pending(self, zone: Zone, now: float) -> None:
        if not zone.pending:
            return
        tasks, zone.pending = zone.pending, []
        for task in tasks:
            meta = self._meta.setdefault(task.task_id, _TaskMeta())
            self._acting_for(task.vehicle_id)
            choice, eligible = self._decide(zone, task, now, meta)
            meta.migrating = False
            self._act(zone, task, now, meta, choice, eligible)
            self._acting_for(None)

    def _carry_in(self, zone: Zone, node: ComputeNode) -> None:
        """A returning helper brings its previous session's record (Step 2 carry-over)."""
        if not node.carried or not zone.ledger.enabled:
            return
        stores = getattr(zone.ledger, "by_operator", {"": zone.ledger})
        for key, state in node.carried.items():
            if key in stores:
                stores[key].carry(state)

    def _sybil_jobs(self, now: float, dt: float) -> None:
        """Attackers' own cars send them small urgent jobs that they serve perfectly (Step 2).

        Modelled at the evidence level: the delivery is real and on time, every witness signs,
        so each job is a clean receipt. It goes through the same per-pair cap as any car's."""
        attack = self.cfg.attack
        kinds = attack.mix or (attack,)
        if not any(k.sybil_cars for k in kinds):
            return
        for zone in self.zones:
            for node in zone.pop.active.values():
                k = node.profile.cfg.sybil_cars if node.is_malicious else 0
                if not k:
                    continue
                owner = node.node_id.split('~')[0]
                due = self._sybil_due.get(owner, 0.0) + node.profile.cfg.sybil_rate * dt
                while due >= 1.0:
                    due -= 1.0
                    sent = self.witness["sybil_jobs"] = self.witness["sybil_jobs"] + 1
                    car = f"sybil-{owner}-{sent % k}"
                    evidence = {TrustDim.AVAILABILITY: 1.0, TrustDim.TIMELINESS: 1.0,
                                TrustDim.HONESTY: 1.0}
                    self._acting_for(car)
                    evidence = self._cap_pair_evidence(car, node.node_id, evidence, now)
                    if evidence:
                        zone.ledger.update_trust(node.node_id, evidence, observed_at=now, now=now,
                                                 criticality=Criticality.SAFETY_CRITICAL)
                    self._acting_for(None)
                self._sybil_due[owner] = due

    def _acting_for(self, vehicle_id: Optional[str]) -> None:
        """Under per-operator trust, route ledger reads and writes to this car's operator."""
        if isinstance(self.zones[0].ledger, OperatorLedgers):
            self.zones[0].ledger.requester = (
                car_operator(vehicle_id, self.cfg.churn.n_operators) if vehicle_id else None)

    def _decide(self, zone: Zone, task: Task, now: float, meta: "_TaskMeta",
                exclude: Optional[str] = None, can_keep: bool = False, reason: str = "",
                overrun: float = 0.0) -> tuple:
        """Ask the zone's agent. Shared by fresh tasks, transfers and reschedules, so every
        kind of decision goes through the same gate and the same policy (D-35)."""
        views = self._candidate_views(zone, now, task.criticality, task.vehicle_id)
        if exclude is not None:
            views = [v for v in views if v.node_id != exclude]
        eligible = eligible_candidates(task, views, self.cfg)
        self._trace("task", now=now, task=task, zone=zone.zone_id,
                    n_candidates=len(views), n_eligible=len(eligible))
        choice = None
        if eligible or can_keep:
            context = self._context(zone, task, eligible, now, meta, can_keep=can_keep,
                                    reason=reason, overrun=overrun)
            choice = zone.policy.select(task, eligible, now, context=context)
            if zone.policy not in meta.deciders:
                meta.deciders.append(zone.policy)
        if choice is KEEP and not can_keep:
            choice = None
        return choice, eligible

    def _act(self, zone: Zone, task: Task, now: float, meta: "_TaskMeta", choice,
             eligible) -> None:
        if choice is TRANSFER:
            self._transfer(zone, task, now, meta)
        elif choice is None:
            self._execute_locally(zone, task, now, no_eligible=not eligible)
        else:
            self._assign_to_node(zone, task, choice, now)

    def _assign_to_node(self, zone: Zone, task: Task, choice: CandidateView, now: float) -> None:
        cfg = self.cfg
        node = zone.pop.active[choice.node_id]
        spec = cfg.tasks.classes[task.criticality]

        # A K2 attacker reads its own public reputation before deciding whether it has the
        # margin to defect. That the ledger is readable is a property of the design, not a leak.
        self_trust = None
        own = zone.ledger.read_own_trust(node.node_id)
        if own is not None:
            self_trust = own.weighted(spec.trust_weights)
        targeted = node.is_malicious and now >= node.honest_until and (not task.vehicle_id or targets_car(
            node.profile.cfg, node.operator_id,
            car_operator(task.vehicle_id, cfg.churn.n_operators), now, cfg.churn.n_operators))
        behaviour = node.profile.behaviour(
            task.criticality, now, self._attacker_rng, self_trust, spec.trust_floor, targeted
        )

        commitment = choice.advert
        promised = commitment.estimated_completion_s(task)

        # The true link: now for the upload, and wherever the vehicle has driven to by the
        # time the result comes back (D-30). With mobility off both are the node's fixed RSU
        # link, which is exactly the pre-D-30 arithmetic.
        vehicle = self.fleet.get(task.vehicle_id)
        up = self.links.link(vehicle, node, now)
        uplink = task.input_mb * 8.0 / up.bandwidth_mbps + up.latency_s
        service = node.service_time_s(task, behaviour.delay_factor)
        # Load imbalance (D-32): how far above the zone's mean backlog the chosen node was,
        # measured on true queues because the reward is built from what actually happened.
        backlogs = [n.queue_delay_s(now) for n in zone.pop.active.values()]
        mean_backlog = sum(backlogs) / len(backlogs) if backlogs else 0.0
        imbalance = min(2.0, max(0.0, node.queue_delay_s(now) - mean_backlog) / task.deadline_s)
        self.twin.on_assign(node.node_id, task.task_id, task.compute_mcycles, now,
                            uplink + task.result_mb * 8.0 / up.bandwidth_mbps + up.latency_s)
        compute_done = node.enqueue(now + uplink, service)
        compute_start = compute_done - service
        node.memory_used_mb += task.memory_mb
        if cfg.node_resources:
            node.spend_energy(task, cfg.vehicles.kappa)
        down = self.links.link(vehicle, node, now, at=compute_done)
        downlink = task.result_mb * 8.0 / down.bandwidth_mbps + down.latency_s
        deliver_at = math.inf if behaviour.drop else compute_done + downlink
        if vehicle is not None:
            vehicle.inflight += 1
            self._serving.setdefault(vehicle.vehicle_id, set()).add(node.node_id)

        self._last_check_all_colluding = False
        spot_checked = self._maybe_spot_check(zone, task, choice, node, now)
        assignment = Assignment(
            task_id=task.task_id,
            node_id=node.node_id,
            vehicle_id=task.vehicle_id,
            rsu_id=zone.rsu_id,
            assigned_at=now,
            deadline_at=task.deadline_at,
            commitment=commitment,
            promised_completion_s=promised,
            spot_checked=spot_checked,
        )
        # The claim relied upon is written to the ledger, which is what makes a later
        # commitment-versus-receipt comparison provable rather than hearsay.
        zone.ledger.commit_resources(commitment, now)
        zone.ledger.assign_task(assignment, now)

        self.inflight[task.task_id] = _InFlight(
            task=task,
            assignment=assignment,
            node_id=node.node_id,
            behaviour=behaviour,
            deliver_at=deliver_at,
            # A pipeline step inherits only what is left of its job's deadline; it is timed out
            # on the class deadline instead, so a late step is late rather than lost (D-44).
            timeout_at=task.created_at + (max(task.deadline_s, spec.deadline_s) if task.job_id
                                          else task.deadline_s) * cfg.tasks.delivery_timeout_factor,
            spot_checked=spot_checked,
            operator_id=node.operator_id,
            is_malicious=node.is_malicious,
            origin_zone=zone.zone_id,
            compute_start=compute_start,
            compute_done=compute_done,
            memory_mb=task.memory_mb,
            covered=(spot_checked and node.is_malicious and self._last_check_all_colluding),
        )
        meta = self._meta.setdefault(task.task_id, _TaskMeta())
        meta.imbalance = imbalance
        # The vehicle's own energy: transmitting the input (D-32).
        meta.energy_j += cfg.vehicles.tx_power_w * (task.input_mb * 8.0 / up.bandwidth_mbps)
        self._trace("assign", now=now, task=task, node=node, zone=zone.zone_id,
                    claimed_s=promised, trust=choice.trust, deliver_at=deliver_at,
                    behaviour=behaviour)
        if not task.is_probe:
            # Probes carry no vehicle's work, so counting them as safety-critical traffic
            # would inflate the denominator of every headline rate and let the probe rate
            # silently move results that are supposed to be about real tasks.
            #
            # A task is counted once however many times it is re-decided (D-31). If any of its
            # attempts lands on a malicious node it counts as exposed, once.
            meta.targeted_seen = meta.targeted_seen or targeted
            if not meta.counted:
                self.metrics.on_assign(task.criticality, node.is_malicious)
                meta.counted = True
                meta.malicious_seen = node.is_malicious
            elif node.is_malicious and not meta.malicious_seen:
                self.metrics.per_class[task.criticality].to_malicious += 1
                meta.malicious_seen = True
        self.router.stats.assignments += 1
        if node.has_history_elsewhere:
            self.router.stats.assignments_to_returning += 1

        if task.is_safety_critical and node.is_malicious and not task.is_probe:
            first_attack = self._first_attack_at.get(node.node_id)
            self.metrics.record_exposure({
                "node_id": node.node_id,
                "at": now,
                "has_record": choice.trust is not None,
                "weighted_trust": (
                    choice.trust.weighted(spec.trust_weights) if choice.trust else None
                ),
                "uncertainty": choice.uncertainty,
                "evidence_count": choice.trust.evidence_count if choice.trust else 0,
                "violations": choice.violations,
                "dispute_flagged": choice.dispute_flagged,
                "had_attacked": first_attack is not None,
                "since_first_attack": (now - first_attack) if first_attack is not None else None,
                "visibility_lag": zone.ledger.time_to_visibility if zone.ledger.enabled else 0.0,
                "returning": node.has_history_elsewhere,
                "zone": zone.zone_id,
                # The whitewashing measure: safety-critical work reaching a node that has
                # already been caught somewhere. Under a shared ledger this should be ~0.
                "already_isolated": node.node_id in self._isolated,
                "hops": node.profile.hops,
            })
        if node.is_malicious and behaviour.is_attack:
            self._first_attack_at.setdefault(node.node_id, now)

    def _execute_locally(self, zone: Zone, task: Task, now: float,
                         no_eligible: bool = False) -> None:
        """No eligible candidate. The task still has to run, so it runs on the vehicle's own
        unit — slowly. This is what stops a strict trust floor from looking free."""
        service = task.compute_mcycles / (self.cfg.obu_cpu_ghz * 1000.0)
        meta = self._meta.setdefault(task.task_id, _TaskMeta())
        f_hz = self.cfg.obu_cpu_ghz * 1e9
        meta.energy_j += self.cfg.vehicles.kappa * f_hz * f_hz * task.compute_mcycles * 1e6
        self.inflight[task.task_id] = _InFlight(
            task=task,
            assignment=Assignment(
                task_id=task.task_id,
                node_id="local",
                vehicle_id=task.vehicle_id,
                rsu_id=zone.rsu_id,
                assigned_at=now,
                deadline_at=task.deadline_at,
                commitment=ResourceCommitment("local", now, self.cfg.obu_cpu_ghz, 0.0, 0.0, 1e9),
                promised_completion_s=service,
            ),
            node_id=None,
            behaviour=Behaviour(),
            deliver_at=now + service,
            timeout_at=now + service + 1.0,
            spot_checked=False,
            local=True,
            origin_zone=zone.zone_id,
        )
        if not meta.counted:
            self.metrics.on_local(task.criticality, no_eligible=no_eligible)
            meta.counted = True
        self._trace("onboard", now=now, task=task, zone=zone.zone_id, no_eligible=no_eligible)

    def _maybe_spot_check(self, zone: Zone, task: Task, choice: CandidateView,
                          node: ComputeNode, now: float) -> bool:
        """Duplicate a sampled fraction p of tasks to a high-trust node (section 5).

        Correctness is the one dimension that cannot be established for free, and the cost is
        real: the verifier's capacity is consumed here, not hand-waved.
        """
        cfg = self.cfg
        if task.is_probe:
            # The RSU issued this task because it already holds the answer. Correctness is
            # verified by comparison against that stored reference, so no second node executes
            # it and no capacity is consumed. This is the whole economic argument for probes:
            # the dimension that normally costs a duplicate execution becomes free, and it
            # becomes free precisely for the nodes that have least of it.
            return True
        if cfg.spot_check_rate <= 0.0 or not zone.ledger.enabled:
            return False
        rate = self.probation.spot_check_rate(
            None if choice.trust is None else choice.trust.uncertainty
        )
        if self._spot_check_rng.random() >= rate:
            return False

        spec = cfg.tasks.classes[task.criticality]
        pool = [
            n for n in zone.pop.active.values()
            if n.node_id != node.node_id and zone.ledger.read_trust(n.node_id) is not None
        ]
        disputes = cfg.disputes
        if disputes.verifier_selection == "random":
            # Never the subject's own operator, which could simply vouch for its own node.
            pool = [n for n in pool if n.operator_id != node.operator_id]
        if not pool:
            return False
        if disputes.verifier_selection == "random":
            chosen = self._verifier_rng.sample(pool, min(disputes.verifiers, len(pool)))
        else:
            ranked = sorted(pool, key=lambda n: zone.ledger.read_trust(n.node_id)  # type: ignore[union-attr]
                            .weighted(spec.trust_weights), reverse=True)
            chosen = ranked[:disputes.verifiers]
        for verifier in chosen:
            cost = verifier.service_time_s(task)
            verifier.enqueue(now, cost)
            self.metrics.spot_check_cost_s += cost
        self.metrics.spot_checks += 1
        # A corrupted result passes a check only if *every* verifier is in the ring (D-33).
        self._last_check_all_colluding = (
            cfg.attack.collusion and all(v.is_malicious for v in chosen)
        )
        return True

    # -- settlement ---------------------------------------------------------------------------

    def _settle(self, now: float) -> None:
        done = [f for f in self.inflight.values() if f.deliver_at <= now or now >= f.timeout_at]
        for flight in done:
            delivered = flight.deliver_at <= now
            self._record(flight, self._classify(flight, delivered), now)

    def _classify(self, flight: _InFlight, delivered: bool) -> Outcome:
        if not delivered:
            return Outcome.DROPPED
        if flight.behaviour.corrupt:
            return Outcome.CORRUPTED
        return Outcome.COMPLETED if flight.deliver_at <= flight.task.deadline_at else Outcome.LATE

    def _attestor_for(self, zone: Zone, operator_id: str, node_id: str,
                      force_peer: bool = False) -> tuple:
        """Pick a consortium peer that can independently attest this node's work.

        The settling zone's own RSU does it unless it sponsored the node or *is* the node.
        That second case is the RSU-attached server one, and it survives a handoff: after a
        move the settling zone is not the assigning zone, and the invariant is checked against
        whichever RSU is actually filing the receipt.
        """
        # force_peer covers probes: there the settling RSU is also the *requester*, so
        # letting it attest as well would put issuing, counter-signing and attesting in one
        # operator's hands. Two independent parties is the invariant, and a probe must not be
        # the one case that quietly drops to one.
        mode = self.cfg.disputes.attestation
        if not force_peer and node_id != zone.rsu_id and (
                operator_id != zone.rsu_operator or mode == "off"):
            return zone.rsu_id, zone.rsu_operator
        if mode == "local" and not force_peer:
            return None, None
        for peer_operator in self._peer_operators:
            if peer_operator != operator_id:
                return f"rsu-{peer_operator}", peer_operator
        raise RuntimeError(
            f"no independent attestor available for {node_id}: the consortium needs at least "
            f"two operators for attestation to cross an operator boundary"
        )

    def _record(self, flight: _InFlight, outcome: Outcome, now: float) -> None:
        task = flight.task
        self.inflight.pop(task.task_id, None)
        self._release_vehicle(flight)
        delivered = outcome.delivered
        response_s = (flight.deliver_at - task.created_at) if delivered else None

        self._trace("settle", now=now, task=task, outcome=outcome, response_s=response_s,
                    node_id=flight.node_id, malicious=flight.is_malicious, local=flight.local)
        if task.is_probe:
            # A probe was never offered to the policy, so it gets no reward and no outcome
            # callback: crediting the learner for a decision the issuer made would teach it
            # from actions it did not take. It still produces ledger evidence, which is the
            # only thing a probe was ever for.
            issuer = self.zones[flight.origin_zone].probe
            if issuer is not None:
                issuer.on_settled(passed=outcome is Outcome.COMPLETED)
        else:
            self._finish_task(flight, outcome, response_s)

        if flight.local or flight.node_id is None:
            return
        self._record_attempt(flight, outcome, now)

    def _finish_task(self, flight: _InFlight, outcome: Outcome,
                     response_s: Optional[float]) -> None:
        """The task is over for good: count it and pay every agent that decided it."""
        task = flight.task
        meta = self._meta.pop(task.task_id, _TaskMeta())
        self.metrics.on_settle(task.criticality, outcome, response_s)
        self.task_log.append((task.created_at, task.criticality.value, outcome.value,
                              meta.malicious_seen, flight.local, response_s, meta.energy_j,
                              meta.targeted_seen))
        local_j = self.cfg.vehicles.kappa * (self.cfg.obu_cpu_ghz * 1e9) ** 2 \
            * task.compute_mcycles * 1e6
        energy = meta.energy_j / local_j if local_j > 0 else 0.0
        reward = realised_reward(self.cfg, task.criticality, outcome, response_s or 0.0,
                                 energy=energy, imbalance=meta.imbalance,
                                 migrations=meta.migrations)
        self.metrics.add_reward(task.criticality, reward)
        self.metrics.vehicle_energy_j.append(meta.energy_j)
        if not flight.local:
            self.metrics.imbalance.append(meta.imbalance)
        if meta.migrations and outcome is Outcome.COMPLETED:
            self.metrics.rescued += 1
        # Route the realised outcome back to every agent that made a call about this task -
        # the one that assigned it, and any that transferred or migrated it (D-31).
        deciders = meta.deciders or [self.zones[flight.origin_zone].policy]
        for policy in deciders:
            policy.on_outcome(task.task_id, reward)
        if task.job_id:
            self._advance_pipeline(task, outcome, flight.deliver_at)

    # -- pipelines (D-44) ----------------------------------------------------------------------

    _DAG = {"detect": (), "track": ("detect",), "map": ("detect",), "fuse": ("track", "map")}

    def _pipelines(self, tasks: List[Task], now: float) -> List[Task]:
        """Turn a share of efficiency jobs into the first step of a pipeline."""
        dag = self.cfg.dag
        if not dag.enabled:
            return tasks
        out = []
        for task in tasks:
            if task.criticality is Criticality.EFFICIENCY and self._dag_rng.random() < dag.share:
                self._jobs[task.task_id] = {"deadline_at": task.deadline_at, "done": set(),
                                            "released": {"detect"}, "vehicle": task.vehicle_id,
                                            "zone": 0, "failed": False}
                self.metrics.dag_jobs += 1
                task = self._stage(task.task_id, "detect", task.vehicle_id, now)
            out.append(task)
        return out

    def _stage(self, job_id: str, stage: str, vehicle_id: str, now: float) -> Task:
        spec = self.cfg.tasks.classes[Criticality.EFFICIENCY]
        share = self.cfg.dag.stage_work
        deadline_at = self._jobs[job_id]["deadline_at"]
        return Task(task_id=f"{job_id}:{stage}", vehicle_id=vehicle_id,
                    criticality=Criticality.EFFICIENCY, created_at=now,
                    deadline_s=max(0.001, deadline_at - now),
                    compute_mcycles=spec.compute_mcycles * share, input_mb=spec.input_mb * share,
                    result_mb=spec.result_mb, memory_mb=spec.memory_mb * share,
                    job_id=job_id, stage=stage)

    def _advance_pipeline(self, task: Task, outcome: Outcome, deliver_at: float) -> None:
        job = self._jobs.get(task.job_id)
        if job is None or job["failed"]:
            return
        if not outcome.delivered or outcome is Outcome.CORRUPTED:
            job["failed"] = True
            self.metrics.dag_failed += 1
            del self._jobs[task.job_id]
            return
        job["done"].add(task.stage)
        if task.stage == "fuse":
            if deliver_at <= job["deadline_at"]:
                self.metrics.dag_on_time += 1
            else:
                self.metrics.dag_late += 1
            del self._jobs[task.job_id]
            return
        now = deliver_at
        for stage, parents in self._DAG.items():
            if stage not in job["released"] and all(p in job["done"] for p in parents):
                job["released"].add(stage)
                zone = self.fleet.zone_of(job["vehicle"], 0)
                self.zones[zone].pending.append(self._stage(task.job_id, stage, job["vehicle"], now))

    def _record_attempt(self, flight: _InFlight, outcome: Outcome, now: float) -> None:
        self._acting_for(flight.task.vehicle_id)
        try:
            self._file_receipt(flight, outcome, now)
        finally:
            self._acting_for(None)

    def _file_receipt(self, flight: _InFlight, outcome: Outcome, now: float) -> None:
        """The ledger side of one attempt: release the node, file the receipt, score it.

        Separate from ``_finish_task`` since D-31, because a migrated task produces a receipt
        for the node it was taken off without the task itself being over.
        """
        task = flight.task
        delivered = outcome.delivered
        self.twin.on_settle(task.task_id, flight.deliver_at if delivered else None)

        # The settling zone is wherever the node is now, which after a handoff is not the zone
        # that scheduled the task. Under agent-local trust that is precisely the evidence the
        # assigning zone never receives.
        settling = self._zone_of(flight.node_id) or self.zones[flight.origin_zone]
        node = settling.pop.active.get(flight.node_id)
        if node is not None:
            node.release()
            node.completed += 1
            node.memory_used_mb = max(0.0, node.memory_used_mb - flight.memory_mb)

        operator_id = flight.operator_id
        attestor_id, attestor_operator = self._attestor_for(
            settling, operator_id, flight.node_id, force_peer=task.is_probe)
        unsigned = attestor_id is None
        if unsigned:
            # No independent RSU saw the job: the receipt cannot be co-signed. By default it
            # earns nothing; with unsigned="failures" it is filed with the helper's own
            # operator's RSU as relay, and only its bad news is scored (below).
            self.witness["unsigned"] += 1
            if self.cfg.disputes.unsigned != "failures":
                return
            attestor_id, attestor_operator = (
                (settling.rsu_id, settling.rsu_operator) if settling.rsu_id != flight.node_id
                # The RSU's own server: a peer relays it. Only bad news counts either way.
                else self._attestor_for(settling, operator_id, flight.node_id, force_peer=True))

        # Roll first, then test: a short-circuiting condition would make the draw count depend
        # on the selfish set, which is exactly what unpairs a sweep (D-15).
        withhold_roll = self._vehicle_rng.random()
        withheld = (
            delivered
            and task.vehicle_id in self._selfish_vehicles
            and withhold_roll < self.cfg.vehicles.withhold_prob
        )
        vehicle_signed_at = flight.deliver_at if (delivered and not withheld) else None
        # Bad-mouthing (D-33): a selfish vehicle signs a delivery it did get, but late. Rolled
        # unconditionally for the same pairing reason as the withholding roll.
        late_roll = self._timestamp_rng.random()
        if (vehicle_signed_at is not None and task.vehicle_id in self._selfish_vehicles
                and late_roll < self.cfg.vehicles.false_timestamp_prob):
            vehicle_signed_at = max(vehicle_signed_at, task.deadline_at) \
                + self.cfg.vehicles.false_timestamp_delay_s
        # Ballot-stuffing (D-33): a colluding vehicle signs an on-time delivery for a malicious
        # partner that failed it. It is the only witness to delivery, so the receipt is valid.
        stuffed = (task.vehicle_id in self._colluding_vehicles and flight.is_malicious
                   and outcome is not Outcome.COMPLETED)
        if (self.cfg.attack.colluding_operator and flight.is_malicious and not task.is_probe
                and outcome is not Outcome.COMPLETED
                and car_operator(task.vehicle_id, self.cfg.churn.n_operators) == operator_id):
            # The sponsor's own car fakes a success. The local RSU relayed the job: if it is
            # honest it saw no result and files the truth. Its own RSU, or a peer elsewhere, signs.
            # Only a method that co-signs has that check: with attestation off (the Beta baseline)
            # the RSU files nothing and the car's word stands (fixed 26 Nov 2026, supervisor OK).
            if (attestor_id == settling.rsu_id and attestor_operator != operator_id
                    and self.cfg.disputes.attestation != "off"):
                self.witness["fakes_blocked"] += 1
            elif unsigned:
                # Filed, but as an unsigned success it scores nothing.
                self.witness["fakes_unsigned"] += 1
                stuffed = True
            else:
                self.witness["fakes_passed"] += 1
                stuffed = True
        framed = False
        if (self.cfg.attack.frame_rivals and delivered and not task.is_probe
                and car_operator(task.vehicle_id, self.cfg.churn.n_operators) == "op00"
                and operator_id != "op00"
                and (self.cfg.attack.frame_share >= 1.0
                     or _id_fraction("frame:" + (flight.node_id or "")) < self.cfg.attack.frame_share)):
            # The colluding sponsor's car claims the rival's helper never delivered.
            vehicle_signed_at = None
            framed = True
            self.witness["framed"] += 1
        if (self.cfg.disputes.cosigner_not_car_operator and not unsigned and not task.is_probe
                and attestor_operator == car_operator(task.vehicle_id, self.cfg.churn.n_operators)):
            # Rule R2 (review check (a)): the co-signer belongs to the requester's operator, so
            # nobody independent of the car saw the job. The receipt is not scored at all. Placed
            # after the random draws above so the rest of the run stays paired with R2 off.
            self.witness["excluded_car_operator"] = self.witness.get("excluded_car_operator", 0) + 1
            return
        if stuffed:
            vehicle_signed_at = min(task.deadline_at, flight.assignment.assigned_at
                                    + flight.assignment.promised_completion_s)
            delivered = True
            self.metrics.ballots_stuffed += 1
        node_claim = self._completion_claim(flight, outcome, delivered, settling)
        if stuffed:
            node_claim = CompletionClaim(task.task_id, flight.node_id or "", vehicle_signed_at,
                                         f"h:{task.task_id}")
        rsu_files_result = delivered
        if framed and self.cfg.attack.frame_rivals_rsu and attestor_operator == "op00":
            # Review check (a): the sponsor's own RSU files the framed receipt without the
            # helper's completion claim and as "no result", so the car's lie stands undisputed.
            node_claim = None
            rsu_files_result = False
            self.witness["framed_rsu"] = self.witness.get("framed_rsu", 0) + 1

        skew = self.cfg.disputes.clock_skew_s
        if skew > 0:
            # Clock-skew check: each device signs with its own fixed clock offset.
            if vehicle_signed_at is not None:
                vehicle_signed_at += _clock_offset(task.vehicle_id, skew)
            if node_claim is not None:
                node_claim = replace(node_claim, claimed_completed_at=node_claim.claimed_completed_at
                                     + _clock_offset(flight.node_id or "", skew))

        signers = {attestor_id}
        if vehicle_signed_at is not None:
            signers.add(task.vehicle_id)

        receipt = Receipt(
            task_id=task.task_id,
            node_id=flight.node_id,
            vehicle_id=task.vehicle_id,
            attestor_rsu_id=attestor_id,
            subject_operator=operator_id,
            attestor_operator=attestor_operator,
            assigned_at=flight.assignment.assigned_at,
            deadline_at=task.deadline_at,
            vehicle_signed_at=vehicle_signed_at,
            result_hash=f"h:{task.task_id}" if rsu_files_result else None,
            node_claim=node_claim,
            signers=frozenset(signers),
            timestamp_tolerance_s=self.cfg.disputes.timestamp_tolerance_s,
            relay_check=self.cfg.disputes.relay_check,
            urgent=task.is_safety_critical,
            cross_operator=self.cfg.disputes.attestation != "off" and not unsigned,
        )
        tamper = self.cfg.attack.tamper
        if (tamper != "off" and operator_id == "op00" and not task.is_probe
                and (receipt.vehicle_signed_at is None or receipt.vehicle_signed_at > receipt.deadline_at)):
            # B1: the sponsor removes a failure receipt about its own helper: any receipt in which
            # the car reports no on-time delivery, disputed ones included (they feed the detector).
            if tamper == "central":
                self.witness["tamper_deleted"] = self.witness.get("tamper_deleted", 0) + 1
                return
            if unsigned:
                # Its own RSU would file it: it never does, and nothing on chain shows it existed.
                self.witness["tamper_omitted"] = self.witness.get("tamper_omitted", 0) + 1
                return
            # Filed by another operator's RSU: the deletion is refused and visible against the
            # epoch's Merkle root. The receipt stands.
            self.witness["tamper_detected"] = self.witness.get("tamper_detected", 0) + 1
        if self.cfg.ledger.real_signatures:
            from verisched import crypto
            receipt = crypto.sign(receipt)
        settling.ledger.submit_receipt(receipt, now)
        self.metrics.on_receipt(receipt, malicious=flight.is_malicious)

        verified: Optional[bool] = None
        if task.is_probe:
            # A probe that never came back is a *verified* correctness failure, not an absence
            # of evidence. This is the asymmetry that makes probes worth issuing: for ordinary
            # work non-delivery is ambiguous - the requester cannot prove the node had the
            # answer and withheld it - but the issuer of a probe holds the reference answer, so
            # silence is a checkable wrong answer. Without this the dropping attacker takes
            # availability, timeliness and honesty damage while its correctness, the heaviest
            # safety-critical weight, stays untouched. Which is precisely what it wants.
            verified = delivered and not flight.behaviour.corrupt
        elif (self.cfg.trust.implied_correctness != "off" and task.is_safety_critical
              and self._implies_wrong(outcome)):
            # D-36, experimental: treat some safety-critical failures as wrong answers.
            verified = False
        elif flight.spot_checked and delivered:
            # A ring member that verified a partner's corrupted result vouches for it (D-33).
            verified = (not flight.behaviour.corrupt) or flight.covered
            if flight.behaviour.corrupt and flight.covered:
                self.metrics.cover_ups += 1
        evidence = evidence_from_receipt(
            receipt,
            task,
            flight.assignment.commitment,
            verified,
            resolved_for_node=not unsigned and settling.ledger.resolves_for_node(receipt),
            dispute_path_enabled=self.cfg.disputes.path_enabled,
        )
        if self.cfg.trust.model == "beta":
            # Reputation baseline: the car's own rating, on time or not, and nothing else.
            rating = float(vehicle_signed_at is not None and vehicle_signed_at <= task.deadline_at)
            evidence = {d: rating for d in TrustDim}
            if self.cfg.trust.rating_filter == "rsu":
                # Review check (h): strict co-signing applied to the car's rating.
                independent = (flight.node_id != settling.rsu_id
                               and settling.rsu_operator != operator_id)
                relayed = float(outcome.delivered and flight.deliver_at <= task.deadline_at)
                if rating != (relayed if independent else 0.0):
                    self.witness["ratings_filtered"] = self.witness.get("ratings_filtered", 0) + 1
                    evidence = {}
            elif (self.cfg.trust.rating_filter != "off"
                    and not self._rating_counts(task.vehicle_id, flight.node_id or "", rating,
                                                settling, now)):
                evidence = {}
        if self.cfg.trust.self_reports and not task.is_probe:
            report = ({TrustDim.AVAILABILITY: 1.0, TrustDim.TIMELINESS: 1.0, TrustDim.HONESTY: 1.0}
                      if flight.is_malicious else
                      {d: r for d, r in evidence.items() if d is not TrustDim.CORRECTNESS})
            if report:
                settling.ledger.update_trust(flight.node_id, report, observed_at=now, now=now,
                                             criticality=task.criticality)
        if unsigned:
            evidence = {d: r for d, r in evidence.items() if r <= self.cfg.trust.sigma_lo}
            self.witness["unsigned_scored"] += bool(evidence)
        evidence = self._cap_pair_evidence(task.vehicle_id, flight.node_id or "", evidence, now)
        if evidence:
            settling.ledger.update_trust(
                flight.node_id, evidence, observed_at=now, now=now,
                criticality=task.criticality,
            )

    def _rating_counts(self, car: str, node_id: str, rating: float, settling: Zone,
                       now: float) -> bool:
        """Unfair-rating filter for the Beta baseline (TrustConfig.rating_filter). Judged
        against the helper's reputation as the relaying RSU currently sees it."""
        tc = self.cfg.trust
        view = settling.ledger.read_trust(node_id)
        rep = sum(view.values.values()) / len(view.values) if view else tc.prior
        if tc.rating_filter == "wj":
            from scipy.special import betaincinv
            r, s, t = self._rater_books.get((car, node_id), (0.0, 0.0, now))
            keep = math.exp(-tc.alpha_mass * (now - t))
            r, s = r * keep + rating, s * keep + (1.0 - rating)
            self._rater_books[(car, node_id)] = (r, s, now)
            a, b = r + 2.0 * tc.prior, s + 2.0 * (1.0 - tc.prior)
            q = tc.filter_quantile
            ok = betaincinv(a, b, q) <= rep <= betaincinv(a, b, 1.0 - q)
        elif tc.rating_filter == "cred":
            agree, disagree = self._credibility.get(car, (0, 0))
            ok = (agree + 1.0) / (agree + disagree + 2.0) >= tc.credibility_floor
            if view is not None and view.confidence and min(view.confidence.values()) >= 0.5:
                same = (rating >= 0.5) == (rep >= 0.5)   # confidence 0.5 = evidence_weight_k
                self._credibility[car] = (agree + same, disagree + (not same))
        else:
            raise ValueError(f"unknown rating_filter {tc.rating_filter!r}")
        self.witness["ratings_filtered"] = self.witness.get("ratings_filtered", 0) + (not ok)
        return ok

    def _cap_pair_evidence(self, vehicle_id: str, node_id: str, evidence: dict,
                           now: float) -> dict:
        """Limit how much good news one vehicle can give one node (D-33).

        Ballot-stuffing needs repetition: one colluding vehicle vouching over and over for one
        partner. Capping positive observations per pair per window bounds what it can buy, and
        leaves bad news untouched, so the cap can never hide a failure.
        """
        cap = self.cfg.disputes.pair_evidence_cap
        if cap <= 0 or not evidence:
            return evidence
        window = self.cfg.disputes.pair_window_s
        times = [t for t in self._pair_evidence.get((vehicle_id, node_id), []) if now - t < window]
        positive = any(r > self.cfg.trust.sigma_hi for r in evidence.values())
        if positive and len(times) >= cap:
            self._pair_evidence[(vehicle_id, node_id)] = times
            self.metrics.capped_evidence += 1
            return {d: r for d, r in evidence.items() if r <= self.cfg.trust.sigma_hi}
        if positive:
            times.append(now)
        self._pair_evidence[(vehicle_id, node_id)] = times
        return evidence

    def _implies_wrong(self, outcome: Outcome) -> bool:
        mode = self.cfg.trust.implied_correctness
        if mode == "undelivered_or_late":
            return outcome in (Outcome.DROPPED, Outcome.ORPHANED, Outcome.LATE)
        if mode == "attributable_drop":
            # The RSU knows when it has lost a node; a non-delivery by one still in coverage
            # is the only failure it can pin on the node rather than on mobility.
            return outcome is Outcome.DROPPED
        return False

    def _release_vehicle(self, flight: _InFlight) -> None:
        task = flight.task
        vehicle = self.fleet.get(task.vehicle_id)
        if vehicle is None or flight.local or flight.node_id is None:
            return
        vehicle.inflight = max(0, vehicle.inflight - 1)
        still = any(f.node_id == flight.node_id and f.task.vehicle_id == task.vehicle_id
                    for f in self.inflight.values())
        if not still:
            self._serving.get(task.vehicle_id, set()).discard(flight.node_id)

    def _completion_claim(self, flight: _InFlight, outcome: Outcome, delivered: bool,
                          settling: Zone) -> Optional[CompletionClaim]:
        """The node's own signed assertion that it returned a result."""
        task = flight.task
        if outcome is Outcome.ORPHANED:
            return None
        if delivered:
            return CompletionClaim(task.task_id, flight.node_id or "", flight.deliver_at,
                                   f"h:{task.task_id}")
        node = settling.pop.active.get(flight.node_id or "")
        if node is None or not node.is_malicious:
            return None
        attack = self.cfg.attack
        if not attack.contests_nondelivery or attack.knowledge is AttackerKnowledge.K0_BLIND:
            return None
        claimed = min(task.deadline_at,
                      flight.assignment.assigned_at + flight.assignment.promised_completion_s)
        return CompletionClaim(task.task_id, flight.node_id or "", claimed, f"h:{task.task_id}")

    def _drain(self, now: float) -> None:
        """Settle whatever is still in flight at the horizon, so tail tasks are not silently
        dropped from the denominator."""
        # Tasks still waiting to be (re-)decided - a transfer in transit, or a migration queued
        # on the last step - run on board and are settled with everything else (D-31).
        for _, zone_id, task in self._incoming:
            self.zones[zone_id].pending.append(task)
        self._incoming = []
        for zone in self.zones:
            for task in zone.pending:
                self._execute_locally(zone, task, now)
            zone.pending = []
        for flight in list(self.inflight.values()):
            delivered = flight.deliver_at <= now
            self._record(flight, self._classify(flight, delivered), now)

    # -- isolation and graduation ---------------------------------------------------------------

    def _check_isolation(self, now: float) -> None:
        """Time from a node's first attack to the moment a scheduler could see it was unfit.

        Measured against the mirror of the zone the node is currently in, because that is what
        decides its next assignment. Under agent-local trust a node that moves resets what its
        new zone knows, which is the effect the ablation is there to surface.
        """
        spec = self.cfg.tasks.classes[Criticality.SAFETY_CRITICAL]
        for node_id, first_attack in self._first_attack_at.items():
            if node_id in self._isolated:
                continue
            zone = self._zone_of(node_id)
            if zone is None or not zone.ledger.enabled:
                continue
            view = zone.ledger.read_trust(node_id)
            if view is None:
                continue
            unfit = (
                view.weighted(spec.trust_weights) < spec.trust_floor
                or view.violations > 0
                or zone.ledger.read_dispute_flag(node_id)
            )
            if unfit:
                self._isolated.add(node_id)
                self._trace("isolated", now=now, node_id=node_id,
                            since_attack=now - first_attack,
                            trust=view.weighted(spec.trust_weights))
                self.metrics.isolation_times.append(now - first_attack)
                self.metrics.attackers_isolated += 1

    def _check_readmission(self, now: float) -> None:
        """Has a relocated attacker climbed back over the safety-critical floor where it now
        is? Measures the cost of whitewashing-by-moving in seconds."""
        if not self._awaiting_readmit:
            return
        spec = self.cfg.tasks.classes[Criticality.SAFETY_CRITICAL]
        for node_id in list(self._awaiting_readmit):
            zone = self._zone_of(node_id)
            if zone is None or not zone.ledger.enabled:
                continue
            view = zone.ledger.read_trust(node_id)
            if view is None:
                continue
            if view.weighted(spec.trust_weights) >= spec.trust_floor:
                self.metrics.readmit_times.append(now - self._awaiting_readmit.pop(node_id))

    def _check_promotion(self, now: float) -> None:
        """Trace the moment a node first becomes eligible for safety-critical work.

        Not the same test as graduation, and the difference is the whole cold-start story.
        Graduation is about *uncertainty* falling - enough is now known about this node.
        Promotion is about the scheduler being willing to hand it critical work.

        Deliberately asks ``eligible_candidates`` rather than re-deriving the rule from the
        trust score. Re-deriving it got this wrong once already: scoring on weighted trust
        alone reported attackers as promoted while the real gate was still excluding them on
        their permanent violation records, so the demo contradicted its own exposure figure.
        Instrumentation that paraphrases the thing it measures will eventually disagree with
        it.

        Pure instrumentation: returns immediately when nobody is watching, so it costs nothing
        in the experiments and cannot perturb a measured run.
        """
        if self.tracer is None:
            return
        spec = self.cfg.tasks.classes[Criticality.SAFETY_CRITICAL]
        for zone in self.zones:
            if not zone.ledger.enabled:
                continue
            probe = Task(
                task_id="probe:eligibility", vehicle_id="", criticality=Criticality.SAFETY_CRITICAL,
                created_at=now, deadline_s=spec.deadline_s,
                compute_mcycles=spec.compute_mcycles, input_mb=spec.input_mb,
                result_mb=spec.result_mb,
            )
            views = {v.node_id: v for v in self._candidate_views(
                zone, now, Criticality.SAFETY_CRITICAL)}
            for view in eligible_candidates(probe, list(views.values()), self.cfg):
                node_id = view.node_id
                if node_id in self._promoted:
                    continue
                node = zone.pop.active.get(node_id)
                if node is None or view.trust is None:
                    continue
                self._promoted.add(node_id)
                self._trace("promote", now=now, node_id=node_id,
                            trust=view.trust.weighted(spec.trust_weights),
                            evidence=view.trust.evidence_count,
                            since_arrival=now - node.first_seen_at,
                            malicious=node.is_malicious)

    def _check_graduation(self, now: float) -> None:
        """How long an honest node waits before enough evidence exists to trust it."""
        for zone in self.zones:
            if not zone.ledger.enabled:
                continue
            for node_id, node in zone.pop.active.items():
                if node_id in self._graduated or node.is_malicious:
                    continue
                view = zone.ledger.read_trust(node_id)
                if view is None:
                    continue
                if not self.probation.is_probationary(view.uncertainty):
                    self._graduated.add(node_id)
                    self.metrics.graduation_times.append(now - node.first_seen_at)


def _id_fraction(key: str) -> float:
    """A fixed number in [0, 1] from a hash of ``key`` (no random draw, so other streams stay paired)."""
    return zlib.crc32(key.encode()) / 0xFFFFFFFF


def _clock_offset(device_id: str, skew_s: float) -> float:
    """A device's fixed clock offset in [-skew_s, +skew_s], from a hash of its id (no random draw)."""
    u = zlib.crc32(("clock:" + device_id).encode()) / 0xFFFFFFFF
    return skew_s * (2.0 * u - 1.0)


def run_simulation(cfg: SimConfig, policy_name: str = "mct") -> RunResult:
    return Simulation(cfg, policy_name=policy_name).run()
