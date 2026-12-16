"""Step 2 common definitions: the seven attacker types and the training mix.

Every type is a complete set of the behaviour fields below, applied over the run's attack config,
so one type never inherits another's settings when they are mixed in one run. Unless a type says
otherwise an attacker misbehaves on urgent (safety-critical) jobs only.

  obvious       claims an empty queue and near-best hardware; drops half its urgent jobs
  subtle        admits 70% of its queue, mild hardware exaggeration; drops half its urgent jobs
  camouflaged   true hardware, claims to be idle (D-40); drops half its urgent jobs
  careful       no lies; drops half the urgent jobs it is given
  on-off        the subtle liar, but lies and drops only in the 'on' half of a 20 s cycle and is
                honest in both channels in the 'off' half; state-aware (K2, D-08), so it also
                stops when its trust nears the urgent threshold
  delayed       no lies, no drops; delivers urgent jobs at 3x its true service time
  manipulation  no lies, no drops; returns a plausible wrong result on half its urgent jobs,
                which only a spot check can catch

Operator-selective attackers (supervisor, emails 3-4): no lies; drop half the urgent jobs of the
cars they target and serve every other car honestly. Cars belong to one of the six operators.
  selective       cheats every operator's cars except its own sponsor's
  selective-one   cheats one operator's cars only (does pooling average its bad receipts away?)
  selective-move  cheats one operator's cars, then from 150 s a different operator's, which has
                  never been cheated by it (where only evidence from other operators can warn)
  sybil           careful, plus 10 fake cars of its own per attacker that send it small urgent
                  jobs it serves perfectly (0.5 per second), to inflate its record

Colluding witness (colluding(), a run-level setting): careful attackers all sponsored by one
operator, whose cars sign fake successes for them and whose RSU co-signs (env.py, Step 2).

Training mix (option A, agreed in the Step 1 follow-up): obvious, subtle, camouflaged, on-off.
Careful, delayed and manipulation are never seen in training.
"""

from __future__ import annotations

from dataclasses import replace

import copy
import math
import random

from experiments.phase15_lust_all import WARMUP, lust
from verisched.config import SimConfig
from verisched.enums import AttackerKnowledge, Criticality
from verisched.env import Simulation
from verisched.policy import CandidateView, eligible_candidates
from verisched.tasks import Task

_NEUTRAL = dict(lies_about_resources=False, queue_lie_fraction=0.0, capability_lie_aggression=0.9,
                camouflage=False, on_off=False, duty_cycle_s=20.0,
                knowledge=AttackerKnowledge.K1_MECHANISM, drop_prob=0.5, corrupt_prob=0.0,
                delay_factor=0.0, cheat_operators=0, retarget_at_s=0.0, sybil_cars=0,
                whitewash=False, rejoin_honest_s=0.0)

TYPES = {
    "obvious": dict(lies_about_resources=True, queue_lie_fraction=0.0, capability_lie_aggression=0.9),
    "subtle": dict(lies_about_resources=True, queue_lie_fraction=0.7, capability_lie_aggression=0.27),
    "camouflaged": dict(lies_about_resources=True, camouflage=True, queue_lie_fraction=0.0),
    "careful": dict(),
    # Adaptive attacker (7 Dec): drops 20% of its urgent jobs and contests each, staying under the
    # urgent detector's 25% dispute-rate threshold. Not in SEVEN; run only where named.
    "careful20": dict(drop_prob=0.2),
    "on-off": dict(lies_about_resources=True, queue_lie_fraction=0.7, capability_lie_aggression=0.27,
                   on_off=True, knowledge=AttackerKnowledge.K2_STATE),
    "delayed": dict(drop_prob=0.0, delay_factor=3.0),
    "manipulation": dict(drop_prob=0.0, corrupt_prob=0.5),
    "selective": dict(cheat_operators=5),
    "selective-one": dict(cheat_operators=1),
    "selective-move": dict(cheat_operators=1, retarget_at_s=150.0),
    "sybil": dict(sybil_cars=10),
    # The stronger rejoin attacker (supervisor, email 6): an obvious liar that re-registers once
    # burned, then behaves honestly for 30 s under the new identity before cheating again.
    "rejoin": dict(lies_about_resources=True, capability_lie_aggression=0.9, whitewash=True,
                   rejoin_honest_s=30.0),
}
TRAIN_MIX = ("obvious", "subtle", "camouflaged", "on-off")
UNSEEN = ("careful", "delayed", "manipulation")
SEVEN = TRAIN_MIX + UNSEEN


def with_attack(cfg: SimConfig, attack: str) -> SimConfig:
    """``attack`` is a type name, or "mix" for the training mix, or "all" for the seven main types."""
    if attack in TYPES:
        return replace(cfg, attack=replace(cfg.attack, **{**_NEUTRAL, **TYPES[attack]}, mix=()))
    names = {"mix": TRAIN_MIX, "all": SEVEN}[attack]
    mix = tuple(replace(cfg.attack, **{**_NEUTRAL, **TYPES[n]}, mix=()) for n in names)
    return replace(cfg, attack=replace(cfg.attack, mix=mix))


def colluding(cfg: SimConfig, attestation: str) -> SimConfig:
    """One operator sponsors every attacker and fakes successes for them with its own cars and
    RSU; ``attestation`` is "remote" (the rule as built), "local" or "off" (config.py)."""
    cfg = with_attack(cfg, "careful")
    return replace(cfg, attack=replace(cfg.attack, colluding_operator=True, attacker_operators=1),
                   disputes=replace(cfg.disputes, attestation=attestation))


def corridor2(cfg: SimConfig) -> SimConfig:
    """The same world on LuST corridor 2: about 2 km, so five RSU zones of 400 m instead of three,
    each with the same helpers and edge servers; same windows and connected-car share."""
    from verisched.traces import LUST2_TRACE
    return replace(cfg, vehicles=replace(cfg.vehicles, trace_file=str(LUST2_TRACE)),
                   zones=replace(cfg.zones, n_zones=5))


def beta(cfg: SimConfig) -> SimConfig:
    """The reputation baseline: Beta reputation over cars' own ratings (TrustConfig.model), with
    none of the proposed method's checks - no cross-operator co-signing, no spot checks feeding
    trust, no urgent dispute detector, one score rather than four or one per class. Run with
    the trust-threshold rule, so the gate and the ranking are the same as the rule baseline's."""
    return replace(
        cfg, trust=replace(cfg.trust, model="beta", class_segmented=False),
        disputes=replace(cfg.disputes, attestation="off", urgent_detector=False),
        spot_check_rate=0.0)


def world(attack: str, window, gate: bool = True, migration: bool = True) -> SimConfig:
    """LuST corridor 1 with the final defences (as phase 15), and the given Step 2 attacker."""
    return with_attack(lust("obvious", window, gate, False, migration), attack)


class Step2Simulation(Simulation):
    """Adds the honest-node measures asked for in every Step 2 setting.

    Every 10 s of steady state, each honest helper present is put to the real urgent-job gate
    (trust floor, violations, no record, dispute flag), reading the ledger as a scheduler would.
      honest_barred   share of honest helpers ever permanently barred (a violation)
      honest_below    time-averaged share of honest helpers present that the urgent gate refuses
      honest_flagged  honest helpers flagged by the urgent dispute detector
      attacker_below  the same as honest_below, for attacker helpers (27 Nov, recording only)
    With the gate off (no-trust scheduler) nothing is refused, by construction.
    """

    SAMPLE_S = 10.0

    def __init__(self, *a, **k) -> None:
        super().__init__(*a, **k)
        self._next_sample = WARMUP
        self._below: list = []
        self._attacker_below: list = []
        # Review check (b): honest helpers refused, split by whether the zone's RSU is of the
        # helper's own operator. [refused, seen], pooled over samples. Recording only.
        self._split = {"same": [0, 0], "cross": [0, 0]}

    def _check_migrations(self, now: float) -> None:
        super()._check_migrations(now)
        if now < self._next_sample:
            return
        self._next_sample += self.SAMPLE_S
        spec = self.cfg.tasks.classes[Criticality.SAFETY_CRITICAL]
        probe = Task(task_id="honest-check", vehicle_id="", criticality=Criticality.SAFETY_CRITICAL,
                     created_at=now, deadline_s=spec.deadline_s, compute_mcycles=spec.compute_mcycles,
                     input_mb=spec.input_mb, result_mb=spec.result_mb)
        seen = refused = a_seen = a_refused = 0
        for zone in self.zones:
            # The whole zone's pool at once: per node is the same unless the small-pool
            # fallback is on, which depends on how many others pass (gate tuning, 26 Nov).
            views = [CandidateView(node_id=node.node_id, advert=node._last_advert,
                                   trust=zone.ledger.read_trust(node.node_id, Criticality.SAFETY_CRITICAL),
                                   predicted_contact_s=math.inf,
                                   dispute_flagged=zone.ledger.read_dispute_flag(node.node_id))
                     for node in zone.pop.active.values()]
            passed = {v.node_id for v in eligible_candidates(probe, views, self.cfg)}
            for node in zone.pop.active.values():
                if node.static:
                    continue
                if node.is_malicious:
                    a_seen += 1
                    a_refused += node.node_id not in passed
                    continue
                seen += 1
                refused += node.node_id not in passed
                part = self._split["same" if node.operator_id == zone.rsu_operator else "cross"]
                part[0] += node.node_id not in passed
                part[1] += 1
        if seen:
            self._below.append(refused / seen)
        if a_seen:
            self._attacker_below.append(a_refused / a_seen)

    def honest_outcomes(self) -> dict:
        honest = [n for n, bad in self._was_malicious.items() if not bad and not n.startswith("rsu")]
        barred = set()
        flagged = set()
        for ledger in self.ledgers:
            if not ledger.enabled:
                continue
            for store in getattr(ledger, "by_operator", {"": ledger}).values():
                for nid in honest:
                    view = store.read_own_trust(nid)
                    if view is not None and view.violations > 0:
                        barred.add(nid)
                    rec = store.dispute_registry.urgent.get(nid)
                    if rec is not None and rec.flagged:
                        flagged.add(nid)
        return {"honest_barred": len(barred) / max(1, len(honest)),
                "honest_below": sum(self._below) / len(self._below) if self._below else 0.0,
                # 27 Nov: the same sample for attacker helpers (docs/tuning-plan.md 6.3). Recording only.
                "attacker_below": (sum(self._attacker_below) / len(self._attacker_below)
                                   if self._attacker_below else 0.0),
                "honest_flagged": float(len(flagged)),
                "honest_below_same": self._split["same"][0] / max(1, self._split["same"][1]),
                "honest_below_cross": self._split["cross"][0] / max(1, self._split["cross"][1]),
                "honest_seen_same": float(self._split["same"][1]),
                **{k: float(v) for k, v in self.witness.items()}}


class _Recorder(Step2Simulation):
    """A previous session: remembers every helper that took part, for carry-over."""

    def __init__(self, *a, **k) -> None:
        super().__init__(*a, **k)
        self.seen: dict = {}

    def _handle_zone_exit(self, zone, node, now: float) -> None:
        self.seen[node.node_id.split("~")[0]] = node
        super()._handle_zone_exit(zone, node, now)


def previous_session(cfg: SimConfig, length: float = 300.0) -> list:
    """Run a 300 s session before the measured one and return its helpers, each carrying the
    record it earned, ready to come back (S8: 50% of helpers return with their record).

    The previous session uses the same world with seed + 1000 and the trust-threshold rule as
    scheduler, so every arm being compared inherits the same history. Its records are shifted
    back by its length: the measured session starts the moment the previous one ends."""
    prev = replace(cfg, seed=cfg.seed + 1000, horizon_s=length,
                   churn=replace(cfg.churn, returning_share=0.0))
    sim = _Recorder(prev, policy_name="trust_threshold")
    sim.run()
    for zone in sim.zones:
        for node in zone.pop.active.values():
            sim.seen[node.node_id.split("~")[0]] = node
    pool = []
    for root, node in sorted(sim.seen.items()):
        if node.static:
            continue
        carried = {}
        stores = getattr(sim.zones[0].ledger, "by_operator", {"": sim.zones[0].ledger})
        for key, store in stores.items():
            state = getattr(store, "world", {}).get(node.node_id)
            if state is not None:
                carried[key] = _rebased(state, "ret-" + root, prev.horizon_s)
        old = copy.copy(node)
        old.node_id, old.carried = "ret-" + root, carried or None
        pool.append(old)
    return pool


def _rebased(state, node_id: str, by: float):
    state = copy.deepcopy(state)
    state.node_id = node_id
    state.registered_at -= by
    for book in [state._global, *state.segments.values()]:
        for d in book.last_update:
            book.last_update[d] -= by
    return state


def with_returning(sim: Simulation, pool: list) -> Simulation:
    """Let ``sim``'s helpers be drawn from ``pool`` at cfg.churn.returning_share."""
    shared = list(pool)
    for zone in sim.zones:
        zone.pop.returning = shared
    return sim
