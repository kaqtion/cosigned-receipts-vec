"""Run metrics.

The headline number is ``safety_critical_exposure``: the fraction of safety-critical tasks
assigned to a node that is in fact malicious. Everything else exists to stop that number being
read in isolation — a policy can drive exposure to zero by refusing to offload anything, so
deadline misses, local fallbacks and probation cost are reported next to it.

Ground truth (which nodes are malicious, whether a result was corrupted) is available here and
nowhere else. No policy may read this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from verisched.config import SimConfig
from verisched.enums import Criticality, Outcome
from verisched.ledger import LedgerStats


def _percentile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


@dataclass
class ClassMetrics:
    assigned: int = 0
    to_malicious: int = 0
    completed: int = 0
    late: int = 0
    dropped: int = 0
    orphaned: int = 0
    corrupted: int = 0
    local_fallback: int = 0
    no_eligible: int = 0
    """Tasks for which the gates left zero eligible candidates. Reported per class: a healthy
    aggregate can hide a class that is never being offloaded at all."""

    response_times: List[float] = field(default_factory=list)
    reward: float = 0.0

    @property
    def settled(self) -> int:
        return self.completed + self.late + self.dropped + self.orphaned + self.corrupted

    @property
    def generated(self) -> int:
        return self.assigned + self.local_fallback

    @property
    def exposure(self) -> float:
        """The headline metric: fraction of all tasks in this class that landed on a malicious
        node. The denominator is every task generated, not every task offloaded — otherwise a
        policy that refuses to offload scores perfectly while missing every deadline."""
        return self.to_malicious / self.generated if self.generated else 0.0

    @property
    def exposure_offloaded(self) -> float:
        """Exposure among tasks that were actually offloaded. Reported alongside ``exposure``
        so the two effects — picking better, and offloading less — stay separable."""
        return self.to_malicious / self.assigned if self.assigned else 0.0

    @property
    def no_eligible_rate(self) -> float:
        return self.no_eligible / self.generated if self.generated else 0.0

    @property
    def local_fallback_rate(self) -> float:
        return self.local_fallback / self.generated if self.generated else 0.0

    @property
    def deadline_miss_rate(self) -> float:
        """Late, dropped or orphaned. A corrupted-but-punctual result is a correctness
        failure, not a deadline miss, and is counted separately."""
        return (self.late + self.dropped + self.orphaned) / self.settled if self.settled else 0.0

    @property
    def undelivered_rate(self) -> float:
        return (self.dropped + self.orphaned) / self.settled if self.settled else 0.0

    @property
    def mean_response_s(self) -> float:
        return sum(self.response_times) / len(self.response_times) if self.response_times else 0.0

    @property
    def p95_response_s(self) -> float:
        return _percentile(self.response_times, 0.95)


@dataclass
class RunResult:
    policy_name: str
    cfg: SimConfig
    per_class: Dict[Criticality, ClassMetrics]
    ledger: LedgerStats
    mean_population: float
    malicious_node_fraction: float
    arrivals: int
    departures: int
    spot_checks: int = 0
    spot_check_cost_s: float = 0.0
    graduation_times: List[float] = field(default_factory=list)
    """Seconds from an honest node's arrival to enough evidence existing to trust it."""

    readmit_times: List[float] = field(default_factory=list)
    relocations_not_readmitted: int = 0
    exposure_events: List[Dict[str, object]] = field(default_factory=list)
    """Per-task detail on the residual exposure: why each one got through."""

    departed_probationary: int = 0
    """Honest nodes that left while still unproven. The censored half of the graduation
    story: a mean over graduates alone would hide the nodes the reservation never reached."""

    isolation_times: List[float] = field(default_factory=list)
    attackers_isolated: int = 0
    attackers_escaped: int = 0
    """Attacked, then left the zone before the ledger caught up. Under high churn this is the
    interesting failure, and censoring it out of the isolation-time mean would flatter us."""

    rejected_receipts: int = 0

    receipts: int = 0
    disputes: int = 0
    disputes_by_malicious: int = 0
    flagged_nodes: int = 0
    flagged_honest_nodes: int = 0
    """Honest nodes the dispute detector flagged anyway. The cost of the dispute path, and the
    number that decides whether the counterparty-diversity rule is pulling its weight."""

    flagged_vehicles: int = 0
    flagged_selfish_vehicles: int = 0

    reencounter: object = None
    """ReencounterStats: the achieved value of the multi-zone axis, measured per run."""

    migrations: Dict[str, int] = field(default_factory=dict)
    """Rescheduled tasks by trigger (D-31)."""
    transfers: int = 0
    rescued: int = 0
    vehicle_energy_j: List[float] = field(default_factory=list)
    imbalance: List[float] = field(default_factory=list)

    dag_jobs: int = 0
    dag_on_time: int = 0
    dag_late: int = 0
    dag_failed: int = 0
    """Pipelines started, finished within their deadline, finished late, and broken (D-44)."""
    whitewashes: int = 0
    honest_refused: int = 0
    """Honest arrivals whose operator's deposit was already exhausted (D-42)."""
    """Attackers that re-registered under a fresh id (D-42)."""
    cover_ups: int = 0
    """Corrupted results a colluding verifier reported correct (D-33)."""
    kept: Dict[str, int] = field(default_factory=dict)
    """Reschedule triggers the agent answered by leaving the task where it was (D-35)."""
    ballots_stuffed: int = 0
    """Failed tasks a colluding vehicle signed as delivered on time (D-33)."""
    capped_evidence: int = 0
    """Positive observations dropped by the per-pair cap (D-33)."""

    @property
    def migration_count(self) -> int:
        return sum(self.migrations.values())

    @property
    def mean_vehicle_energy_j(self) -> float:
        return sum(self.vehicle_energy_j) / len(self.vehicle_energy_j) if self.vehicle_energy_j else 0.0

    @property
    def mean_imbalance(self) -> float:
        return sum(self.imbalance) / len(self.imbalance) if self.imbalance else 0.0

    probes_issued: int = 0
    probes_passed: int = 0
    probes_failed: int = 0
    probe_nodes: int = 0
    """Distinct nodes that received at least one challenge (D-27)."""

    @property
    def probe_pass_rate(self) -> float:
        settled = self.probes_passed + self.probes_failed
        return self.probes_passed / settled if settled else 0.0

    @property
    def probe_load_fraction(self) -> float:
        """Share of all offloaded work that was a probe rather than a vehicle's task.

        The honest cost line. Probes queue on nodes exactly like real tasks, so this is
        capacity spent on admission control and it has to be reported next to any benefit.
        """
        real = sum(c.assigned for c in self.per_class.values())
        total = real + self.probes_issued
        return self.probes_issued / total if total else 0.0

    @property
    def mean_readmit_s(self) -> float:
        """Seconds from a relocated attacker arriving to its new zone trusting it with
        safety-critical work again."""
        if not self.readmit_times:
            return float("nan")
        return sum(self.readmit_times) / len(self.readmit_times)

    @property
    def readmit_rate(self) -> float:
        """Share of relocations that were readmitted before the horizon. A zero re-entry count
        is only meaningful if this is high - otherwise the run simply ended too early."""
        total = len(self.readmit_times) + self.relocations_not_readmitted
        return len(self.readmit_times) / total if total else 0.0

    @property
    def reentry_exposure(self) -> float:
        """Share of safety-critical exposure that reached a node already caught elsewhere.

        The direct whitewashing measure. A shared ledger should drive it to zero; agent-local
        trust cannot, because the destination zone has never met the node.
        """
        if not self.exposure_events:
            return 0.0
        burned = sum(1 for e in self.exposure_events if e.get("already_isolated"))
        return burned / len(self.exposure_events)

    @property
    def dispute_rate(self) -> float:
        return self.disputes / self.receipts if self.receipts else 0.0

    @property
    def node_false_flag_rate(self) -> float:
        return self.flagged_honest_nodes / self.flagged_nodes if self.flagged_nodes else 0.0

    @property
    def safety(self) -> ClassMetrics:
        return self.per_class[Criticality.SAFETY_CRITICAL]

    @property
    def safety_critical_exposure(self) -> float:
        return self.safety.exposure

    @property
    def total_assigned(self) -> int:
        return sum(m.assigned for m in self.per_class.values())

    @property
    def total_local(self) -> int:
        return sum(m.local_fallback for m in self.per_class.values())

    @property
    def local_fallback_rate(self) -> float:
        denom = self.total_assigned + self.total_local
        return self.total_local / denom if denom else 0.0

    @property
    def mean_isolation_s(self) -> float:
        return sum(self.isolation_times) / len(self.isolation_times) if self.isolation_times else float("nan")

    @property
    def mean_graduation_s(self) -> float:
        if not self.graduation_times:
            return float("nan")
        return sum(self.graduation_times) / len(self.graduation_times)

    @property
    def graduation_rate(self) -> float:
        """Fraction of honest nodes that ever became trustable. The number that goes to zero
        when the probation loop deadlocks."""
        total = len(self.graduation_times) + self.departed_probationary
        return len(self.graduation_times) / total if total else 0.0

    @property
    def total_reward(self) -> float:
        return sum(m.reward for m in self.per_class.values())

    def summary(self) -> Dict[str, float]:
        s = self.safety
        return {
            "sc_exposure": self.safety_critical_exposure,
            "sc_exposure_off": s.exposure_offloaded,
            "sc_miss_rate": s.deadline_miss_rate,
            "sc_undelivered": s.undelivered_rate,
            "sc_p95_ms": s.p95_response_s * 1000.0,
            "local_fallback": self.local_fallback_rate,
            "sc_local": s.local_fallback_rate,
            "sc_no_eligible": s.no_eligible_rate,
            "readmit_s": self.mean_readmit_s,
            "readmit_rate": self.readmit_rate,
            "mean_isolation_s": self.mean_isolation_s,
            "escaped": self.attackers_escaped,
            "dispute_rate": self.dispute_rate,
            "flagged_honest": self.flagged_honest_nodes,
            "graduation_rate": self.graduation_rate,
            "mean_graduation_s": self.mean_graduation_s,
            "reencounter": getattr(self.reencounter, "candidate_fraction", 0.0),
            "handoffs": getattr(self.reencounter, "handoffs", 0),
            "hops": getattr(self.reencounter, "hops", 0),
            "reentry_exposure": self.reentry_exposure,
            "mean_pop": self.mean_population,
            "reward": self.total_reward,
        }


class MetricsCollector:
    def __init__(self, cfg: SimConfig, policy_name: str) -> None:
        self.cfg = cfg
        self.policy_name = policy_name
        self.per_class: Dict[Criticality, ClassMetrics] = {c: ClassMetrics() for c in Criticality}
        self.spot_checks = 0
        self.spot_check_cost_s = 0.0
        self.isolation_times: List[float] = []
        self.attackers_isolated = 0
        self.attackers_escaped = 0
        self.receipts = 0
        self.disputes = 0
        self.disputes_by_malicious = 0
        self.graduation_times: List[float] = []
        self.departed_probationary = 0
        self.readmit_times: List[float] = []
        self.relocations_not_readmitted = 0
        self.exposure_events: List[Dict[str, object]] = []
        self.migrations: Dict[str, int] = {}
        self.transfers = 0
        self.rescued = 0
        """Migrated tasks that went on to finish on time."""
        self.vehicle_energy_j: List[float] = []
        self.imbalance: List[float] = []
        self.cover_ups = 0
        self.whitewashes = 0
        self.dag_jobs = self.dag_on_time = self.dag_late = self.dag_failed = 0
        self.honest_refused = 0
        self.kept: Dict[str, int] = {}
        self.ballots_stuffed = 0
        self.capped_evidence = 0

    def on_receipt(self, receipt, malicious: bool) -> None:
        self.receipts += 1
        if receipt.disputed:
            self.disputes += 1
            if malicious:
                self.disputes_by_malicious += 1

    def record_exposure(self, event: Dict[str, object]) -> None:
        """One safety-critical task that reached a malicious node despite the gates.

        Exposure is never zero, so what matters is *why* the residual gets through: a node on
        its first offence cannot have been caught by anything, which is a different situation
        from one whose trust had recovered or whose penalty had not yet become visible. The
        three call for different fixes, so they are recorded separately rather than summed.
        """
        self.exposure_events.append(event)

    def on_assign(self, criticality: Criticality, to_malicious: bool) -> None:
        m = self.per_class[criticality]
        m.assigned += 1
        if to_malicious:
            m.to_malicious += 1

    def on_local(self, criticality: Criticality, no_eligible: bool = False) -> None:
        self.per_class[criticality].local_fallback += 1
        if no_eligible:
            self.per_class[criticality].no_eligible += 1

    def on_settle(self, criticality: Criticality, outcome: Outcome, response_s: Optional[float]) -> None:
        m = self.per_class[criticality]
        setattr(m, outcome.value, getattr(m, outcome.value) + 1)
        if response_s is not None:
            m.response_times.append(response_s)

    def add_reward(self, criticality: Criticality, value: float) -> None:
        self.per_class[criticality].reward += value

    def build(self, **kwargs) -> RunResult:
        return RunResult(
            policy_name=self.policy_name,
            cfg=self.cfg,
            per_class=self.per_class,
            spot_checks=self.spot_checks,
            spot_check_cost_s=self.spot_check_cost_s,
            isolation_times=self.isolation_times,
            attackers_isolated=self.attackers_isolated,
            attackers_escaped=self.attackers_escaped,
            receipts=self.receipts,
            disputes=self.disputes,
            disputes_by_malicious=self.disputes_by_malicious,
            graduation_times=self.graduation_times,
            departed_probationary=self.departed_probationary,
            readmit_times=self.readmit_times,
            relocations_not_readmitted=self.relocations_not_readmitted,
            exposure_events=self.exposure_events,
            migrations=dict(self.migrations),
            transfers=self.transfers,
            rescued=self.rescued,
            vehicle_energy_j=self.vehicle_energy_j,
            imbalance=self.imbalance,
            cover_ups=self.cover_ups,
            whitewashes=self.whitewashes,
            dag_jobs=self.dag_jobs, dag_on_time=self.dag_on_time,
            dag_late=self.dag_late, dag_failed=self.dag_failed,
            honest_refused=self.honest_refused,
            kept=dict(self.kept),
            ballots_stuffed=self.ballots_stuffed,
            capped_evidence=self.capped_evidence,
            **kwargs,
        )


def realised_reward(cfg: SimConfig, criticality: Criticality, outcome: Outcome, response_s: float,
                    energy: float = 0.0, imbalance: float = 0.0, migrations: int = 0) -> float:
    """Reward from what actually happened, not from what the ledger believes (D-04).

    Trust does not appear here. A node the ledger has not caught yet is not free, and a node
    with stale-low trust is not punished for delivering. The design allows trust back in only as
    potential-based shaping, which provably cannot change the optimal policy - but that shaping
    is not implemented; the learner is trained on this realised reward alone.
    """
    w = cfg.tasks.classes[criticality].reward_weights
    spec = cfg.tasks.classes[criticality]
    r = 0.0
    if outcome is Outcome.COMPLETED:
        r += w["done"] - w["response"] * (response_s / spec.deadline_s)
    elif outcome is Outcome.LATE:
        r += w["done"] - w["response"] * (response_s / spec.deadline_s) - w["deadline_miss"]
    elif outcome is Outcome.CORRUPTED:
        r -= w["wrong"]
    else:  # DROPPED or ORPHANED
        r -= w["drop"]
    if cfg.extended_reward:
        # D-32. Each term is on a scale where 1 means "as bad as the obvious reference":
        #   energy     - vehicle joules spent, relative to running the task on board;
        #   imbalance  - how far above the zone's mean backlog the chosen node was, in deadlines;
        #   migrations - how many times the task had to be moved.
        # SecurityRisk is still deliberately absent (D-04): a reward that reads the ledger's
        # belief trains the policy to agree with the ledger, not to be safe.
        r -= w.get("energy", 0.0) * energy
        r -= w.get("load_imbalance", 0.0) * imbalance
        r -= w.get("migration", 0.0) * migrations
    return r
