"""What a scheduler is allowed to see, and the eligibility mask every variant shares.

``CandidateView`` is the provenance split made structural: a policy receives a falsifiable
advertisement and an attested trust view, and has no access whatsoever to the node's true
state. Any policy that could beat the liars by reading ground truth would be measuring nothing,
so the type is the enforcement.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Sequence

from verisched.config import SimConfig
from verisched.enums import Criticality, TrustDim
from verisched.records import ResourceCommitment
from verisched.tasks import Task
from verisched.trust import TrustView

_UNKNOWN_UNCERTAINTY = 1.0


class _Transfer:
    """Sentinel a policy returns to hand the task to the neighbouring zone's agent (D-31)."""

    def __repr__(self) -> str:  # pragma: no cover
        return "TRANSFER"


TRANSFER = _Transfer()


class _Keep:
    """Sentinel a policy returns at a rescheduling decision to leave the task where it is
    (D-35). Only offered when a trigger has fired on a running task and waiting is possible."""

    def __repr__(self) -> str:  # pragma: no cover
        return "KEEP"


KEEP = _Keep()

RESCHEDULE_REASONS = ("overdue", "vehicle_moved", "distrusted", "node_departed")
"""Why a running task is being reconsidered. The agent sees which one, because the right answer
differs: a node that left cannot be waited for, an overdue one sometimes can."""


@dataclass(frozen=True)
class DecisionContext:
    """What a scheduling agent can see beyond the candidate list (D-30, D-31).

    Built by the environment only for policies that ask for it (``wants_graph``), because the
    vehicle-by-node edge matrix costs real time to assemble and no heuristic reads it.

    * ``vehicles`` - one row per vehicle in the zone, the requester first. Position, speed,
      heading, time left in the zone, task load, deadline.
    * ``edges`` - one row per (vehicle, candidate) pair: latency, bandwidth, distance,
      connection time, whether the link is direct radio, whether the node is already serving
      that vehicle. The brief's edge features.
    * ``global_state`` - a summary of every zone, for the centralised critic only. The actor
      never reads it, which is what keeps execution decentralised (D-31).
    """

    vehicles: Any
    edges: Any
    global_state: Any
    remaining_s: float
    migration: bool = False
    can_transfer: bool = False
    rsus: Any = None
    """Two RSU vertices (D-35): the zone deciding, and the neighbour the vehicle is heading
    into - the transfer target. What each RSU can observe and share over the backhaul: node
    count, share of nodes the ledger trusts, claimed queue, backlog, vehicles present."""
    rsu_mask: Any = None
    can_keep: bool = False
    reason: str = ""
    overrun: float = 0.0
    """Elapsed time of the running attempt over what its node promised, at a reschedule."""


@dataclass(frozen=True)
class CandidateView:
    """One candidate node as the scheduler sees it."""

    node_id: str
    advert: ResourceCommitment
    """Self-reported. Free to write, and therefore free to falsify."""

    trust: Optional[TrustView]
    """Ledger-attested, or None when the node has no visible record yet (the Fog-B case)."""

    predicted_contact_s: float
    """Estimated, not observed. Mobility risk enters the decision here."""

    dispute_flagged: bool = False
    """Detector output, carried separately from ``trust`` on purpose (D-16). It is not a
    trust dimension and must not be encoded as one: a Phase 2 attention gate that learned from
    this would make the trust-in-attention claim untestable."""

    link: Optional["VehicleLink"] = None
    """The requesting vehicle's link to this node: the brief's edge features (D-30). None only
    for requests with no vehicle behind them, such as RSU probes."""

    twin: Optional["TwinView"] = None
    """The RSUs' digital twin of this node (D-44): outstanding work they assigned it and the
    speed its deliveries showed. Built from observation; the advert enters only as a cap."""

    def estimated_completion_s(self, task: Task) -> float:
        """The node's own promise. Minimum-completion-time scheduling optimises exactly this,
        which is why a node that lies about its queue wins the argmin."""
        return self.advert.estimated_completion_s(task)

    def weighted_trust(self, weights: Mapping[TrustDim, float], prior: float) -> float:
        if self.trust is None:
            return prior
        return self.trust.weighted(weights)

    @property
    def uncertainty(self) -> float:
        return _UNKNOWN_UNCERTAINTY if self.trust is None else self.trust.uncertainty

    @property
    def violations(self) -> int:
        return 0 if self.trust is None else self.trust.violations

    def survives_contact(self, task: Task, margin: float = 1.0) -> bool:
        """Will the node still be here when the result is due? A node leaving is fatal to the
        task; a vehicle driving out of radio range is not - the result is relayed - so only
        the node's own contact time decides this."""
        return self.predicted_contact_s >= margin * self.estimated_completion_s(task)


class SchedulingPolicy(ABC):
    """Decentralised execution: one call per task, over whatever candidates exist right now.

    The candidate list changes length every step. Nothing in this interface has a dimension
    that depends on it — the same property the pointer-style action head gives the learned
    policy in Phase 2.
    """

    name: str = "policy"

    wants_graph: bool = False
    """Whether the environment should build a ``DecisionContext`` for this policy."""

    @abstractmethod
    def select(self, task: Task, candidates: Sequence[CandidateView], now: float,
               context: Optional[DecisionContext] = None):
        """Return the chosen candidate, None to run on board, ``TRANSFER`` to hand the task
        to the neighbouring zone the vehicle is heading into, or - at a rescheduling decision
        only - ``KEEP`` to leave a running task where it is. Heuristics never transfer or
        keep, so for them a triggered reschedule always moves the task, as before D-35."""

    def reset(self) -> None:
        ...

    def on_outcome(self, task_id: str, reward: float) -> None:
        """Called when a task this policy scheduled finally settles.

        The reward is realised (D-04): observed drops, deadline misses and verified-wrong
        results, never the ledger's opinion of the node. It arrives hundreds of milliseconds
        after the decision, which is why a learner has to hold the transition open rather than
        score it inline. Heuristics ignore it.
        """


def eligible_candidates(
    task: Task, candidates: Sequence[CandidateView], cfg: SimConfig
) -> List[CandidateView]:
    """Two independent gates, applied identically to every variant that has them (D-06, D-16).

    Kept out of the policies themselves so that no variant can quietly opt in or out: if only
    the proposed system carried the floor, the headline gap would partly be measuring the
    floor rather than the mechanism it claims to demonstrate.

    The **trust gate** (floor, violations, no-record) and the **detector gate** (dispute flag)
    are switched separately, because with both on a malicious fog node is excluded twice over
    and the result cannot be attributed to either. Running the trust variants with the detector
    off is what makes "trust did this" a measurement rather than an assumption.
    """
    if not cfg.ledger.enabled:
        return list(candidates)

    spec = cfg.tasks.classes[task.criticality]
    trust_gate = cfg.trust_floor_enabled and spec.trust_floor > 0.0
    detector_gate = cfg.disputes.detector_enabled or cfg.disputes.urgent_detector
    if not (trust_gate or detector_gate):
        return list(candidates)

    out: List[CandidateView] = []
    near: List[CandidateView] = []
    """Urgent candidates refused only for being just under the floor (small-pool fallback)."""
    fallback = (cfg.urgent_fallback_min > 0 and task.is_safety_critical and trust_gate
                and cfg.eligibility_mode != "lcb")
    for c in candidates:
        if detector_gate and c.dispute_flagged and task.is_safety_critical:
            # A contesting dropper never gets a trust dimension scored against it — every one
            # of its failures is a disputed receipt. This gate is the only thing that catches
            # it, and it is deliberately separable from the trust gate (D-16).
            continue
        if trust_gate:
            if c.violations > 0 and task.is_safety_critical:
                # Violations never decay, so a node caught once is permanently ineligible for
                # the top class regardless of how its trust recovers.
                continue
            if cfg.eligibility_mode == "lcb":
                # Continuous: how little is known about a node discounts it rather than
                # banning it, so candidates spread out by evidence instead of piling up on
                # the prior (D-24). A node with no record is handled by the same expression,
                # scoring prior - kappa, so it needs no special case.
                score = c.weighted_trust(spec.trust_weights, cfg.trust.prior)
                score -= cfg.lcb_kappa * c.uncertainty
                if score < spec.trust_floor:
                    continue
            else:
                if c.trust is None:
                    # No visible record at all. Ineligible for any class that carries a floor,
                    # which confines an unproven node to best-effort traffic during probation.
                    continue
                if c.trust.weighted(spec.trust_weights) < spec.trust_floor:
                    if fallback and (c.trust.weighted(spec.trust_weights)
                                     >= spec.trust_floor - cfg.urgent_fallback_margin):
                        near.append(c)
                    continue
        out.append(c)
    if fallback and len(out) < cfg.urgent_fallback_min:
        out.extend(near)
    return out


# The probation rules moved to verisched.probation, because what they solve is structural
# rather than specific to one policy: optimism-under-uncertainty exploration fails whenever
# the observable features are adversarial, and every variant needs the answer.
