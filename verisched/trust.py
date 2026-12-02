"""Four-dimensional trust with evidence-age decay (D-03).

The update differs from RewardChain's Eq. 4 in one structural way: their exponential runs on
absolute time t, which makes every reward and penalty shrink toward zero as a run proceeds. In
a continuously running system that freezes trust and leaves late-arriving nodes unscoreable.
Here the exponential runs on the *age of the belief*, a = t - t_prev.

Three asymmetries do the actual defensive work:

  * penalties are larger than rewards            (delta_down >> delta_up)
  * good standing goes stale faster than bad     (alpha_good >> alpha_bad)
  * violations never decay at all

The second is what stops an on-off attacker from idling its way back to clean, and the third is
what survives an attacker that knows the decay rule and waits (D-08, K2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional

from verisched.config import TrustConfig
from verisched.enums import Criticality, TrustDim
from verisched.records import Receipt, ResourceCommitment, ViolationRecord
from verisched.tasks import Task
from verisched.util import clip, ratio_score

ALL_DIMS = tuple(TrustDim)


@dataclass(frozen=True)
class TrustView:
    """A read-only snapshot taken from an agent's cached mirror.

    Carries ``as_of`` because the mirror is stale by design: reads are a memory lookup, writes
    settle in seconds. The staleness window is an attack surface, so it is visible to whoever
    reads the view rather than hidden inside the ledger.
    """

    node_id: str
    operator_id: str
    values: Mapping[TrustDim, float]
    uncertainty: float
    evidence_count: int
    violations: int
    as_of: float
    confidence: Mapping[TrustDim, float] = field(default_factory=dict)
    """Per-dimension c_d = S_d / (S_d + k): how much this dimension has actually been
    measured, as opposed to how much it is weighted. The two are very different for
    correctness, and that gap is what ``evidence_weighted`` corrects for."""
    evidence_weighted: bool = False
    prior: float = 0.5
    # The dispute flag deliberately does NOT live here (D-16). It is not trust: it comes from
    # the detector, not from any evidence the trust update saw. Keeping it off this object is
    # what stops the Phase 2 GAT from ingesting it along with the trust features — if the
    # attention gate learned from the detector, the trust-in-attention claim would be
    # untestable. It travels on CandidateView instead.

    def weighted(self, weights: Mapping[TrustDim, float]) -> float:
        """T_{i,k}: the per-criticality weighted trust scalar.

        Under ``evidence_weighted`` each class weight is scaled by that dimension's confidence
        and the result renormalised, so weight vacated by an unmeasured dimension is
        redistributed across the measured ones rather than being spent on a number that is
        still sitting at the prior. With no evidence anywhere the answer is the prior, which is
        the same thing the unweighted form returns.
        """
        if not self.evidence_weighted or not self.confidence:
            return sum(weights[d] * self.values[d] for d in ALL_DIMS)
        effective = {d: weights[d] * self.confidence.get(d, 0.0) for d in ALL_DIMS}
        total = sum(effective.values())
        if total <= 1e-12:
            return self.prior
        return sum(effective[d] * self.values[d] for d in ALL_DIMS) / total

    def is_probationary(self, threshold: float) -> bool:
        """Probation ends when uncertainty falls, not when a clock runs out (D-07)."""
        return self.uncertainty > threshold

    def min_dimension(self) -> float:
        return min(self.values.values())


class _Book:
    """One node's beliefs over the four dimensions, on one evidence stream.

    A node keeps a global book and, under class segmentation, one book per criticality class.
    Splitting the state this way is what lets the safety-critical score be computed from
    safety-critical evidence alone.
    """

    __slots__ = ("values", "history", "mass", "last_update")

    def __init__(self, cfg: TrustConfig, now: float) -> None:
        self.values: Dict[TrustDim, float] = {d: cfg.prior for d in ALL_DIMS}
        self.history: Dict[TrustDim, float] = {d: cfg.prior for d in ALL_DIMS}
        self.mass: Dict[TrustDim, float] = {d: 0.0 for d in ALL_DIMS}
        self.last_update: Dict[TrustDim, float] = {d: now for d in ALL_DIMS}


class TrustState:
    """Mutable trust for one node, living in ledger world state.

    Reads never mutate: ``read`` applies staleness drift to a copy so that reading trust more
    often cannot change it. Only ``observe`` writes.
    """

    def __init__(self, node_id: str, operator_id: str, cfg: TrustConfig, now: float) -> None:
        self.node_id = node_id
        self.operator_id = operator_id
        self.cfg = cfg
        self.registered_at = now
        self._global = _Book(cfg, now)
        self.segments: Dict[Criticality, _Book] = {}
        """Per-class evidence books (D-28). Populated lazily: a node that has never been given
        safety-critical work simply has no safety-critical book, which reads as the prior - the
        conservative answer, and the one the cold start actually deserves."""
        self.violations: List[ViolationRecord] = []
        self.evidence_count = 0

    # The global book stays reachable under its old names so that everything reading trust -
    # tests, features, the demo - keeps working unchanged.
    @property
    def values(self) -> Dict[TrustDim, float]:
        return self._global.values

    @property
    def history(self) -> Dict[TrustDim, float]:
        return self._global.history

    @property
    def mass(self) -> Dict[TrustDim, float]:
        return self._global.mass

    @property
    def last_update(self) -> Dict[TrustDim, float]:
        return self._global.last_update

    # -- decay ---------------------------------------------------------------------------

    def _aged(self, dim: TrustDim, now: float, book: Optional["_Book"] = None) -> tuple[float, float]:
        """Apply staleness drift toward the prior, and decay the evidence mass.

        Good standing decays at alpha_good, bad standing at alpha_bad << alpha_good. Absence of
        evidence is not evidence of reliability, but neither is it absolution.
        """
        cfg = self.cfg
        book = book if book is not None else self._global
        age = max(0.0, now - book.last_update[dim])
        if cfg.model in ("beta", "receipt_beta"):
            # Forgetting shrinks both counts alike, so the mean drifts back toward the prior.
            mass = book.mass[dim] * math.exp(-cfg.alpha_mass * age)
            return (mass * book.history[dim] + 2.0 * cfg.prior) / (mass + 2.0), mass
        value = book.values[dim]
        rate = cfg.alpha_good if value >= cfg.prior else cfg.alpha_bad
        drifted = cfg.prior + (value - cfg.prior) * math.exp(-rate * age)
        mass = book.mass[dim] * math.exp(-cfg.alpha_mass * age)
        return drifted, mass

    # -- update --------------------------------------------------------------------------

    def observe(self, dim: TrustDim, r: float, now: float, detail: str = "",
                criticality: Optional[Criticality] = None) -> Optional[ViolationRecord]:
        """Incorporate one outcome signal R in [0, 1] for one dimension.

        Written to the global book and, when the class is known, to that class's book as well.
        The two are kept in parallel rather than one derived from the other, because the
        segmented and unsegmented reads are an ablation pair and both have to be available from
        the same run.

        Returns a ViolationRecord if this observation pushed the dimension below the violation
        threshold for the first time, else None. Violations stay global on purpose: a permanent
        record of having fallen below the floor is a statement about the node, not about one
        class of its traffic.
        """
        if criticality is not None:
            book = self.segments.get(criticality)
            if book is None:
                book = self.segments[criticality] = _Book(self.cfg, now)
            self._apply(book, dim, r, now, criticality)
        return self._apply_global(dim, r, now, detail, criticality)

    def _steps(self, criticality: Optional[Criticality]) -> tuple:
        """(reward step, penalty step) for evidence from this class (D-36)."""
        cfg = self.cfg
        index = {Criticality.SAFETY_CRITICAL: 0, Criticality.EFFICIENCY: 1,
                 Criticality.BEST_EFFORT: 2}.get(criticality)
        if index is None:
            return cfg.delta_up, cfg.delta_down
        return (cfg.delta_up * cfg.severity_up[index],
                min(1.0, cfg.delta_down * cfg.severity_down[index]))

    def _apply(self, book: "_Book", dim: TrustDim, r: float, now: float,
               criticality: Optional[Criticality] = None) -> None:
        """The update maths, on whichever book. No violation bookkeeping."""
        cfg = self.cfg
        if cfg.model in ("beta", "receipt_beta"):
            self._beta(book, dim, r, now)
            return
        up, down = self._steps(criticality)
        value, mass = self._aged(dim, now, book)
        if r > cfg.sigma_hi:
            r_hat = (r - cfg.sigma_hi) / (1.0 - cfg.sigma_hi)
            value = value + up * r_hat * (1.0 - value)
        elif r < cfg.sigma_lo:
            r_hat = (cfg.sigma_lo - r) / cfg.sigma_lo
            value = value - down * r_hat * value
        book.history[dim] = (mass * book.history[dim] + r) / (mass + 1.0)
        value = (1.0 - cfg.gamma_hist) * value + cfg.gamma_hist * book.history[dim]
        book.values[dim] = clip(value)
        book.mass[dim] = mass + 1.0
        book.last_update[dim] = now

    def _apply_global(self, dim: TrustDim, r: float, now: float, detail: str = "",
                      criticality: Optional[Criticality] = None) -> Optional[ViolationRecord]:
        cfg = self.cfg
        if cfg.model in ("beta", "receipt_beta"):
            was_above_violation = self._aged(dim, now)[0] >= cfg.violation_threshold
            self._beta(self._global, dim, r, now)
            self.evidence_count += 1
            return self._violation(dim, now, detail, was_above_violation)
        up, down = self._steps(criticality)
        value, mass = self._aged(dim, now)
        was_above_violation = value >= cfg.violation_threshold

        if r > cfg.sigma_hi:
            # Clear success. Bounded multiplicative gain: trust is slow to earn.
            r_hat = (r - cfg.sigma_hi) / (1.0 - cfg.sigma_hi)
            value = value + up * r_hat * (1.0 - value)
        elif r < cfg.sigma_lo:
            # Clear failure. Large multiplicative loss: trust is fast to lose.
            r_hat = (cfg.sigma_lo - r) / cfg.sigma_lo
            value = value - down * r_hat * value
        # else: dead band. T is untouched; only the evidence mass moves, so an ambiguous
        # outcome reduces uncertainty without being read as either good or bad behaviour.

        # Decay-weighted history mean (RewardChain Eq. 5), on the same evidence-age clock.
        self._global.history[dim] = (mass * self._global.history[dim] + r) / (mass + 1.0)
        value = (1.0 - cfg.gamma_hist) * value + cfg.gamma_hist * self._global.history[dim]

        self._global.values[dim] = clip(value)
        self._global.mass[dim] = mass + 1.0
        self._global.last_update[dim] = now
        self.evidence_count += 1
        return self._violation(dim, now, detail, was_above_violation)

    def _beta(self, book: "_Book", dim: TrustDim, r: float, now: float) -> None:
        """Beta reputation: history is the forgotten mean rating, mass the forgotten count."""
        _, mass = self._aged(dim, now, book)
        book.history[dim] = (mass * book.history[dim] + r) / (mass + 1.0)
        book.mass[dim] = mass + 1.0
        book.values[dim] = clip((book.mass[dim] * book.history[dim] + 2.0 * self.cfg.prior)
                                / (book.mass[dim] + 2.0))
        book.last_update[dim] = now

    def _violation(self, dim: TrustDim, now: float, detail: str,
                   was_above_violation: bool) -> Optional[ViolationRecord]:
        cfg = self.cfg
        if was_above_violation and self._global.values[dim] < cfg.violation_threshold:
            record = ViolationRecord(
                node_id=self.node_id,
                operator_id=self.operator_id,
                dimension=dim.value,
                recorded_at=now,
                detail=detail or f"{dim.value} fell below {cfg.violation_threshold}",
            )
            self.violations.append(record)
            return record
        return None

    # -- read ----------------------------------------------------------------------------

    def read(self, now: float, criticality: Optional[Criticality] = None) -> TrustView:
        """A snapshot. With ``criticality`` and class segmentation on, it is built from that
        class's evidence alone (D-28).

        No backoff to the global book, and that is the design decision. Backing off would let a
        node inherit the reputation it earned on cheap traffic when it is assessed for critical
        traffic, which is the exact leak segmentation exists to close: measured, an attacker
        that defects only on safety-critical work carried *higher* global correctness than
        honest nodes (0.607 against 0.552), because it delivered the other three quarters of
        its traffic properly and spot-checks scored it for doing so. A node with no
        safety-critical record therefore reads at the prior for safety-critical work - it is
        not condemned, it is simply unproven, and probes (D-27) are how it stops being so.
        """
        cfg = self.cfg
        book = self._global
        if cfg.class_segmented and criticality is not None:
            book = self.segments.get(criticality) or _Book(cfg, self.registered_at)
        values, masses, confidence = {}, [], {}
        for dim in ALL_DIMS:
            value, mass = self._aged(dim, now, book)
            values[dim] = clip(value)
            masses.append(mass)
            confidence[dim] = mass / (mass + cfg.evidence_weight_k)
        # Mean across dimensions, deliberately including correctness. Correctness evidence
        # only arrives on spot-checked tasks, so a node with a long punctual record but no
        # verification stays measurably uncertain — which is the conservative reading, and
        # what makes spot-check sampling worth biasing toward probationary nodes.
        mean_mass = sum(masses) / len(masses)
        return TrustView(
            node_id=self.node_id,
            operator_id=self.operator_id,
            values=values,
            uncertainty=1.0 / (1.0 + mean_mass),
            evidence_count=self.evidence_count,
            violations=len(self.violations),
            as_of=now,
            confidence=confidence,
            evidence_weighted=cfg.evidence_weighted,
            prior=cfg.prior,
        )


def evidence_from_receipt(
    receipt: Receipt,
    task: Task,
    commitment: ResourceCommitment,
    correctness_verified: Optional[bool] = None,
    resolved_for_node: bool = False,
    dispute_path_enabled: bool = True,
) -> Dict[TrustDim, float]:
    """Turn one attested receipt into per-dimension outcome signals.

    Every signal here derives from a record the scored node did not author (D-01). Correctness
    is the exception that costs money: it is only present when the task was spot-checked, so
    ``correctness_verified`` is None for the large majority of receipts.

    A disputed receipt yields *nothing* (D-12). The two accounts of what happened cannot both
    be true and the ledger has no way to pick between them from one interaction, so neither
    party's trust moves. ``resolved_for_node`` is the exception: once the dispute registry has
    flagged the vehicle, its silence stops counting as a claim and the node's own timestamp is
    accepted.
    """
    evidence: Dict[TrustDim, float] = {}

    if receipt.disputed and not dispute_path_enabled:
        # The v1 rule, kept as a control: a missing counter-signature convicts, whatever the
        # node says. This is what lets a selfish vehicle destroy an honest node's availability
        # and timeliness scores by staying quiet, and the ablation measures exactly that.
        return _nondelivery_evidence(correctness_verified)

    if receipt.disputed and not resolved_for_node:
        return evidence

    if receipt.disputed and resolved_for_node:
        # Resolved in the node's favour: score it on the time it claimed, which is now the
        # only account left standing.
        claim = receipt.node_claim
        assert claim is not None
        elapsed = claim.claimed_completed_at - receipt.assigned_at
        evidence[TrustDim.AVAILABILITY] = 1.0
        evidence[TrustDim.TIMELINESS] = ratio_score(elapsed / max(receipt.budget_s, 1e-9))
        promised = commitment.estimated_completion_s(task)
        evidence[TrustDim.HONESTY] = ratio_score(elapsed / max(promised, 1e-9))
        if correctness_verified is not None:
            evidence[TrustDim.CORRECTNESS] = 1.0 if correctness_verified else 0.0
        return evidence

    if not receipt.delivered:
        # No counter-signature inside the timeout and nothing contesting it. Covers both a
        # silent drop and a node that drove out of range mid-execution: from the requester's
        # side these are one event.
        return _nondelivery_evidence(correctness_verified)

    elapsed = receipt.elapsed_s or 0.0
    evidence[TrustDim.AVAILABILITY] = 1.0
    evidence[TrustDim.TIMELINESS] = ratio_score(elapsed / max(receipt.budget_s, 1e-9))

    # Honesty: delivered against promised. A node under transient load lands in the dead band;
    # a node that advertised an empty queue it did not have does not.
    promised = commitment.estimated_completion_s(task)
    evidence[TrustDim.HONESTY] = ratio_score(elapsed / max(promised, 1e-9))

    if correctness_verified is not None:
        evidence[TrustDim.CORRECTNESS] = 1.0 if correctness_verified else 0.0
    return evidence


def _nondelivery_evidence(correctness_verified: Optional[bool]) -> Dict[TrustDim, float]:
    evidence = {
        TrustDim.AVAILABILITY: 0.0,
        TrustDim.TIMELINESS: 0.0,
        TrustDim.HONESTY: 0.0,
    }
    if correctness_verified is not None:
        evidence[TrustDim.CORRECTNESS] = 0.0
    return evidence


def class_weights(criticality: Criticality, classes: Mapping[Criticality, object]) -> Mapping[TrustDim, float]:
    return classes[criticality].trust_weights  # type: ignore[attr-defined]
