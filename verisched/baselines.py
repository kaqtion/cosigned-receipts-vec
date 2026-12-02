"""Non-learning baselines.

Minimum Completion Time is the important one. It is not a strawman built to lose: it is the
standard latency-optimising choice and it is what most of the offloading literature reduces
to. It loses to a liar *by construction*, because the quantity it minimises is a number the
candidate wrote about itself. Demonstrating that needs no trained policy at all (D-09).
"""

from __future__ import annotations

import random
from typing import Optional, Sequence

from verisched.config import SimConfig
from verisched import streams
from verisched.policy import CandidateView, SchedulingPolicy
from verisched.probation import ProbationPolicy
from verisched.streams import RngStreams
from verisched.tasks import Task


class RoundRobin(SchedulingPolicy):
    """Ignores state entirely. The floor for any comparison: no information, no exploitation."""

    name = "round_robin"

    def __init__(self, cfg: SimConfig) -> None:
        self.cfg = cfg
        self._counter = 0

    def select(self, task: Task, candidates: Sequence[CandidateView], now: float,
               context=None) -> Optional[CandidateView]:
        if not candidates:
            return None
        ordered = sorted(candidates, key=lambda c: c.node_id)
        choice = ordered[self._counter % len(ordered)]
        self._counter += 1
        return choice

    def reset(self) -> None:
        self._counter = 0


class MinimumCompletionTime(SchedulingPolicy):
    """argmin over the candidate's *own claim* about how fast it would finish.

    This is the attack surface stated as an algorithm. A node that advertises an empty queue
    and a strong link wins this argmin every time, so the scheduler preferentially selects
    exactly the nodes lying hardest in the attractive direction.
    """

    name = "mct"

    def __init__(self, cfg: SimConfig) -> None:
        self.cfg = cfg

    def select(self, task: Task, candidates: Sequence[CandidateView], now: float,
               context=None) -> Optional[CandidateView]:
        if not candidates:
            return None
        return min(candidates, key=lambda c: c.estimated_completion_s(task))


class MobilityAware(SchedulingPolicy):
    """MCT, but refuses nodes predicted to leave before the task returns.

    Worth having as a separate row because it fixes a real failure mode (orphaned tasks) and
    fixes nothing at all about dishonesty — a liar is happy to stay in range and drop the task.
    """

    name = "mobility_aware"

    def __init__(self, cfg: SimConfig, margin: float = 1.5) -> None:
        self.cfg = cfg
        self.margin = margin

    def select(self, task: Task, candidates: Sequence[CandidateView], now: float,
               context=None) -> Optional[CandidateView]:
        if not candidates:
            return None
        survivors = [c for c in candidates if c.survives_contact(task, self.margin)]
        pool = survivors or candidates
        return min(pool, key=lambda c: c.estimated_completion_s(task))


class TrustThreshold(SchedulingPolicy):
    """Threshold on trust, then minimum completion time among the survivors.

    The standard hand-written defence, and the baseline the learned policy actually has to
    beat — not MCT. Note what it cannot do: the threshold is a single scalar cut, so a node
    whose aggregate trust clears the bar still wins the argmin on the strength of a claim
    nobody checked. Discounting the claim in proportion to the claimant's honesty is a
    different operation from excluding the claimant, and a linear discount does not survive a
    ten-fold lie. That gap is the argument for putting trust inside the attention mechanism
    rather than in front of it.
    """

    name = "trust_threshold"

    def __init__(self, cfg: SimConfig, margin: float = 0.1, rng: Optional[random.Random] = None) -> None:
        self.cfg = cfg
        self.margin = margin
        # The PROBATION stream (D-15). Falls back to its own derivation so the policy is
        # usable standalone in tests, but the environment always supplies the shared bundle.
        self.rng = rng or RngStreams(cfg.seed).stream(streams.PROBATION)
        self.probation = ProbationPolicy(cfg)

    def select(self, task: Task, candidates: Sequence[CandidateView], now: float,
               context=None) -> Optional[CandidateView]:
        if not candidates:
            return None
        explore = self.probation.reserve(task, candidates, self.rng)
        if explore is not None:
            return explore  # type: ignore[return-value]

        spec = self.cfg.tasks.classes[task.criticality]
        prior = self.cfg.trust.prior

        def effective_trust(c: CandidateView) -> float:
            # Exploration bonus on cheap traffic only. It ranks; the reservation above is what
            # actually opens the door for an unknown node (D-14).
            return min(1.0, c.weighted_trust(spec.trust_weights, prior) + self.probation.bonus(c, task))

        bar = spec.trust_floor + self.margin
        survivors = [c for c in candidates if effective_trust(c) >= bar]
        if not survivors:
            # Nothing clears the bar. Take the most trusted candidate rather than the fastest
            # claim, which is the conservative reading of an unhelpful choice.
            return max(candidates, key=effective_trust)
        return min(survivors, key=lambda c: self.estimate(c, task))

    def estimate(self, c: CandidateView, task: Task) -> float:
        """What survivors are ranked by: the node's own promise."""
        return c.estimated_completion_s(task)


class TrustRanked(TrustThreshold):
    """Trust-threshold, but ranking survivors by trust, highest first, with the claim only as a
    tie-break: how reputation systems usually pick a provider (e.g. REVS-T). An unchecked claim
    cannot win the choice on its own here."""

    name = "trust_ranked"

    def select(self, task: Task, candidates: Sequence[CandidateView], now: float,
               context=None) -> Optional[CandidateView]:
        if not candidates:
            return None
        explore = self.probation.reserve(task, candidates, self.rng)
        if explore is not None:
            return explore  # type: ignore[return-value]
        spec = self.cfg.tasks.classes[task.criticality]
        prior = self.cfg.trust.prior

        def effective_trust(c: CandidateView) -> float:
            return min(1.0, c.weighted_trust(spec.trust_weights, prior) + self.probation.bonus(c, task))

        bar = spec.trust_floor + self.margin
        survivors = [c for c in candidates if effective_trust(c) >= bar] or list(candidates)
        return min(survivors, key=lambda c: (-round(effective_trust(c), 6), self.estimate(c, task)))


class TwinThreshold(TrustThreshold):
    """Trust-threshold, but ranking survivors by the digital twin's estimate (D-44) instead of
    the node's own promise. The twin knows the work the RSUs gave each node and the speed its
    deliveries showed, so a queue claim or a CPU claim changes nothing it computes."""

    name = "twin_threshold"

    def estimate(self, c, task) -> float:
        if c.twin is None:
            return c.estimated_completion_s(task)
        return c.twin.completion_s(task, c.link, c.advert)


BASELINES = {
    RoundRobin.name: RoundRobin,
    MinimumCompletionTime.name: MinimumCompletionTime,
    MobilityAware.name: MobilityAware,
    TrustThreshold.name: TrustThreshold,
    TwinThreshold.name: TwinThreshold,
    TrustRanked.name: TrustRanked,
}


def make_policy(name: str, cfg: SimConfig, rng_streams: Optional[RngStreams] = None) -> SchedulingPolicy:
    if name not in BASELINES:
        raise KeyError(f"unknown policy {name!r}; available: {sorted(BASELINES)}")
    policy_cls = BASELINES[name]
    if issubclass(policy_cls, TrustThreshold):
        bundle = rng_streams or RngStreams(cfg.seed)
        return policy_cls(cfg, margin=cfg.rule_margin, rng=bundle.stream(streams.PROBATION))
    return policy_cls(cfg)
