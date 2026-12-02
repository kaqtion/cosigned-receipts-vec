"""Probation: how an unproven node earns the evidence that would let it be trusted (D-14).

This is a named component rather than a helper inside one policy, because the problem it
solves is structural and applies to every variant, including the learned ones.

**Optimism under uncertainty fails when the features are adversarial.** The standard
cold-start answer is an exploration bonus: score a candidate at `value + kappa * uncertainty`
so poorly-known nodes get tried. That works when the value estimate is an unbiased sample of a
real quantity. Here the value estimate is a number the candidate wrote about itself, and it is
unbounded in the attractive direction. The bonus term is bounded by `kappa`; a fabricated
advertisement is not. So the liar wins the argmin regardless of kappa, the honest unknown node
is never selected, its uncertainty never falls, and it stays in probation permanently.

The first working version of this simulator implemented the bonus alone and deadlocked exactly
that way. That is not a bug in the bonus — it is a property of optimism-under-uncertainty
exploration in a setting where the observable features are themselves adversarial, and it
generalises beyond this system. Any UCB-style rule over self-reported features has it.

**What works instead is reserving traffic.** A bounded fraction of best-effort tasks goes to
the least-known candidate *regardless of what anyone advertises*. Reservation does not compete
on the corrupted channel at all, so it cannot be outbid. The cost is bounded by the budget and
paid entirely in best-effort latency, so it never touches a safety-critical deadline.

Both mechanisms are kept: the bonus still helps rank among candidates that have already
cleared eligibility, and the reservation is what closes the evidence loop.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional, Sequence

from verisched.config import SimConfig
from verisched.enums import Criticality


@dataclass(frozen=True)
class ProbationPolicy:
    """The exploration rule, as a component every scheduling variant shares."""

    cfg: SimConfig

    # -- graduation -----------------------------------------------------------------------

    def is_probationary(self, uncertainty: float) -> bool:
        """Probation ends when uncertainty falls, not when a clock runs out. A time window
        does not work here because the clock runs whether or not evidence arrives."""
        return uncertainty > self.cfg.trust.uncertainty_graduation

    # -- exploration ----------------------------------------------------------------------

    def reserve(
        self, task, candidates: Sequence, rng: random.Random
    ) -> Optional[object]:
        """Route a bounded fraction of best-effort tasks to the least-known candidate.

        Deliberately ignores every advertised quantity. That is the point: the reservation is
        the one selection path an attacker cannot win by lying, because nothing it reports is
        an input to it.
        """
        cfg = self.cfg
        if task.criticality is not Criticality.BEST_EFFORT or not cfg.ledger.enabled:
            return None
        # Draw first, then test. Short-circuiting on the budget would make the draw count
        # depend on the very parameter being swept, unpairing the sweep against itself (D-15).
        roll = rng.random()
        budget = self.effective_budget(len(candidates))
        if budget <= 0.0 or roll >= budget:
            return None
        unknown = [c for c in candidates if self.is_probationary(c.uncertainty)]
        if not unknown:
            return None
        # Ties are broken at random, and they are the common case: a node that has never been
        # scored has uncertainty exactly 1.0, so most of the probationary set is tied. `max`
        # resolves ties by iteration order and therefore returned the *same* node every time,
        # which meant raising the reservation sent more traffic to one node rather than
        # covering more of them. Coverage was flat against the budget because of it.
        highest = max(c.uncertainty for c in unknown)
        tied = [c for c in unknown if c.uncertainty >= highest - 1e-9]
        return rng.choice(tied)

    def effective_budget(self, n_candidates: int) -> float:
        """Reservation scaled to the candidate pool.

        A fixed fraction covers a fixed *amount* of traffic, not a fixed amount per candidate,
        so it thins out as the pool grows. At three zones and ~143 candidates the tuned-for-22
        budget left two thirds of live nodes never scored, and trust-based eligibility
        collapsed to has-evidence-or-not as a result.
        """
        cfg = self.cfg
        if cfg.probation_pool_reference <= 0 or n_candidates <= 0:
            return cfg.probation_budget
        scaled = cfg.probation_budget * (n_candidates / cfg.probation_pool_reference)
        return min(cfg.probation_budget_cap, scaled)

    def bonus(self, candidate, task) -> float:
        """UCB-style uncertainty bonus, on best-effort traffic only.

        Bounded by kappa, and therefore unable on its own to beat an unbounded lie — see the
        module docstring. It earns its place ranking candidates that already cleared
        eligibility, not opening the door for unknown ones.
        """
        if task.criticality is not Criticality.BEST_EFFORT:
            return 0.0
        return self.cfg.probation_kappa * candidate.uncertainty

    # -- verification budget ---------------------------------------------------------------

    def spot_check_rate(self, uncertainty: Optional[float]) -> float:
        """Correctness evidence is the only kind that costs money, so it is biased toward the
        nodes with least of it."""
        cfg = self.cfg
        if uncertainty is None or self.is_probationary(uncertainty):
            return min(1.0, cfg.spot_check_rate * cfg.spot_check_probation_bias)
        return cfg.spot_check_rate
