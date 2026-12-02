"""Trust update tests.

These pin the three asymmetries the defence actually rests on. If any of them regresses, the
mechanism becomes decorative and the evaluation would still look fine, so they are tested
directly rather than inferred from end-to-end runs.
"""

from __future__ import annotations

import math

from verisched.config import TrustConfig
from verisched.enums import TrustDim
from verisched.trust import TrustState

DIM = TrustDim.TIMELINESS


def _state(now: float = 0.0, cfg: TrustConfig | None = None) -> TrustState:
    return TrustState("n1", "op1", cfg or TrustConfig(), now)


def test_penalties_exceed_rewards_from_the_prior():
    """One failure must cost more than one success earns, or an attacker profits from volume.

    On the very first observation the history blend dominates (T_H jumps straight to the
    observed value from zero evidence mass), so the asymmetry is milder here than it is for an
    established node. Both cases are pinned, because the mild one is the floor.
    """
    good, bad = _state(), _state()
    good.observe(DIM, 1.0, 0.0)
    bad.observe(DIM, 0.0, 0.0)
    prior = TrustConfig().prior
    gain = good.values[DIM] - prior
    loss = prior - bad.values[DIM]
    assert loss > gain * 2, f"gain {gain:.3f} vs loss {loss:.3f}: penalty is not dominant"


def test_penalties_dominate_for_an_established_node():
    """The case that matters: a node with a long clean record defects once. Trust is slow to
    earn and fast to lose, so the single defection must cost far more than a single success
    could ever add back."""
    built = _state()
    for t in range(20):
        built.observe(DIM, 1.0, float(t))
    settled = built.values[DIM]

    good, bad = _state(), _state()
    for target in (good, bad):
        for t in range(20):
            target.observe(DIM, 1.0, float(t))
    good.observe(DIM, 1.0, 20.0)
    bad.observe(DIM, 0.0, 20.0)

    gain = good.values[DIM] - settled
    loss = settled - bad.values[DIM]
    assert loss > gain * 5, f"gain {gain:.4f} vs loss {loss:.4f}: one defection is too cheap"


def test_dead_band_leaves_trust_untouched_but_reduces_uncertainty():
    """A marginal outcome is not evidence of misbehaviour, and must not be scored as either."""
    cfg = TrustConfig()
    state = _state(cfg=cfg)
    before = state.values[DIM]
    ambiguous = (cfg.sigma_lo + cfg.sigma_hi) / 2
    state.observe(DIM, ambiguous, 0.0)
    after = state.read(0.0)
    # T is unmoved except for the history blend pulling toward the same neutral value.
    assert abs(after.values[DIM] - before) < 0.02
    assert after.uncertainty < 1.0, "an ambiguous outcome should still count as evidence"


def test_decay_runs_on_evidence_age_not_absolute_time():
    """The v1 bug: with e^{-alpha t} on absolute t, a penalty applied late in a run is
    negligible. Two identical observations at different wall-clock times must move trust by
    the same amount when the belief age is the same."""
    early, late = _state(now=0.0), _state(now=500.0)
    early.observe(DIM, 0.0, 0.0)
    late.observe(DIM, 0.0, 500.0)
    assert math.isclose(early.values[DIM], late.values[DIM], rel_tol=1e-9)


def test_bad_standing_decays_far_slower_than_good():
    """An on-off attacker must not be able to idle its way back to clean."""
    cfg = TrustConfig()
    idle = 300.0

    good = _state()
    for _ in range(20):
        good.observe(DIM, 1.0, 0.0)
    bad = _state()
    for _ in range(20):
        bad.observe(DIM, 0.0, 0.0)

    good_recovered = abs(good.read(idle).values[DIM] - cfg.prior)
    bad_recovered = abs(bad.read(idle).values[DIM] - cfg.prior)
    # Both drift toward the prior, but good standing evaporates while bad standing persists.
    assert bad_recovered > good_recovered * 2, (
        f"after {idle}s idle: good is {good_recovered:.3f} from prior, "
        f"bad is {bad_recovered:.3f} — waiting out a penalty is too cheap"
    )


def test_violations_never_decay():
    """Trust recovers; the record of having been caught does not."""
    state = _state()
    for t in range(40):
        state.observe(DIM, 0.0, float(t))
    assert state.violations, "sustained failure should record a violation"
    count = len(state.violations)
    for t in range(40):
        state.observe(DIM, 1.0, 1000.0 + t * 10)
    assert state.read(2000.0).values[DIM] > 0.3, "trust should be able to recover"
    assert len(state.violations) == count, "violation records must be permanent"


def test_reads_do_not_mutate():
    """Reading trust more often must not change it, or the metric would depend on how often
    the scheduler happened to look."""
    state = _state()
    state.observe(DIM, 1.0, 0.0)
    first = state.read(10.0).values[DIM]
    for _ in range(50):
        state.read(10.0)
    assert math.isclose(state.read(10.0).values[DIM], first, rel_tol=1e-12)


def test_uncertainty_falls_with_evidence_and_rises_when_stale():
    state = _state()
    assert state.read(0.0).uncertainty == 1.0
    for t in range(10):
        for dim in TrustDim:
            state.observe(dim, 1.0, float(t))
    observed = state.read(10.0).uncertainty
    assert observed < 0.15
    assert state.read(1000.0).uncertainty > observed * 2, (
        "a node not seen for a long time should become uncertain again, not stay confidently rated"
    )


def test_an_unchecked_dimension_keeps_a_node_uncertain():
    """Uncertainty is the mean evidence mass across all four dimensions, deliberately
    including correctness — which is only observed on spot-checked tasks. A node with a
    thousand punctual deliveries and no correctness check has not been established as
    trustworthy, it has been established as fast, and U reflects that."""
    partial, full = _state(), _state()
    for t in range(30):
        for dim in (TrustDim.TIMELINESS, TrustDim.AVAILABILITY, TrustDim.HONESTY):
            partial.observe(dim, 1.0, float(t))
            full.observe(dim, 1.0, float(t))
        full.observe(TrustDim.CORRECTNESS, 1.0, float(t))
    assert partial.read(30.0).uncertainty > full.read(30.0).uncertainty
