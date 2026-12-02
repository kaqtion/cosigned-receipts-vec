"""End-to-end environment tests: conservation, determinism, and the headline effect."""

from __future__ import annotations

import statistics
from dataclasses import replace

from verisched.config import SimConfig
from verisched.enums import Criticality
from verisched.env import Simulation


def _run(cfg: SimConfig, policy: str):
    return Simulation(cfg, policy_name=policy).run()


def test_every_generated_task_is_accounted_for():
    """No task may vanish. A silently dropped denominator would flatter every rate we report."""
    result = _run(SimConfig(horizon_s=20.0, seed=3), "mct")
    for criticality in Criticality:
        m = result.per_class[criticality]
        assert m.settled == m.generated, (
            f"{criticality.value}: {m.settled} settled vs {m.generated} generated"
        )


def test_runs_are_deterministic_given_a_seed():
    a = _run(SimConfig(horizon_s=15.0, seed=7), "trust_threshold").summary()
    b = _run(SimConfig(horizon_s=15.0, seed=7), "trust_threshold").summary()
    assert a.keys() == b.keys()
    for key in a:
        # NaN is a legitimate value here (nothing isolated), and NaN != NaN.
        assert a[key] == b[key] or (a[key] != a[key] and b[key] != b[key]), key


def test_different_seeds_give_different_runs():
    a = _run(SimConfig(horizon_s=15.0, seed=1), "mct").summary()
    b = _run(SimConfig(horizon_s=15.0, seed=2), "mct").summary()
    assert a != b


def test_mct_concentrates_safety_critical_work_on_liars():
    """Phase 1b's result: a latency-optimising scheduler does not merely fail to avoid
    malicious nodes, it selects for them — well above their share of the population."""
    cfg = SimConfig(horizon_s=30.0, seed=1).no_trust()
    mct = _run(cfg, "mct")
    rr = _run(cfg, "round_robin")
    assert mct.safety_critical_exposure > rr.safety_critical_exposure + 0.3
    assert mct.safety_critical_exposure > 0.8


def test_trust_threshold_reduces_exposure_without_starving_throughput():
    """Exposure alone is not a result: refusing to offload anything also scores zero. The
    trust baseline has to beat MCT on exposure *and* not blow up the deadline miss rate."""
    base = SimConfig(horizon_s=30.0, seed=1)
    mct = _run(base.no_trust(), "mct")
    trust = _run(base, "trust_threshold")
    assert trust.safety_critical_exposure < mct.safety_critical_exposure - 0.5
    assert trust.safety.deadline_miss_rate < mct.safety.deadline_miss_rate
    assert trust.local_fallback_rate < 0.25, "the floor should not push most work on-board"


def test_honest_population_produces_no_exposure():
    cfg = replace(SimConfig(horizon_s=20.0, seed=1),
                  churn=replace(SimConfig().churn, attacker_fraction=0.0))
    assert _run(cfg, "mct").safety_critical_exposure == 0.0


def test_honesty_dimension_separates_liars_from_honest_nodes():
    """Evidence bought on cheap traffic is what protects the expensive traffic. If honesty
    did not separate the two populations, the floor would be excluding nodes at random."""
    from verisched.enums import TrustDim

    cfg = SimConfig(horizon_s=40.0, seed=1)
    sim = Simulation(cfg, policy_name="trust_threshold")
    sim.run()

    # Every node ever registered, not just the survivors: a departed node's record is still on
    # the ledger and still counts, and keying off the live population makes the test depend on
    # which nodes a particular seed happens to leave standing.
    honesty = {True: [], False: []}
    world = {}
    for ledger in sim.ledgers:
        world.update(ledger.world)
    for node_id, state in world.items():
        if state.evidence_count < 5:
            continue
        malicious = sim._was_malicious.get(node_id, False)
        honesty[malicious].append(state.read(cfg.horizon_s).values[TrustDim.HONESTY])

    assert honesty[True] and honesty[False], "need both populations observed to compare"
    # Compare distributions, not extremes. "Below the worst honest node" is a min over the
    # whole honest population, so it gets harder purely by adding zones - and an honest node
    # that happened to be saturated genuinely does score near zero on honesty. The claim worth
    # testing is that the populations separate, not that they are disjoint.
    median_honest = statistics.median(honesty[False])
    median_malicious = statistics.median(honesty[True])
    assert median_malicious < median_honest / 2, (
        f"malicious honesty median {median_malicious:.2f} should sit well below the honest "
        f"median {median_honest:.2f}"
    )


def test_no_trust_control_really_has_no_ledger():
    result = _run(SimConfig(horizon_s=10.0, seed=1).no_trust(), "mct")
    assert result.ledger.writes_submitted == 0
    assert result.ledger.reads == 0
