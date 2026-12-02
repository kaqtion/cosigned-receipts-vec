"""Stream isolation (D-15).

The property under test is what makes every sweep in this project a paired comparison: a
parameter consumed by one subsystem must not perturb any other subsystem's sequence. Without
it, two runs differing only in `probation_budget` get different node arrivals and different
task streams, and a three-seed comparison can easily measure the reshuffle rather than the
parameter.
"""

from __future__ import annotations

from dataclasses import replace

from verisched.config import SimConfig
from verisched.env import Simulation
from verisched.streams import ALL_STREAMS, RngStreams


def _run(cfg: SimConfig) -> Simulation:
    sim = Simulation(cfg, policy_name="trust_threshold")
    sim.run()
    return sim


def _arrivals(sim: Simulation):
    """Every zone's arrival sequence, in zone order."""
    return [zone.pop.arrival_log for zone in sim.zones]


def _tasks(sim: Simulation):
    return [zone.gen.log for zone in sim.zones]


def test_streams_are_independent_and_seed_derived():
    a, b = RngStreams(7), RngStreams(7)
    assert [a.stream(n).random() for n in ALL_STREAMS] == [b.stream(n).random() for n in ALL_STREAMS]
    different = RngStreams(8)
    assert a.stream("churn").random() != different.stream("churn").random()


def test_stream_order_does_not_matter():
    """Streams are derived by name, not by draw order, so touching one late cannot shift it."""
    a, b = RngStreams(3), RngStreams(3)
    first = a.stream("churn").random()
    b.stream("tasks").random()
    b.stream("attacker").random()
    assert b.stream("churn").random() == first


def test_probation_budget_does_not_perturb_churn_or_arrivals():
    """The headline property. Sweeping the probation budget must leave the node population and
    the task stream byte-identical, or the sweep is not measuring the budget."""
    base = SimConfig(horizon_s=20.0, seed=5)
    low = _run(replace(base, probation_budget=0.0))
    high = _run(replace(base, probation_budget=0.4))

    assert _arrivals(low) == _arrivals(high), "churn sequence moved with probation budget"
    assert _tasks(low) == _tasks(high), "task arrival sequence moved with probation budget"


def test_attacker_fraction_does_not_perturb_the_task_stream():
    base = SimConfig(horizon_s=20.0, seed=5)
    a = _run(base.with_attacker_fraction(0.0))
    b = _run(base.with_attacker_fraction(0.4))
    assert _tasks(a) == _tasks(b), "task stream moved with attacker fraction"


def test_dishonesty_does_not_perturb_churn_or_arrivals():
    """The headline sweep's axis. Attacker advertising is consumed in the ATTACKER stream, so
    moving it must not reshuffle who arrives or what they ask for."""
    base = SimConfig(horizon_s=20.0, seed=5)
    honest = replace(base, attack=replace(base.attack, queue_lie_fraction=1.0,
                                          capability_lie_aggression=0.0))
    liar = replace(base, attack=replace(base.attack, queue_lie_fraction=0.0,
                                        capability_lie_aggression=0.9))
    a, b = _run(honest), _run(liar)
    assert _arrivals(a) == _arrivals(b)
    assert _tasks(a) == _tasks(b)


def test_selfish_fraction_does_not_perturb_churn_or_arrivals():
    base = SimConfig(horizon_s=20.0, seed=5)
    a = _run(replace(base, vehicles=replace(base.vehicles, selfish_fraction=0.0)))
    b = _run(replace(base, vehicles=replace(base.vehicles, selfish_fraction=0.5)))
    assert _arrivals(a) == _arrivals(b)
    assert _tasks(a) == _tasks(b)


def test_same_seed_still_reproduces_the_whole_run():
    base = SimConfig(horizon_s=15.0, seed=11)
    a, b = _run(base), _run(base)
    assert _arrivals(a) == _arrivals(b)
    assert _tasks(a) == _tasks(b)


def test_zone_hopping_does_not_perturb_churn_or_arrivals():
    """Adversarial relocation must not reshuffle the node population. An earlier version drew
    hop targets from the CHURN stream, and because a burned node re-hops until it finds a zone
    that will have it, the hop fraction silently changed who arrived and when."""
    base = SimConfig(horizon_s=40.0, seed=5)
    none = _run(replace(base, attack=replace(base.attack, zone_hopping_fraction=0.0)))
    all_hop = _run(replace(base, attack=replace(base.attack, zone_hopping_fraction=1.0)))
    assert _arrivals(none) == _arrivals(all_hop)
    assert _tasks(none) == _tasks(all_hop)


def test_move_probability_does_not_perturb_the_task_stream():
    """The multi-zone axis must be paired against itself: the router's draw count cannot
    depend on the parameter being swept."""
    base = SimConfig(horizon_s=40.0, seed=5)
    a = _run(base.with_zones(n_zones=3, move_probability=0.0))
    b = _run(base.with_zones(n_zones=3, move_probability=0.9))
    assert _tasks(a) == _tasks(b)
    assert _arrivals(a) == _arrivals(b)
