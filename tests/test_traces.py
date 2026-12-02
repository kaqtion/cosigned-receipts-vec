"""Replaying a SUMO trace (D-39): a few plain checks on a tiny hand-made trace."""

import gzip
import random
from dataclasses import replace

from verisched.config import SimConfig
from verisched.env import Simulation
from verisched.vehicles import Fleet, Road


def write_trace(path):
    # Car a drives east the whole time; car b drives west and leaves after 5 s; car c arrives at 3 s.
    lines = ["t,id,x,speed,heading"]
    for t in range(100, 160):
        lines.append(f"{t},a,{min(1199, 100 + 10 * (t - 100))},10,1")
        if t < 105:
            lines.append(f"{t},b,{1000 - 10 * (t - 100)},10,-1")
        if t >= 103:
            lines.append(f"{t},c,50,0,1")
    with gzip.open(path, "wt") as f:
        f.write("\n".join(lines) + "\n")
    return str(path)


def traced(tmp_path, horizon=10.0):
    cfg = SimConfig().with_trace(write_trace(tmp_path / "t.csv.gz"), (100.0, 100.0))
    return replace(cfg, horizon_s=horizon,
                   vehicles=replace(cfg.vehicles, trace_penetration=1.0))


def test_the_stretch_has_two_ends(tmp_path):
    road = Road(traced(tmp_path))
    assert road.offset(10.0, 1190.0) == 1180.0          # no short way round
    assert road.hops(0, 2) == 2
    assert not road.has_neighbour(2, +1)                # nothing past the east end
    assert road.has_neighbour(2, -1)
    assert Road(SimConfig()).has_neighbour(2, +1)       # the ring still wraps


def test_cars_come_and_go_as_recorded(tmp_path):
    fleet = Fleet(traced(tmp_path), random.Random(0))
    assert set(fleet.vehicles) == {"sa", "sb"}
    for _ in range(50):                                  # 5 s at 0.1 s steps
        fleet.step(0.1)
    assert set(fleet.vehicles) == {"sa", "sc"}          # b left, c arrived
    assert fleet.get("sb") is not None                  # still findable for late results
    assert abs(fleet.get("sa").x_m - 150.0) < 1.0


def test_a_run_on_a_trace_works(tmp_path):
    sim = Simulation(traced(tmp_path), policy_name="trust_threshold")
    result = sim.run()
    senders = {r.vehicle_id for ledger in sim.ledgers for r in ledger.receipts}
    assert result.per_class                              # tasks were generated and settled
    assert senders <= {"sa", "sb", "sc"}                 # only recorded cars ask for work
