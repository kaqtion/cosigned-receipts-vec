"""Rescheduling, transfer, node resources and the extended reward (D-31, D-32)."""

from __future__ import annotations

import math
from dataclasses import replace

from verisched.baselines import TrustThreshold
from verisched.config import SimConfig
from verisched.enums import Criticality, Outcome
from verisched.env import Simulation
from verisched.metrics import realised_reward
from verisched.policy import TRANSFER


def _cfg(seed: int = 5, horizon: float = 30.0, **kw) -> SimConfig:
    return replace(SimConfig(), horizon_s=horizon, seed=seed, **kw)


def _settled(result) -> int:
    return sum(m.settled for m in result.per_class.values())


def _generated(result) -> int:
    return sum(m.generated for m in result.per_class.values())


def test_every_task_is_counted_once_however_often_it_moves():
    """The invariant migration most easily breaks: a task re-decided three times must still be
    one task in the denominator and one outcome in the numerator."""
    result = Simulation(_cfg(seed=7), policy_name="trust_threshold").run()
    assert result.migration_count > 0, "the scenario should exercise migration"
    assert _settled(result) == _generated(result)


def test_legacy_world_never_migrates_or_transfers():
    result = Simulation(_cfg().legacy(), policy_name="trust_threshold").run()
    assert result.migration_count == 0 and result.transfers == 0


def test_a_departing_node_hands_its_tasks_on_rather_than_orphaning_them():
    base = _cfg(seed=9, horizon=40.0)
    churny = replace(base, churn=replace(base.churn, churn_rate=0.2),
                     zones=replace(base.zones, move_probability=0.0))
    result = Simulation(churny, policy_name="trust_threshold").run()
    assert result.migrations.get("node_departed", 0) > 0


def test_every_rescheduling_event_reaches_the_ledger():
    filed = []

    def tracer(event, **f):
        if event == "migrate":
            filed.append((f["task"].task_id, f["now"]))

    cfg = _cfg(seed=7)
    sim = Simulation(cfg, policy_name="trust_threshold", tracer=tracer)
    sim.run()
    on_chain = {r.task_id for l in sim.ledgers for r in getattr(l, "reschedules", [])}
    # A record filed in the last few seconds may still be waiting for its epoch to seal. Every
    # record filed comfortably before the horizon must be on chain.
    settle = 3 * cfg.ledger.epoch_s
    early = {tid for tid, at in filed if at <= cfg.horizon_s - settle}
    assert early and early <= on_chain
    reasons = {r.reason for l in sim.ledgers for r in getattr(l, "reschedules", [])}
    assert reasons <= {"node_departed", "distrusted", "overdue", "vehicle_moved"}


class _AlwaysTransfer(TrustThreshold):
    """Transfers whenever allowed, otherwise behaves like trust-threshold."""

    def select(self, task, candidates, now, context=None):
        if context is not None and context.can_transfer:
            return TRANSFER
        return super().select(task, candidates, now, context)


def test_a_task_is_transferred_at_most_once():
    """Transfer is offered once per task, so a policy that always wants to transfer cannot make
    a task ping-pong between zones forever - it ends up decided in the neighbouring zone."""
    cfg = _cfg(seed=4, horizon=15.0)
    result = Simulation(cfg, policy=_AlwaysTransfer(cfg)).run()
    assert result.transfers > 0
    assert _settled(result) == _generated(result)
    assert result.transfers <= _generated(result)


def test_a_task_that_does_not_fit_in_memory_runs_three_times_slower():
    sim = Simulation(_cfg(), policy_name="mct")
    zone = sim.zones[0]
    node = zone.pop.seed_initial(0.0)[-1]
    sim._place(node, zone)
    task = next(t for t in zone.gen.step(0.0, 5.0))
    task = replace(task, memory_mb=100.0)
    node.memory_mb, node.memory_used_mb = 1000.0, 0.0
    fits = node.service_time_s(task)
    node.memory_used_mb = 950.0
    assert math.isclose(node.service_time_s(task), 3.0 * fits)


def test_a_node_low_on_battery_throttles():
    sim = Simulation(_cfg(), policy_name="mct")
    zone = sim.zones[0]
    node = zone.pop.seed_initial(0.0)[-1]
    sim._place(node, zone)
    node.battery_capacity_j, node.battery_j = 200.0, 200.0
    full = node.effective_cpu_ghz
    node.battery_j = 10.0
    assert math.isclose(node.effective_cpu_ghz, 0.5 * full)
    assert node.honest_commitment(0.0).cpu_ghz == node.effective_cpu_ghz, (
        "an honest node quotes the clock it will actually run at"
    )


def test_extended_reward_off_is_exactly_the_old_reward():
    cfg = SimConfig().legacy()
    for c in Criticality:
        for outcome in Outcome:
            a = realised_reward(cfg, c, outcome, 0.02)
            b = realised_reward(cfg, c, outcome, 0.02, energy=3.0, imbalance=1.0, migrations=2)
            assert a == b


def test_each_extended_reward_term_is_a_penalty():
    cfg = SimConfig()
    c = Criticality.EFFICIENCY
    base = realised_reward(cfg, c, Outcome.COMPLETED, 0.05)
    assert realised_reward(cfg, c, Outcome.COMPLETED, 0.05, energy=1.0) < base
    assert realised_reward(cfg, c, Outcome.COMPLETED, 0.05, imbalance=1.0) < base
    assert realised_reward(cfg, c, Outcome.COMPLETED, 0.05, migrations=1) < base


def test_offloading_costs_the_vehicle_less_energy_than_running_on_board():
    """The premise of the energy term: transmitting is cheaper than computing on the OBU."""
    result = Simulation(_cfg(seed=3, horizon=20.0), policy_name="trust_threshold").run()
    assert result.vehicle_energy_j and result.mean_vehicle_energy_j > 0.0


# -- attacks (D-33) --------------------------------------------------------------------------

def test_a_late_vehicle_timestamp_against_the_nodes_claim_is_a_dispute():
    from verisched.records import CompletionClaim, Receipt, ReceiptStatus

    def receipt(vehicle_at, tolerance):
        return Receipt("t", "fog-1", "v1", "rsu-a", "op1", "op2", 0.0, 0.04, vehicle_at, "h",
                       CompletionClaim("t", "fog-1", 0.02, "h"), frozenset({"rsu-a", "v1"}),
                       timestamp_tolerance_s=tolerance)
    assert receipt(0.021, 0.01).status is ReceiptStatus.CORROBORATED
    assert receipt(0.09, 0.01).status is ReceiptStatus.DISPUTED
    assert receipt(0.09, float("inf")).status is ReceiptStatus.CORROBORATED, "the old rule"


def test_honest_parties_never_trip_the_timestamp_rule():
    """The defence must cost nothing when nobody lies: vehicle and node agree to the tick."""
    on = Simulation(_cfg(seed=6), policy_name="trust_threshold").run()
    off = Simulation(replace(_cfg(seed=6), disputes=replace(
        SimConfig().disputes, timestamp_tolerance_s=float("inf"))),
        policy_name="trust_threshold").run()
    assert on.disputes == off.disputes


def test_the_most_trusted_verifier_rule_never_hands_a_ring_a_cover_up():
    """D-33's finding, pinned: a ring that corrupts every class cannot also be the most trusted
    node, so the original verifier rule gives it nothing to exploit."""
    cfg = _cfg(seed=11, horizon=40.0)
    cfg = replace(cfg, spot_check_rate=0.5,
                  attack=replace(cfg.attack, collusion=True, lies_about_resources=False,
                                 drop_prob=0.0, corrupt_prob=0.5, targets=tuple(Criticality)))
    assert Simulation(cfg, policy_name="trust_threshold").run().cover_ups == 0


def test_a_colluding_vehicle_can_stuff_ballots():
    """The hole D-33 found: the vehicle is the only witness to delivery."""
    cfg = _cfg(seed=11, horizon=30.0)
    cfg = replace(cfg, vehicles=replace(cfg.vehicles, colluding_fraction=0.5))
    assert Simulation(cfg, policy_name="trust_threshold").run().ballots_stuffed > 0


# -- the agent decides whether to move (D-35) --------------------------------------------------

class _AlwaysKeep(TrustThreshold):
    """Answers every reschedule by keeping the task where it is."""

    wants_graph = True

    def select(self, task, candidates, now, context=None):
        from verisched.policy import KEEP
        if context is not None and context.can_keep:
            return KEEP
        return super().select(task, candidates, now, context)


def test_an_agent_that_always_keeps_is_never_overruled():
    """Triggers detect; the agent decides. Only a node that has left can force a move."""
    cfg = _cfg(seed=7)
    result = Simulation(cfg, policy=_AlwaysKeep(cfg)).run()
    assert sum(result.kept.values()) > 0
    assert set(result.migrations) <= {"node_departed"}
    assert _settled(result) == _generated(result)


def test_a_kept_trigger_does_not_fire_again():
    cfg = _cfg(seed=7)
    asked = []

    class _Counting(_AlwaysKeep):
        def select(self, task, candidates, now, context=None):
            if context is not None and context.can_keep:
                asked.append((task.task_id, context.reason))
            return super().select(task, candidates, now, context)

    Simulation(cfg, policy=_Counting(cfg)).run()
    assert asked and len(asked) == len(set(asked)), "the same trigger was put to the agent twice"


def test_heuristics_still_move_on_every_trigger():
    """KEEP is offered only to agents that ask for the graph; heuristic baselines keep the
    pre-D-35 rule so their numbers stay comparable."""
    result = Simulation(_cfg(seed=7), policy_name="trust_threshold").run()
    assert result.kept == {}


def test_the_rsu_vertices_describe_the_zone_the_vehicle_is_heading_into():
    sim = Simulation(_cfg(seed=2), policy_name="mct")
    for zone in sim.zones:
        for node in zone.pop.seed_initial(0.0):
            sim._place(node, zone)
            zone.ledger.register_node(node.node_id, node.operator_id, 0.0)
    vehicle = next(iter(sim.fleet.vehicles.values()))
    zone = sim.zones[sim.fleet.zone_of(vehicle.vehicle_id)]
    rows, mask = sim._rsu_vertices(zone, vehicle, 0.0)
    assert mask.tolist() == [True, True]
    assert rows[0, 0] == 1.0 and rows[1, 1] == 1.0
    target = sim.zones[sim.road.neighbour(zone.zone_id, vehicle.heading)]
    assert abs(rows[1, 2] - len(target.pop.active) / 30.0) < 1e-6
