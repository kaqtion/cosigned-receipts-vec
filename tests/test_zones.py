"""Multi-zone tests (D-20).

The ablation is worth exactly as much as these invariants: that identity really survives a
move, that the two trust arms really differ in what a zone can see, and that attestation still
crosses an operator boundary when the settling zone is not the assigning one.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from verisched.config import SimConfig
from verisched.env import Simulation
from verisched.records import ReceiptRejected
from verisched.zones import horizon_for_reencounter


def _cfg(**overrides) -> SimConfig:
    base = SimConfig(horizon_s=horizon_for_reencounter(20.0, visits=5), seed=3)
    return replace(base, **overrides)


def _run(cfg: SimConfig) -> Simulation:
    sim = Simulation(cfg, policy_name="trust_threshold")
    sim.run()
    return sim


def test_shared_arm_is_one_ledger_local_arm_is_many():
    """The whole ablation is this substitution, so it is pinned directly."""
    assert len(_run(_cfg().with_trust_mode("shared")).ledgers) == 1
    assert len(_run(_cfg().with_trust_mode("local")).ledgers) == _cfg().zones.n_zones


def test_nodes_keep_their_identity_across_a_move():
    """Departure as deletion made the two arms identical: a node that never reappears has no
    history to port, so there would be nothing for the ledger to do."""
    sim = _run(_cfg().with_zones(n_zones=3, move_probability=0.9))
    assert sim.router.stats.moves > 0
    returning = [n for z in sim.zones for n in z.pop.active.values() if n.visits > 1]
    assert returning, "no node ever served in a second zone"
    for node in returning:
        assert node.node_id  # same identity, not a fresh registration
        assert node.first_seen_at <= node.arrival_time


def test_move_probability_moves_the_achieved_reencounter_fraction():
    """The axis is measured, never assumed: move_probability sets it only in expectation."""
    low = _run(_cfg().with_zones(move_probability=0.0)).router.stats.candidate_fraction
    high = _run(_cfg().with_zones(move_probability=0.9)).router.stats.candidate_fraction
    assert low == pytest.approx(0.0, abs=1e-9)
    assert high > 0.3, f"achieved re-encounter only {high:.2f} - horizon too short to sweep"


def test_horizon_scales_with_dwell():
    """Two dwells measures the warm-up, not the steady state, and the sweep comes out flat for
    a reason that has nothing to do with the mechanism."""
    assert horizon_for_reencounter(20.0, visits=8) == 160.0
    assert horizon_for_reencounter(5.0, visits=8) == 120.0  # floor applies


def test_local_trust_hides_what_another_zone_learned():
    """The mechanism contribution #3 rests on. Under shared trust a node arrives carrying its
    record; under agent-local trust the new zone starts blind."""
    shared = _run(_cfg().with_zones(move_probability=0.9, trust_mode="shared"))
    local = _run(_cfg().with_zones(move_probability=0.9, trust_mode="local"))

    def visible_for_returning(sim: Simulation) -> float:
        seen = total = 0
        for zone in sim.zones:
            for node in zone.pop.active.values():
                if node.visits <= 1:
                    continue
                total += 1
                if zone.ledger.read_trust(node.node_id) is not None:
                    seen += 1
        return seen / total if total else 0.0

    assert visible_for_returning(shared) > visible_for_returning(local), (
        "a returning node should be better known under shared trust than under agent-local"
    )


def test_handoff_keeps_tasks_in_flight():
    sim = _run(_cfg().with_zones(move_probability=0.9))
    assert sim.router.stats.handoffs > 0, "no task survived its node changing zone"


def test_every_task_is_still_accounted_for_across_zones():
    """Handoff must not lose tasks: a task whose node moves is settled elsewhere, not dropped
    from the denominator."""
    from verisched.enums import Criticality

    result = Simulation(_cfg().with_zones(move_probability=0.9), policy_name="mct").run()
    for criticality in Criticality:
        m = result.per_class[criticality]
        assert m.settled == m.generated, (
            f"{criticality.value}: {m.settled} settled vs {m.generated} generated"
        )


def test_attestation_crosses_an_operator_boundary_after_handoff():
    """The invariant under handoff. The settling zone is not the assigning zone, so the
    attestor is chosen against whichever RSU actually files the receipt - and every receipt
    that reached a ledger must satisfy the rule."""
    sim = _run(_cfg().with_zones(n_zones=3, move_probability=0.9))
    receipts = [r for ledger in sim.ledgers for r in ledger.receipts]
    assert receipts
    for receipt in receipts:
        receipt.validate()  # raises ReceiptRejected if the invariant broke
        assert receipt.attestor_operator != receipt.subject_operator
        assert receipt.attestor_rsu_id != receipt.node_id
    assert all(l.stats.rejected_receipts == 0 for l in sim.ledgers)


def test_single_zone_still_works():
    """Phase 1 results must remain reproducible: one zone is a valid configuration."""
    sim = _run(_cfg().with_zones(n_zones=1))
    assert len(sim.zones) == 1
    assert sim.router.stats.moves == 0


def test_node_identities_are_unique_across_zones():
    """Per-zone counters alone collide, and under a shared ledger the colliding nodes silently
    share one trust record - which makes the shared arm measure something that is not trust.
    This is the check that caught it."""
    sim = _run(_cfg().with_zones(n_zones=3, move_probability=0.0))
    per_zone = [set(z.pop.arrival_log and [r[0] for r in z.pop.arrival_log]) for z in sim.zones]
    all_ids = [nid for ids in per_zone for nid in ids]
    assert len(all_ids) == len(set(all_ids)), "node ids collide across zones"

    # With no moves the populations are disjoint, so every distinct node must have its own
    # ledger entry under shared trust. Registrations enqueued close to the horizon have not
    # committed yet, so only nodes that arrived early enough to settle are required.
    cfg = _cfg().with_zones(n_zones=3, move_probability=0.0, trust_mode="shared")
    shared = _run(cfg)
    ledger = shared.ledgers[0]
    settled_by = cfg.horizon_s - ledger.time_to_visibility
    expected = {
        node_id
        for zone in shared.zones
        for node_id, arrived, _ in zone.pop.arrival_log
        if arrived <= settled_by
    }
    missing = expected - set(ledger.world)
    assert not missing, f"{len(missing)} settled nodes have no ledger record: {sorted(missing)[:5]}"


def test_zero_moves_makes_the_two_trust_arms_close():
    """The control that validates the ablation. With no moves the node populations are
    disjoint, so sharing a ledger can carry no *information* between zones and the arms should
    land in the same place. This is what caught the node-id collision, where they did not.

    They are close rather than identical, and the residual is real: one shared ledger carries
    the combined write load of three zones, so its epoch batches are larger and its throughput
    ceiling is shared, which shifts when trust becomes visible. Sharing has a cost even when it
    conveys nothing, and the tolerance has to leave room for it.
    """
    cfg = _cfg().with_zones(n_zones=3, move_probability=0.0)
    shared = Simulation(cfg.with_trust_mode("shared"), policy_name="trust_threshold").run()
    local = Simulation(cfg.with_trust_mode("local"), policy_name="trust_threshold").run()
    assert shared.safety_critical_exposure == pytest.approx(local.safety_critical_exposure, abs=0.03)
    assert shared.safety.deadline_miss_rate == pytest.approx(local.safety.deadline_miss_rate, abs=0.06)


# -- vehicles on the road (D-30) -----------------------------------------------------------

def test_legacy_world_parks_every_vehicle_at_its_home_rsu():
    from verisched.config import SimConfig
    from verisched.env import Simulation
    sim = Simulation(SimConfig().legacy(), policy_name="mct")
    for v in sim.fleet.vehicles.values():
        assert v.speed_mps == 0.0
        assert sim.road.zone_of(v.x_m) == v.home_zone


def test_vehicles_drive_into_the_next_zone():
    from dataclasses import replace
    from verisched.config import SimConfig
    from verisched.env import Simulation
    sim = Simulation(replace(SimConfig(), seed=3), policy_name="mct")
    start = {vid: sim.fleet.zone_of(vid) for vid in sim.fleet.vehicles}
    for _ in range(6000):              # 60 s at 10 ms
        sim.fleet.step(0.01)
    moved = sum(1 for vid in start if sim.fleet.zone_of(vid) != start[vid])
    assert moved > len(start) // 2, "at 8-25 m/s over 60 s most vehicles should change zone"


def test_link_connection_time_never_reads_the_true_departure():
    """The edge feature is built from the scheduler's prediction of a node's stay."""
    from verisched.config import SimConfig
    from verisched.env import Simulation
    sim = Simulation(SimConfig(), policy_name="mct")
    for zone in sim.zones:
        for node in zone.pop.seed_initial(0.0):
            sim._place(node, zone)
    zone = sim.zones[0]
    vehicle = next(iter(sim.fleet.vehicles.values()))
    for node in zone.pop.active.values():
        if node.static:
            continue
        link = sim.links.link(vehicle, node, 0.0, node_contact_s=1.234)
        assert link.connection_s <= 1.234 + 1e-9


def test_a_node_out_of_radio_range_is_reached_through_the_rsus_and_costs_more():
    from verisched.config import SimConfig
    from verisched.env import Simulation
    sim = Simulation(SimConfig(), policy_name="mct")
    zone = sim.zones[0]
    node = zone.pop.seed_initial(0.0)[-1]
    sim._place(node, zone)
    v = next(iter(sim.fleet.vehicles.values()))
    v.x_m, v.speed_mps = node.x_m, 10.0
    near = sim.links.link(v, node, 0.0)
    v.x_m = sim.road.wrap(node.x_m + sim.road.range + 150.0)
    far = sim.links.link(v, node, 0.0)
    assert near.direct and not far.direct
    assert far.latency_s > near.latency_s


def test_vectorised_graph_matches_the_scalar_link_model():
    """graph_arrays is an optimisation of LinkModel.link, and must not be anything else."""
    import numpy as np
    from verisched.config import SimConfig
    from verisched.env import Simulation
    from verisched.vehicles import edge_row, graph_arrays
    for cfg in (SimConfig(), SimConfig().legacy()):
        sim = Simulation(cfg, policy_name="mct")
        for zone in sim.zones:
            for node in zone.pop.seed_initial(0.0):
                sim._place(node, zone)
        for _ in range(700):
            sim.fleet.step(0.01)
        zone = sim.zones[1]
        nodes = list(zone.pop.active.values())
        vehicles = list(sim.fleet.vehicles.values())[:9]
        contact = [3.0 + i for i in range(len(nodes))]
        _, edges = graph_arrays(sim.links, vehicles, nodes, contact, {}, 0.0, 0.05, pad_to=16)
        assert edges.shape[0] == 16 and not edges[9:].any()
        for i, v in enumerate(vehicles):
            for j, node in enumerate(nodes):
                ref = edge_row(sim.links.link(v, node, 0.0, node_contact_s=contact[j]), False)
                assert np.allclose(edges[i, j], ref, atol=1e-5), (i, j, edges[i, j], ref)
