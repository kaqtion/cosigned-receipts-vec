"""Dispute detector tests.

The interesting ones are the false-positive tests. A detector that catches every liar and also
convicts bystanders is not a defence, it is a different attack — and the first version of this
module did exactly that, flagging 8 of 12 honest vehicles when no vehicle was misbehaving at
all, because it keyed on dispute rate. These pin the discriminator that replaced it.
"""

from __future__ import annotations

from verisched.config import DisputeConfig
from verisched.disputes import DisputeRegistry
from verisched.records import CompletionClaim, Receipt


def _receipt(node_id: str, vehicle_id: str, disputed: bool) -> Receipt:
    return Receipt(
        task_id=f"{node_id}:{vehicle_id}",
        node_id=node_id,
        vehicle_id=vehicle_id,
        attestor_rsu_id="rsu-0",
        subject_operator="op01",
        attestor_operator="op00",
        assigned_at=0.0,
        deadline_at=0.04,
        vehicle_signed_at=None if disputed else 0.03,
        result_hash=None if disputed else "h",
        node_claim=CompletionClaim("t", node_id, 0.03, "h") if disputed else None,
        signers=frozenset({"rsu-0"}) if disputed else frozenset({vehicle_id, "rsu-0"}),
    )


def _registry(**overrides) -> DisputeRegistry:
    # The detector ships off (D-18); this module is what tests it, so it turns it on.
    overrides.setdefault("detector_enabled", True)
    return DisputeRegistry(DisputeConfig(**overrides))


def _feed(registry: DisputeRegistry, node: str, vehicles, disputed_with=(), rounds: int = 4):
    for _ in range(rounds):
        for vehicle in vehicles:
            registry.record(_receipt(node, vehicle, vehicle in disputed_with), 0.0)


def test_a_dropper_that_contests_everyone_is_flagged():
    registry = _registry()
    vehicles = [f"v{i}" for i in range(5)]
    _feed(registry, "fog-bad", vehicles, disputed_with=vehicles)
    registry.recompute(1.0)
    assert registry.node_flagged("fog-bad")


def test_an_honest_node_meeting_a_few_selfish_vehicles_is_not_flagged():
    """The bystander case. High dispute rate, low coverage: the disputes all come from the
    same small set of counterparties, which is a claim about them, not about this node."""
    registry = _registry()
    vehicles = [f"v{i}" for i in range(8)]
    selfish = vehicles[:2]
    _feed(registry, "fog-ok", vehicles, disputed_with=selfish, rounds=6)
    registry.recompute(1.0)
    assert not registry.node_flagged("fog-ok")


def test_an_honest_vehicle_served_by_many_attackers_is_not_flagged():
    """The regression this module was rewritten for. This vehicle's dispute rate is high and
    its disputing counterparties are many — rate and diversity both say 'guilty'. Coverage and
    peeling say otherwise, and they are right."""
    registry = _registry()
    attackers = [f"fog-bad{i}" for i in range(4)]
    honest_nodes = [f"fog-ok{i}" for i in range(4)]
    for node in attackers:
        # Each attacker contests with every vehicle it meets.
        _feed(registry, node, [f"v{i}" for i in range(6)], disputed_with=[f"v{i}" for i in range(6)])
    for node in honest_nodes:
        _feed(registry, node, [f"v{i}" for i in range(6)])
    registry.recompute(1.0)
    assert all(registry.node_flagged(n) for n in attackers)
    assert not any(registry.vehicle_flagged(f"v{i}") for i in range(6)), (
        "honest vehicles must not be convicted for being served by attackers"
    )


def test_a_withholding_vehicle_is_flagged():
    registry = _registry()
    nodes = [f"fog-{i}" for i in range(5)]
    for node in nodes:
        _feed(registry, node, ["v-selfish"], disputed_with=["v-selfish"])
        _feed(registry, node, [f"v{i}" for i in range(4)])
    registry.recompute(1.0)
    assert registry.vehicle_flagged("v-selfish")
    assert not any(registry.node_flagged(n) for n in nodes), (
        "the nodes this vehicle withheld from must not be convicted alongside it"
    )


def test_flagged_vehicle_resolves_disputes_in_the_nodes_favour():
    """Otherwise a flagged vehicle goes on neutralising the evidence stream of every node it
    touches: those nodes would never be scored, only endlessly disputed."""
    registry = _registry()
    nodes = [f"fog-{i}" for i in range(5)]
    for node in nodes:
        _feed(registry, node, ["v-selfish"], disputed_with=["v-selfish"])
        _feed(registry, node, [f"v{i}" for i in range(4)])
    registry.recompute(1.0)
    assert registry.resolves_in_favour_of_node(_receipt("fog-0", "v-selfish", disputed=True))


def test_two_flagged_parties_resolve_to_nothing():
    registry = _registry()
    vehicles = [f"v{i}" for i in range(5)]
    _feed(registry, "fog-bad", vehicles, disputed_with=vehicles)
    for node in [f"fog-{i}" for i in range(5)]:
        _feed(registry, node, ["v-selfish"], disputed_with=["v-selfish"])
        _feed(registry, node, vehicles)
    registry.recompute(1.0)
    assert registry.node_flagged("fog-bad")
    assert registry.vehicle_flagged("v-selfish")
    assert not registry.resolves_in_favour_of_node(_receipt("fog-bad", "v-selfish", disputed=True))


def test_nothing_is_flagged_below_the_minimum_sample():
    registry = _registry(min_interactions=20)
    vehicles = [f"v{i}" for i in range(5)]
    _feed(registry, "fog-bad", vehicles, disputed_with=vehicles, rounds=1)
    registry.recompute(1.0)
    assert not registry.node_flagged("fog-bad")


def test_disabled_registry_flags_nothing():
    registry = _registry(detector_enabled=False)
    vehicles = [f"v{i}" for i in range(5)]
    _feed(registry, "fog-bad", vehicles, disputed_with=vehicles)
    registry.recompute(1.0)
    assert not registry.node_flagged("fog-bad")


def test_dispute_evidence_decays(monkeypatch):
    """D-16. Cumulative counters would give the detector a longer memory than the trust update
    beside it, pinning an unlucky honest party near threshold forever."""
    registry = _registry(decay_half_life_s=10.0)
    vehicles = [f"v{i}" for i in range(5)]
    _feed(registry, "fog-bad", vehicles, disputed_with=vehicles)
    registry.recompute(0.0)
    assert registry.node_flagged("fog-bad")
    mass_before = registry.nodes["fog-bad"].interactions

    # No new evidence for a long time: the old evidence fades and the flag lapses.
    registry.recompute(120.0)
    assert registry.nodes["fog-bad"].interactions < mass_before / 10
    assert not registry.node_flagged("fog-bad"), (
        "a party with no recent evidence should fall below the minimum sample, not stay flagged"
    )


def test_recent_good_behaviour_dilutes_an_old_dispute_burst():
    """The honest-party recovery path decay exists to provide."""
    registry = _registry(decay_half_life_s=5.0)
    vehicles = [f"v{i}" for i in range(6)]
    _feed(registry, "fog-unlucky", vehicles, disputed_with=vehicles)
    registry.recompute(0.0)
    assert registry.node_flagged("fog-unlucky")

    for step in range(1, 9):
        _feed(registry, "fog-unlucky", vehicles, rounds=3)
        registry.recompute(float(step) * 5.0)
    assert not registry.node_flagged("fog-unlucky")


def test_decayed_counterparties_leave_the_coverage_denominator():
    registry = _registry(decay_half_life_s=1.0, mass_floor=0.01)
    _feed(registry, "fog-1", ["v0", "v1", "v2"], rounds=2)
    registry.recompute(0.0)
    assert len(registry.nodes["fog-1"].interactions_with) == 3
    registry.recompute(50.0)
    assert registry.nodes["fog-1"].interactions_with == {}, (
        "faded counterparties must be dropped, or coverage keeps shrinking against ghosts"
    )


def test_relay_check_turns_a_false_claim_into_a_failure_but_keeps_a_denied_delivery_disputed():
    """Relay check (7 Dec): the RSU relayed no result, so the helper's claim is false; a car that denies
    a result the RSU did relay is still only a dispute; off reproduces the old rule."""
    from dataclasses import replace
    from verisched.records import ReceiptStatus
    base = Receipt(task_id="t", node_id="fog-1", vehicle_id="car-1", attestor_rsu_id="rsu-1",
                   subject_operator="op1", attestor_operator="op2", assigned_at=0.0, deadline_at=0.04,
                   vehicle_signed_at=None, result_hash=None,
                   node_claim=CompletionClaim("t", "fog-1", 0.03, "h:t"), signers=frozenset({"rsu-1"}),
                   timestamp_tolerance_s=0.01, relay_check=True)
    assert base.status is ReceiptStatus.UNCONTESTED and not base.delivered
    assert replace(base, result_hash="h:t").status is ReceiptStatus.DISPUTED
    assert replace(base, relay_check=False).status is ReceiptStatus.DISPUTED
