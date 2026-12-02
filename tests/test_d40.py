"""D-40: the camouflaged liar and the urgent-only dispute detector. Kept simple."""

from dataclasses import replace

from verisched.attackers import make_profile
from verisched.config import AttackConfig, DisputeConfig, SimConfig
from verisched.disputes import DisputeRegistry
from verisched.records import CompletionClaim, Receipt, ResourceCommitment


def test_a_camouflaged_liar_reports_true_hardware_and_a_false_queue():
    honest = ResourceCommitment(node_id="n", committed_at=0.0, cpu_ghz=2.0, queue_delay_s=0.03,
                                link_latency_s=0.005, bandwidth_mbps=40.0, truthful=True)
    advert = make_profile(AttackConfig(camouflage=True), malicious=True).advertise(honest)
    assert advert.cpu_ghz == 2.0 and advert.bandwidth_mbps == 40.0     # looks honest
    assert advert.queue_delay_s == 0.0                                 # "I'm free"


def urgent_receipt(node, vehicle, disputed):
    return Receipt(
        task_id=f"{node}:{vehicle}", node_id=node, vehicle_id=vehicle, attestor_rsu_id="rsu-0",
        subject_operator="op01", attestor_operator="op00", assigned_at=0.0, deadline_at=0.04,
        vehicle_signed_at=None if disputed else 0.03, result_hash=None if disputed else "h",
        node_claim=CompletionClaim("t", node, 0.03, "h") if disputed else None,
        signers=frozenset({"rsu-0"}) if disputed else frozenset({vehicle, "rsu-0"}),
        urgent=True)


def test_the_urgent_detector_catches_a_careful_attacker_but_not_an_honest_node():
    registry = DisputeRegistry(DisputeConfig(urgent_detector=True))
    cars = [f"v{i}" for i in range(6)]
    for car in cars:
        registry.record(urgent_receipt("careful", car, disputed=True), 0.0)   # drops, then contests
        registry.record(urgent_receipt("honest", car, disputed=False), 0.0)
    registry.recompute(1.0)
    assert registry.node_flagged("careful")
    assert not registry.node_flagged("honest")


def test_new_defaults_and_the_switch_back():
    new, old = SimConfig(), SimConfig().pre_d40()
    assert new.ledger.block_interval_s == 0.5 and new.disputes.urgent_detector
    assert old.ledger.block_interval_s == 2.0 and not old.disputes.urgent_detector
    assert replace(new).disputes.verifiers == 2 and old.disputes.verifiers == 1
