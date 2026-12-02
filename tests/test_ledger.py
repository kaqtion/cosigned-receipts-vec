"""Ledger tests: the co-signing rule and the read/write asymmetry.

The co-signing tests are the ones that matter most. The project's central claim is a split
between falsifiable self-reports and attested history, and that split is worth exactly as much
as the guarantee that a node cannot author its own attestation.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from verisched.batching import merkle_root
from verisched.config import SimConfig
from verisched.enums import TrustDim
from verisched.ledger import SimLedger
from verisched.records import CompletionClaim, Receipt, ReceiptRejected, ReceiptStatus


def _receipt(**overrides) -> Receipt:
    base = dict(
        task_id="t1",
        node_id="fog-1",
        vehicle_id="v1",
        attestor_rsu_id="rsu-0",
        subject_operator="op01",
        attestor_operator="op00",
        assigned_at=0.0,
        deadline_at=0.04,
        vehicle_signed_at=0.03,
        result_hash="h:t1",
        node_claim=None,
        signers=frozenset({"v1", "rsu-0"}),
    )
    base.update(overrides)
    return Receipt(**base)  # type: ignore[arg-type]


def _claim(at: float = 0.03) -> CompletionClaim:
    return CompletionClaim("t1", "fog-1", at, "h:t1")


def test_valid_receipt_is_accepted():
    receipt = _receipt()
    receipt.validate()
    assert receipt.status is ReceiptStatus.CORROBORATED
    assert receipt.delivered


def test_node_may_not_sign_its_own_receipt():
    """The whole point of D-01. A node that could sign its own delivery record could simply
    declare every dropped task delivered."""
    with pytest.raises(ReceiptRejected, match="own delivery"):
        _receipt(signers=frozenset({"v1", "rsu-0", "fog-1"})).validate()


def test_recorded_vehicle_signature_must_actually_be_present():
    with pytest.raises(ReceiptRejected, match="no signature from"):
        _receipt(signers=frozenset({"rsu-0"})).validate()


def test_attestor_may_not_be_the_serving_node():
    """The RSU-as-server case. An RSU-attached server attested by its own zone's RSU would
    simply never file a non-delivery against itself."""
    with pytest.raises(ReceiptRejected, match="attesting RSU is the serving node"):
        _receipt(node_id="rsu-0", subject_operator="op01",
                 signers=frozenset({"v1", "rsu-0"})).validate()


def test_attestation_must_cross_an_operator_boundary():
    """One step removed from the same problem: an operator could enrol a node and then attest
    for it."""
    with pytest.raises(ReceiptRejected, match="share operator"):
        _receipt(subject_operator="op00", attestor_operator="op00").validate()


def test_unsigned_and_uncontested_is_a_non_delivery():
    """The missing vehicle signature is what is being recorded, so a non-delivery carries the
    attestor's signature alone and stands when nothing contests it."""
    receipt = _receipt(vehicle_signed_at=None, result_hash=None, signers=frozenset({"rsu-0"}))
    receipt.validate()
    assert receipt.status is ReceiptStatus.UNCONTESTED
    assert not receipt.delivered
    assert receipt.scores_trust, "an uncontested non-delivery must still be scored"


def test_contested_non_delivery_scores_nobody():
    """D-12. The node says it delivered, the vehicle did not counter-sign, and the ledger
    cannot tell which one is lying from a single interaction."""
    receipt = _receipt(vehicle_signed_at=None, result_hash=None,
                       node_claim=_claim(), signers=frozenset({"rsu-0"}))
    receipt.validate()
    assert receipt.status is ReceiptStatus.DISPUTED
    assert not receipt.scores_trust


def test_vehicle_signature_settles_it_even_if_the_node_also_claimed():
    receipt = _receipt(node_claim=_claim())
    assert receipt.status is ReceiptStatus.CORROBORATED


def test_non_gps_clock_is_rejected():
    with pytest.raises(ReceiptRejected, match="GPS"):
        _receipt(clock_source="local").validate()


def test_ledger_rejects_and_counts_bad_receipts():
    ledger = SimLedger(SimConfig())
    with pytest.raises(ReceiptRejected):
        ledger.submit_receipt(_receipt(signers=frozenset({"fog-1", "v1", "rsu-0"})), 0.0)
    assert ledger.stats.rejected_receipts == 1
    assert ledger.stats.writes_submitted == 0, "a rejected receipt must not reach the ledger"


def test_writes_are_invisible_until_they_commit():
    """Trust reflects behaviour up to a few seconds ago. That lag is the design, and it is
    also the window an attacker operates in."""
    cfg = SimConfig()
    ledger = SimLedger(cfg)
    ledger.register_node("fog-1", "op1", 0.0)
    ledger.bootstrap(0.0)
    assert ledger.read_trust("fog-1") is not None

    before = ledger.read_trust("fog-1").values[TrustDim.AVAILABILITY]
    ledger.update_trust("fog-1", {TrustDim.AVAILABILITY: 0.0}, observed_at=1.0, now=1.0)
    ledger.tick(1.0)
    assert ledger.read_trust("fog-1").values[TrustDim.AVAILABILITY] == before, (
        "a write must not be visible in the same instant it is submitted"
    )

    # Drive the ledger the way the environment does, one step at a time: under epoch
    # aggregation the root is not sealed until a tick finds the epoch due, so a single jump
    # to the deadline would seal and settle nothing.
    deadline = 1.0 + ledger.time_to_visibility + cfg.step_dt
    now = 1.0
    while now <= deadline:
        ledger.tick(now)
        now += cfg.step_dt
    after = ledger.read_trust("fog-1").values[TrustDim.AVAILABILITY]
    assert after < before, "the write should be visible once it has settled and the mirror refreshed"


def test_unregistered_node_reads_as_unknown_not_as_trusted():
    """The Fog-B case. An absent record must not read as a neutral or good one."""
    ledger = SimLedger(SimConfig())
    assert ledger.read_trust("never-seen") is None


def test_epoch_aggregation_writes_one_root_for_many_records():
    """D-13. On-chain volume becomes a function of time rather than of task rate."""
    cfg = replace(SimConfig(), ledger=replace(SimConfig().ledger, write_mode="epoch_root"))
    ledger = SimLedger(cfg)
    ledger.register_node("fog-1", "op01", 0.0)
    ledger.bootstrap(0.0)

    for i in range(200):
        ledger.update_trust("fog-1", {TrustDim.TIMELINESS: 1.0}, observed_at=1.0, now=1.0)
    before = ledger.stats.writes_submitted
    now = 1.0
    while now <= 1.0 + cfg.ledger.epoch_s + cfg.step_dt:
        ledger.tick(now)
        now += cfg.step_dt
    assert ledger.stats.writes_submitted == before + 1, "200 records must cost one root write"
    assert ledger.stats.records_aggregated >= 200


def test_merkle_root_is_order_independent_but_content_sensitive():
    """Leaves are sorted, so two RSUs that saw the same records agree on the root — and an
    omitted record changes it, which is what makes non-inclusion provable."""
    a = merkle_root([("t2", "receipt"), ("t1", "receipt"), ("t3", "receipt")])
    b = merkle_root([("t1", "receipt"), ("t3", "receipt"), ("t2", "receipt")])
    assert a == b
    assert merkle_root([("t1", "receipt"), ("t2", "receipt")]) != a


def test_evidence_age_uses_observation_time_not_commit_time():
    """A write that queues for two seconds must still be scored as evidence from when it
    happened, or a congested ledger would silently rewrite history."""
    cfg = SimConfig()
    a, b = SimLedger(cfg), SimLedger(cfg)
    for ledger in (a, b):
        ledger.register_node("fog-1", "op1", 0.0)
        ledger.bootstrap(0.0)
    a.update_trust("fog-1", {TrustDim.TIMELINESS: 0.0}, observed_at=1.0, now=1.0)
    b.update_trust("fog-1", {TrustDim.TIMELINESS: 0.0}, observed_at=1.0, now=1.0)
    a.tick(10.0)
    b.tick(60.0)
    # Same evidence, same observation time, different commit times -> same trust.
    assert a.world["fog-1"].values[TrustDim.TIMELINESS] == b.world["fog-1"].values[TrustDim.TIMELINESS]
