"""D-42 whitewashing and deposits, D-43 real signatures and reward shaping. Kept simple."""

from dataclasses import replace

import pytest

from verisched.config import SimConfig
from verisched.env import Simulation
from verisched.ledger import make_ledger
from verisched.records import Receipt


def short(**changes):
    cfg = replace(SimConfig(), horizon_s=15.0, seed=3)
    return replace(cfg, **changes)


def test_attackers_whitewash_and_deposits_cut_off_their_operator():
    cfg = short()
    cfg = replace(cfg, attack=replace(cfg.attack, whitewash=True, attacker_operators=1),
                  operators=replace(cfg.operators, enabled=True, deposit=2.0))
    sim = Simulation(cfg, policy_name="trust_threshold")
    result = sim.run()
    assert result.whitewashes > 0                            # burned attackers came back
    assert sim.ledgers[0].operator_standing("op00") == 0.0   # the bad operator is spent
    assert sim.ledgers[0].operator_standing("op01") == 1.0   # the others are untouched


# -- real signatures --------------------------------------------------------------------------

pytest.importorskip("cryptography")
from verisched import crypto  # noqa: E402


def a_receipt(**changes):
    r = Receipt(task_id="t1", node_id="fog-1", vehicle_id="v1", attestor_rsu_id="rsu-0",
                subject_operator="op01", attestor_operator="op02", assigned_at=0.0,
                deadline_at=0.04, vehicle_signed_at=0.03, result_hash="h", node_claim=None,
                signers=frozenset({"v1", "rsu-0"}))
    return replace(r, **changes)


def test_a_signed_receipt_verifies_and_a_tampered_one_does_not():
    signed = crypto.sign(a_receipt())
    assert crypto.verify(signed)
    assert not crypto.verify(replace(signed, vehicle_signed_at=0.09))   # changed after signing


def test_the_ledger_rejects_a_receipt_listing_a_vehicle_that_never_signed():
    cfg = SimConfig()
    cfg = replace(cfg, ledger=replace(cfg.ledger, real_signatures=True))
    ledger = make_ledger(cfg)
    forged = replace(crypto.sign(a_receipt(signers=frozenset({"rsu-0"}), vehicle_signed_at=None)),
                     signers=frozenset({"v1", "rsu-0"}), vehicle_signed_at=0.03)
    with pytest.raises(ValueError):
        ledger.submit_receipt(forged, 0.0)


def test_signatures_change_no_outcome():
    off = Simulation(short(), policy_name="trust_threshold").run()
    cfg = short()
    on = Simulation(replace(cfg, ledger=replace(cfg.ledger, real_signatures=True)),
                    policy_name="trust_threshold").run()
    assert on.safety_critical_exposure == off.safety_critical_exposure
    assert on.receipts == off.receipts


# -- potential-based shaping ------------------------------------------------------------------

def test_shaping_adds_minus_the_mean_candidate_trust_only_when_switched_on():
    pytest.importorskip("torch")
    from verisched.learning.policy import LearnedPolicy
    shaped = []
    for mode in ("none", "potential"):
        cfg = replace(short(horizon_s=3.0), reward_shaping=mode)
        policy = LearnedPolicy(cfg, train=True)
        Simulation(cfg, policy=policy).run()
        shaped.append([t.shaping for t in policy.finished])
    assert all(v == 0.0 for v in shaped[0])
    assert shaped[1] and all(-1.0 <= v < 0.0 for v in shaped[1])   # -Phi(s), trust in [0, 1]
