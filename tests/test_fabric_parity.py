"""D-47: the chaincode's ledger logic is the simulator's ledger logic.

Random sequences of registrations, receipts and trust evidence run through the Python simulator's
classes and through fabric/chaincode/lib/core.js; trust views and dispute flags must agree. Needs
Node.js; skipped without it.
"""

import json
import random
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from verisched.batching import merkle_root
from verisched.config import SimConfig
from verisched.disputes import DisputeRegistry
from verisched.enums import Criticality, TrustDim
from verisched.fabric_ledger import chain_config, receipt_record
from verisched.records import CompletionClaim, Receipt
from verisched.trust import TrustState

NODE = shutil.which("node")
HARNESS = Path(__file__).resolve().parent.parent / "fabric" / "chaincode" / "test" / "parity.js"
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js not installed")


def random_run(seed: int, relay_check: bool = False):
    rng = random.Random(seed)
    cfg = SimConfig()
    cfg = replace(cfg, disputes=replace(cfg.disputes, urgent_detector=True, relay_check=relay_check))
    nodes = [f"fog-{i}" for i in range(6)]
    cars = [f"car-{i}" for i in range(12)]
    epochs, now = [], 0.0
    for e in range(12):
        now += rng.uniform(0.3, 2.0)
        records = []
        if e == 0:
            records += [{"type": "register", "node_id": n, "operator_id": f"op{i % 3}", "at": now} for i, n in enumerate(nodes)]
        for _ in range(rng.randint(5, 25)):
            node, car = rng.choice(nodes), rng.choice(cars)
            kind = rng.random()
            t = now - rng.uniform(0, 0.3)
            if kind < 0.5:
                disputed = rng.random() < 0.4
                # With the relay check on, a claim on a receipt the RSU relayed no result for is false;
                # half of the contested receipts carry a relayed result, so both branches are exercised.
                relayed = disputed and rng.random() < 0.5
                receipt = Receipt(
                    task_id=f"t{e}-{len(records)}", node_id=node, vehicle_id=car, attestor_rsu_id="rsu-1",
                    subject_operator="op1", attestor_operator="op2", assigned_at=t - 0.03,
                    deadline_at=t + 0.01, vehicle_signed_at=None if disputed else t,
                    result_hash="h" if (relayed or not disputed) else None,
                    node_claim=CompletionClaim("x", node, t, "h") if disputed else None,
                    signers=frozenset({"rsu-1"} if disputed else {"rsu-1", car}),
                    urgent=rng.random() < 0.6, timestamp_tolerance_s=0.01, relay_check=relay_check)
                records.append(("receipt", receipt))
            else:
                evidence = {d: round(rng.random(), 3) for d in rng.sample(list(TrustDim), rng.randint(1, 4))}
                crit = rng.choice(list(Criticality))
                records.append(("trust", (node, evidence, t, crit)))
        epochs.append((now, records))
    return cfg, nodes, epochs, now + 3.0


def python_side(cfg, epochs, query_now, ids):
    states, registry = {}, DisputeRegistry(cfg.disputes)
    for now, records in epochs:
        for rec in records:
            if isinstance(rec, dict):
                states.setdefault(rec["node_id"], TrustState(rec["node_id"], rec["operator_id"], cfg.trust, rec["at"]))
            elif rec[0] == "receipt":
                registry.record(rec[1], now)
            else:
                node, evidence, t, crit = rec[1]
                for dim, r in evidence.items():
                    states[node].observe(dim, r, t, criticality=crit)
        registry.recompute(now)
    views = {n: states[n].read(query_now) for n in ids}
    flags = {n for n in ids if registry.node_flagged(n)}
    return views, flags


def js_side(cfg, epochs, query_now, ids):
    payload = {"cfg": chain_config(cfg), "query": {"now": query_now, "ids": ids}, "epochs": []}
    for now, records in epochs:
        out = []
        for rec in records:
            if isinstance(rec, dict):
                out.append(rec)
            elif rec[0] == "receipt":
                out.append(receipt_record(rec[1]))
            else:
                node, evidence, t, crit = rec[1]
                out.append({"type": "trust", "node_id": node, "observed_at": t, "criticality": crit.value,
                            "evidence": {d.value: r for d, r in evidence.items()}})
        payload["epochs"].append({"now": now, "records": out})
    result = subprocess.run([NODE, str(HARNESS)], input=json.dumps(payload), capture_output=True,
                            text=True, check=True)
    return json.loads(result.stdout)


@pytest.mark.parametrize("relay_check", [False, True])
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_chaincode_trust_and_flags_match_the_simulator(seed, relay_check):
    cfg, nodes, epochs, query_now = random_run(seed, relay_check)
    expected_views, expected_flags = python_side(cfg, epochs, query_now, nodes)
    got = js_side(cfg, epochs, query_now, nodes)
    assert set(got["flags"]) == expected_flags
    for n in nodes:
        want, have = expected_views[n], got["views"][n]
        for dim in TrustDim:
            assert have["values"][dim.value] == pytest.approx(want.values[dim], rel=1e-12, abs=1e-12)
            assert have["confidence"][dim.value] == pytest.approx(want.confidence[dim], rel=1e-12, abs=1e-12)
        assert have["uncertainty"] == pytest.approx(want.uncertainty, rel=1e-12)
        assert have["evidence_count"] == want.evidence_count
        assert have["violations"] == want.violations


def test_chaincode_merkle_root_matches_the_simulator():
    leaves = [("b", "2"), ("a", "1"), ("c", "3")]
    script = ("const c=require(%r);process.stdout.write(c.merkleRoot(%s))"
              % (str(HARNESS.parent.parent / "lib" / "core.js"), json.dumps(leaves)))
    got = subprocess.run([NODE, "-e", script], capture_output=True, text=True, check=True).stdout
    assert got == merkle_root(leaves)


def test_chaincode_rejects_what_the_simulator_rejects():
    good = Receipt(task_id="t", node_id="fog-1", vehicle_id="car-1", attestor_rsu_id="rsu-1",
                   subject_operator="op1", attestor_operator="op2", assigned_at=0.0, deadline_at=0.04,
                   vehicle_signed_at=0.03, result_hash="h", node_claim=None,
                   signers=frozenset({"rsu-1", "car-1"}))
    bad = [replace(good, signers=frozenset({"rsu-1", "car-1", "fog-1"})),
           replace(good, attestor_operator="op1"),
           replace(good, signers=frozenset({"rsu-1"}))]
    script = ("const c=require(%r);const rs=JSON.parse(process.argv[1]);"
              "process.stdout.write(JSON.stringify(rs.map(r=>c.validateReceipt(r)===null)))"
              % str(HARNESS.parent.parent / "lib" / "core.js"))
    records = json.dumps([receipt_record(r) for r in [good] + bad])
    got = json.loads(subprocess.run([NODE, "-e", script, records], capture_output=True, text=True, check=True).stdout)
    assert got == [True, False, False, False]
