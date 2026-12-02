"""D-47: the simulator runs on the chaincode through the bridge (mock mode: same contract code,
in memory, no network). Needs Node.js; skipped without it."""

import os
import shutil
import socket
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import pytest

from verisched.config import SimConfig
from verisched.env import Simulation

NODE = shutil.which("node")
BRIDGE = Path(__file__).resolve().parent.parent / "fabric" / "bridge"
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js not installed")


@pytest.fixture(scope="module")
def bridge_url():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "MOCK": "1", "PORT": str(port)}
    proc = subprocess.Popen([NODE, "server.js"], cwd=BRIDGE, env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(50):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            break
        except OSError:
            time.sleep(0.1)
    yield f"http://127.0.0.1:{port}"
    proc.terminate()


def test_a_run_on_the_chaincode_validates_receipts_and_reads_trust_back(bridge_url):
    cfg = replace(SimConfig(), horizon_s=8.0, seed=3)
    cfg = replace(cfg, ledger=replace(cfg.ledger, backend="fabric", fabric_url=bridge_url, fabric_time_scale=0.0))
    sim = Simulation(cfg, policy_name="trust_threshold")
    result = sim.run()
    ledger = sim.ledgers[0]
    bridge = ledger.close()
    assert bridge["failures"] == 0 and bridge["transactions"] > 0
    assert ledger.chain_stats["receipts"] > 0 and ledger.chain_stats["rejected_receipts"] == 0
    assert ledger.chain_stats["trust_updates"] > 0
    assert len(ledger._mirror) > 0                      # trust came back from the chain
    assert result.per_class                             # and the run completed normally


def test_signed_receipts_verify_on_the_chaincode(bridge_url):
    pytest.importorskip("cryptography")
    cfg = replace(SimConfig(), horizon_s=4.0, seed=5)
    cfg = replace(cfg, ledger=replace(cfg.ledger, backend="fabric", fabric_url=bridge_url,
                                      fabric_time_scale=0.0, real_signatures=True))
    sim = Simulation(cfg, policy_name="trust_threshold")
    sim.run()
    ledger = sim.ledgers[0]
    ledger.close()
    ledger._refresh(4.0)
    assert ledger.chain_stats["receipts"] > 0
    assert ledger.chain_stats["rejected_receipts"] == 0   # every Ed25519 signature checked out
