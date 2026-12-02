"""End to end on a real Hyperledger Fabric network (D-47).

The same held-out LuST traffic is run twice per seed with the trust-threshold scheduler: once on
the simulated ledger, once on the VeriSched chaincode on a Fabric network through fabric/bridge,
paced to the wall clock so every commit and read delay is the network's own. Jobs are split into
the first minute and the rest, as in D-46. Also reported: what the chain itself counted (receipts
validated and rejected, trust updates, violations) and the network's measured commit and
visibility delays.

Run on the network (see .github/workflows/fabric-e2e.yml), with the bridge listening:
      python -u -m experiments.fabric_e2e --seeds 3 --horizon 120
Locally against the bridge's mock mode (MOCK=1 node fabric/bridge/server.js):
      python -u -m experiments.fabric_e2e --seeds 1 --horizon 20
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path

from verisched.config import SimConfig
from verisched.enums import Criticality, Outcome
from verisched.env import Simulation
from verisched.traces import LUST_TEST, LUST_TRACE

SEEDS = (87011, 87013, 87017, 87019, 87023)
WARMUP = 60.0
SC = Criticality.SAFETY_CRITICAL.value
MISSED = {Outcome.LATE.value, Outcome.DROPPED.value, Outcome.ORPHANED.value}
OUT = Path(__file__).resolve().parent.parent / "results" / "fabric_e2e.json"


def window(log, keep):
    urgent = [r for r in log if r[1] == SC and keep(r[0])]
    jobs = [r for r in log if keep(r[0])]
    n, a = max(1, len(urgent)), max(1, len(jobs))
    return {"urgent_to_attackers": sum(r[3] for r in urgent) / n,
            "urgent_missed": sum(r[2] in MISSED for r in urgent) / n,
            "all_missed": sum(r[2] in MISSED for r in jobs) / a, "urgent_jobs": len(urgent)}


def run(backend: str, seed: int, horizon: float, url: str, scale: float) -> dict:
    cfg = replace(SimConfig(), horizon_s=horizon, seed=seed).with_trace(LUST_TRACE, LUST_TEST)
    cfg = replace(cfg, ledger=replace(cfg.ledger, backend=backend, fabric_url=url, fabric_time_scale=scale))
    started = time.time()
    sim = Simulation(cfg, policy_name="trust_threshold")
    sim.run()
    ledger = sim.ledgers[0]
    row = {"backend": backend, "seed": seed, "horizon_s": horizon, "wall_s": time.time() - started,
           "cold": window(sim.task_log, lambda t: t < WARMUP),
           "steady": window(sim.task_log, lambda t: t >= WARMUP),
           "receipts_sent": len(ledger.receipts)}
    if backend == "fabric":
        row["bridge"] = ledger.close()
        ledger._refresh(horizon)
        row["chain"] = ledger.chain_stats
        row["max_lag_s"] = ledger.max_lag_s
        row["run_id"] = ledger.run_id
    return row


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--horizon", type=float, default=120.0)
    parser.add_argument("--url", default="http://127.0.0.1:7700")
    parser.add_argument("--scale", type=float, default=1.0)
    args = parser.parse_args()
    rows = []
    for seed in SEEDS[:args.seeds]:
        for backend in ("sim", "fabric"):
            row = run(backend, seed, args.horizon, args.url, args.scale)
            rows.append(row)
            s = row["steady"]
            print(f"  seed {seed} {backend:<6} wall {row['wall_s']:6.1f}s  steady: urgent to attackers "
                  f"{s['urgent_to_attackers']:6.2%}  urgent missed {s['urgent_missed']:6.2%}  all missed "
                  f"{s['all_missed']:6.2%}", flush=True)
            if backend == "fabric":
                c, b = row["chain"], row["bridge"]
                print(f"    chain: {c.get('receipts')} receipts validated, {c.get('rejected_receipts')} rejected, "
                      f"{c.get('trust_updates')} trust updates, {c.get('violations')} violations, "
                      f"{c.get('epochs')} epochs | network: commit p50 {b['commit_ms_p50']} ms p95 "
                      f"{b['commit_ms_p95']} ms, visibility p50 {b['visibility_ms_p50']} ms, "
                      f"{b['failures']} failed tx | max lag {row['max_lag_s'] * 1000:.0f} ms", flush=True)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(rows, indent=1))
    print()
    for w in ("cold", "steady"):
        for key in ("urgent_to_attackers", "urgent_missed", "all_missed"):
            sim_v = [r[w][key] for r in rows if r["backend"] == "sim"]
            fab_v = [r[w][key] for r in rows if r["backend"] == "fabric"]
            print(f"  {w:<6} {key:<20} simulated ledger {statistics.fmean(sim_v):7.2%}   real Fabric "
                  f"{statistics.fmean(fab_v):7.2%}")
    print(f"\n  wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
