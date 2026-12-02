"""The final evaluation on a real Hyperledger Fabric network (D-48).

Phase 14's world exactly - held-out LuST traffic (08:00-08:30), 300 s runs, its five test seeds,
new default defences - run twice per seed on the same machine: once on the simulated ledger and
once on the VeriSched chaincode through fabric/bridge, paced to the wall clock so every commit and
read delay is the network's own. Jobs are split into the first minute and steady state as in D-46.

The learned scheduler is slower than the rule, so whether it keeps the wall-clock pace on a given
machine is measured, not assumed: every Fabric row records how far the simulation ever fell
behind the clock (max_lag_s) and for what share of the run it was more than 0.1 s behind (behind_share).

Run on the network (see .github/workflows/fabric-eval.yml), with the bridge listening:
      python -u -m experiments.fabric_eval --attack subtle
      python -u -m experiments.fabric_eval --attack camouflaged --policy ai --model data/models/8_camouflaged_93000.pt
Locally against the bridge's mock mode (MOCK=1 node fabric/bridge/server.js):
      python -u -m experiments.fabric_eval --attack obvious --seeds 86011 --horizon 70
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

from experiments.phase11_final import world
from experiments.phase15_lust_all import EVAL_SEEDS, windows
from verisched.env import Simulation
from verisched.traces import LUST_TEST

ROOT = Path(__file__).resolve().parent.parent


def run(backend: str, attack: str, policy: str, model, seed: int, horizon: float, url: str) -> dict:
    cfg = replace(world(attack, True, LUST_TEST).with_seed(seed), horizon_s=horizon)
    cfg = replace(cfg, ledger=replace(cfg.ledger, backend=backend, fabric_url=url, fabric_time_scale=1.0))
    if policy == "rule":
        sim = Simulation(cfg, policy_name="trust_threshold")
    else:
        import torch
        from verisched.learning.policy import LearnedPolicy
        torch.set_num_threads(1)
        torch.manual_seed(seed + 93000)
        sim = Simulation(cfg, policy=LearnedPolicy(cfg, net=model, train=False, stochastic=True))
    started = time.time()
    sim.run()
    ledger = sim.ledgers[0]
    row = {"backend": backend, "attack": attack, "policy": policy, "seed": seed, "horizon_s": horizon,
           "wall_s": time.time() - started, **windows(sim.task_log), "receipts_sent": len(ledger.receipts)}
    if backend == "fabric":
        row["bridge"] = ledger.close()
        ledger._refresh(horizon)
        row["chain"] = ledger.chain_stats
        row["max_lag_s"] = ledger.max_lag_s
        row["behind_share"] = ledger.behind_ticks / max(1, ledger.paced_ticks)
        row["run_id"] = ledger.run_id
    return row


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attack", required=True, choices=("obvious", "subtle", "camouflaged", "careful"))
    parser.add_argument("--policy", default="rule", choices=("rule", "ai"))
    parser.add_argument("--model", default="")
    parser.add_argument("--seeds", default=",".join(str(s) for s in EVAL_SEEDS))
    parser.add_argument("--horizon", type=float, default=300.0)
    parser.add_argument("--url", default="http://127.0.0.1:7700")
    args = parser.parse_args()
    model = None
    if args.policy == "ai":
        import torch
        from verisched.learning.model import SchedulerNet
        model = SchedulerNet(trust_placement="feature")
        model.load_state_dict(torch.load(ROOT / args.model, weights_only=False)["state_dict"])
    out = ROOT / "results" / f"fabric_eval_{args.policy}_{args.attack}.json"
    out.parent.mkdir(exist_ok=True)
    rows = []
    for seed in (int(s) for s in args.seeds.split(",")):
        for backend in ("sim", "fabric"):
            row = run(backend, args.attack, args.policy, model, seed, args.horizon, args.url)
            rows.append(row)
            out.write_text(json.dumps(rows, indent=1))
            line = (f"  {args.policy} {args.attack} seed {seed} {backend:<6} wall {row['wall_s']:6.1f}s  steady: "
                    f"to attackers {row['steady_sc_exposure']:6.2%}  urgent missed {row['steady_sc_miss']:6.2%}  "
                    f"first minute missed {row['cold_sc_miss']:6.2%}")
            if backend == "fabric":
                c, b = row["chain"], row["bridge"]
                line += (f"\n    chain: {c.get('receipts')} receipts, {c.get('rejected_receipts')} rejected, "
                         f"{c.get('trust_updates')} trust updates, {c.get('violations')} violations | commit p50 "
                         f"{b['commit_ms_p50']} ms, visible p50 {b['visibility_ms_p50']} ms, {b['failures']} failed "
                         f"| max lag {row['max_lag_s']:.2f} s, behind the clock {row['behind_share']:.1%} of ticks")
            print(line, flush=True)
    print(f"\n  wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
