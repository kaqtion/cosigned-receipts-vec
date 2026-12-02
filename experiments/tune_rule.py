"""Tune the trust-threshold rule's margin, for the rule and for Beta, on the TRAINING window only
(supervisor, email 6: "tuned on the 07:30-08:00 training window, not on the test seeds").

Fixed before running (6 Nov 2026):
  world      the Step 2 design (strict co-signing, unsigned receipts score bad news), corridor 1,
             the training mix of attackers (obvious, subtle, camouflaged, on-off), as the
             networks are trained; 07:30-08:00 traffic; 300 s runs
  seeds      141000, 142000, 143000, 144000, 145000 - none of them a test seed, and clear of every
             network-training episode seed (121000-130119)
  margins    0.00, 0.05, 0.10 (the old default), 0.15, 0.20, 0.30 above the class floor
  criterion  the fewest urgent jobs that failed the car: steady-state urgent misses plus urgent
             wrong results, mean over the seeds. Ties within 0.05 points go to the smaller urgent
             exposure. Rule and Beta are tuned separately; each keeps its own margin.

The chosen margins are written to results/rule_tuning.json, which experiments/step2_main.py reads.

Run:  python -u -m experiments.tune_rule
"""

from __future__ import annotations

import json
import statistics
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from experiments.phase15_lust_all import EVAL_HORIZON, windows
from experiments.step2 import Step2Simulation, beta
from experiments.step2_main import TUNING, design, world
from verisched.traces import LUST_TRAIN

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "rule_tuning_runs.jsonl"
SEEDS = (141000, 142000, 143000, 144000, 145000)
MARGINS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30)
WORKERS = 10


def job(j) -> dict:
    method, margin, seed = j
    cfg = design(world("mix", LUST_TRAIN, True))
    if method == "beta":
        cfg = beta(cfg)
    cfg = replace(cfg, rule_margin=margin, horizon_s=EVAL_HORIZON).with_seed(seed)
    sim = Step2Simulation(cfg, policy_name="trust_threshold")
    sim.run()
    w = windows(sim.task_log)
    return {"method": method, "margin": margin, "seed": seed,
            "failed": w["steady_sc_miss"] + w["steady_sc_wrong"],
            "exposure": w["steady_sc_exposure"], "miss": w["steady_sc_miss"],
            "all_miss": w["steady_all_miss"]}


def main() -> None:
    jobs = [(m, g, s) for m in ("rule", "beta") for g in MARGINS for s in SEEDS]
    with ProcessPoolExecutor(WORKERS) as ex:
        rows = list(ex.map(job, jobs))
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows))
    chosen = {}
    for method in ("rule", "beta"):
        print(f"  {method}: margin  urgent failed  urgent to attackers  all missed (%, mean of 5 seeds)")
        table = []
        for g in MARGINS:
            rs = [r for r in rows if r["method"] == method and r["margin"] == g]
            f, e, a = (100 * statistics.fmean(r[k] for r in rs) for k in ("failed", "exposure", "all_miss"))
            table.append((g, f, e))
            print(f"    {g:4.2f}   {f:6.2f}   {e:6.2f}   {a:6.2f}")
        best = min(f for _, f, _ in table)
        g, f, e = min((t for t in table if t[1] <= best + 0.05), key=lambda t: (t[2], t[0]))
        chosen[method] = g
        print(f"    -> margin {g:.2f} (urgent failed {f:.2f}%, to attackers {e:.2f}%)")
    TUNING.write_text(json.dumps(chosen))
    print(f"  wrote {TUNING}: {chosen}")


if __name__ == "__main__":
    main()
