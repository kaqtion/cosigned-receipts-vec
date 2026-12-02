"""Check that the Beta fix (26 Nov 2026) changes no Stage 2 result (supervisor, 26 Nov reply, point 2).

The fix: in verisched/env.py _record, the honest local RSU blocks a colluding operator's fake
success only for a method that co-signs (disputes.attestation != "off"). Before, the Beta baseline
got that block too. The branch only runs with attack.colluding_operator, which no Stage 2 setting
sets, and every stored Stage 2 row has fakes_blocked = fakes_passed = fakes_unsigned = 0.

Fixed before running:
  1. Every (setting, arm, method) of Stage 2 is rerun once, with its first attacker and first network,
     on all 5 test seeds, through step2_main.eval_job, and every stored field must match exactly.
  2. The fix must act where it should: in the colluding setting, betanet now has fakes_blocked = 0
     and fakes_passed > 0, while ours (strict co-signing) still has fakes_blocked > 0.

Run:  python -u -m experiments.check_beta_fix
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from experiments.phase15_lust_all import EVAL_HORIZON
from experiments.step2 import SEVEN, Step2Simulation
from experiments.step2_main import (EVAL_SEEDS, TRAIN_SEEDS, eval_job, learned_policy, load_net,
                                    setting_cfg)

ROOT = Path(__file__).resolve().parent.parent
STAGE2 = ROOT / "results" / "step2_stage2.jsonl"
OUT = ROOT / "results" / "beta_fix_check.txt"
WORKERS = 10


def sample_jobs():
    rows = [json.loads(l) for l in STAGE2.open(encoding="utf-8")]
    order = {a: i for i, a in enumerate(SEVEN)}
    best = {}
    for r in rows:
        cell = (r["setting"], r["arm"], r["method"])
        rank = (order.get(r["attack"], 99), r["attack"], r["train_seed"] or 0)
        if cell not in best or rank < best[cell][0]:
            best[cell] = (rank, (r["setting"], r["arm"], r["attack"], r["method"], r["train_seed"]))
    jobs = sorted(j for _, j in best.values())
    stored = {}
    for r in rows:
        stored[(r["setting"], r["arm"], r["attack"], r["method"], r["train_seed"], r["seed"])] = r
    return jobs, stored


def colluding_job(j):
    import torch
    torch.set_num_threads(1)
    method, arm = j
    net = load_net(method, TRAIN_SEEDS[0])
    seed = EVAL_SEEDS[0]
    cfg = replace(setting_cfg("colluding", arm, "careful", method).with_seed(seed), horizon_s=EVAL_HORIZON)
    sim = Step2Simulation(cfg, policy=learned_policy(cfg, net, seed + TRAIN_SEEDS[0]))
    sim.run()
    return method, arm, {k: sim.witness[k] for k in ("fakes_blocked", "fakes_passed", "fakes_unsigned")}


def main() -> None:
    jobs, stored = sample_jobs()
    lines = [f"{len(jobs)} cells x {len(EVAL_SEEDS)} test seeds = {len(jobs) * len(EVAL_SEEDS)} runs"]
    print(lines[0], flush=True)
    bad = []
    with ProcessPoolExecutor(WORKERS) as ex:
        coll = ex.map(colluding_job, [("betanet", "-"), ("proposed", "strict"), ("proposed", "asbuilt")])
        for j, rows in zip(jobs, ex.map(eval_job, jobs)):
            for r in rows:
                ref = stored[(r["setting"], r["arm"], r["attack"], r["method"], r["train_seed"], r["seed"])]
                diff = [k for k in ref if k != "_key" and ref[k] != r.get(k)]
                if diff:
                    bad.append((j, r["seed"], diff))
            msg = f"  {j}: {'identical' if not any(b[0] == j for b in bad) else 'DIFFERS'}"
            print(msg, flush=True)
            lines.append(msg)
        coll = list(coll)
    lines.append(f"\nPart 1: {len(jobs) * len(EVAL_SEEDS) - len(bad)} runs identical in every stored field, "
                 f"{len(bad)} differ" + ("" if not bad else f": {bad}"))
    lines.append("Part 2, colluding setting (careful attackers, first network, first test seed):")
    for method, arm, w in coll:
        lines.append(f"  {method:9s} {arm:8s} {w}")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[-5:]))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
