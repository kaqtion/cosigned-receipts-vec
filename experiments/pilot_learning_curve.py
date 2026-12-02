"""Learning-curve pilot (Step 2): is 60 PPO iterations of 120 s episodes enough?

The supervisor asked for the learning curves before the main training. Design (fixed before any run):

  networks   proposed (GAT+MAPPO, trust features and gate) and the learned scheduler with no trust
             (row 6b), 3 training seeds each (111000, 112000, 113000): 6 networks.
  training   LuST 07:30-08:00, 120 s episodes, 120 iterations, on the training mix of attackers
             (obvious, subtle, camouflaged, on-off; experiments/step2.py). Every iteration's
             training-episode measures are logged, and the network is saved at 30, 60, 90, 120.
  test       each saved network on held-out 08:00-08:30 traffic against the same mix, test seeds
             86011/86017/86027/86029/86041, 300 s runs, steady state (after the first 60 s).

Pre-registered rule: 60 iterations is enough if, for both schedulers, going from 60 to 120 iterations
changes held-out urgent jobs sent to attackers and urgent deadlines missed by less than 0.5
percentage points each (mean over 3 networks x 5 test seeds). Otherwise the main training uses 120.

Run:  python -u -m experiments.pilot_learning_curve            # ~5 h
      python -u -m experiments.pilot_learning_curve --report
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

from experiments.phase15_lust_all import EVAL_HORIZON, EVAL_SEEDS, LEARNED, learned_policy, windows
from experiments.step2 import world
from verisched.env import Simulation
from verisched.traces import LUST_TEST, LUST_TRAIN

ROOT = Path(__file__).resolve().parent.parent
CURVE = ROOT / "results" / "lc_pilot_curve.jsonl"
TEST = ROOT / "results" / "lc_pilot_test.jsonl"
MODELS = ROOT / "checkpoints" / "lc_pilot"
VARIANTS = {"proposed": LEARNED[5], "notrust": LEARNED[3]}
TRAIN_SEEDS = (111000, 112000, 113000)
ITERATIONS = 120
SAVE_AT = (30, 60, 90, 120)
EPISODE_S = 120.0
WORKERS = 10


def net_for(variant: str):
    from verisched.learning.model import SchedulerNet
    _, encoder, placement, *_ = VARIANTS[variant]
    return SchedulerNet(trust_placement=placement, encoder=encoder)


def path(variant: str, seed: int, it: int) -> Path:
    return MODELS / f"{variant}_{seed}_{it}.pt"


def train_job(job) -> str:
    import torch
    from verisched.learning.train import PPOConfig, train
    torch.set_num_threads(1)
    variant, seed = job
    _, _, _, _, gate, migration, _ = VARIANTS[variant]
    cfg = replace(world("mix", LUST_TRAIN, gate, migration), horizon_s=EPISODE_S)
    MODELS.mkdir(parents=True, exist_ok=True)
    rows = []

    def record(i, net, row):
        rows.append({"variant": variant, "train_seed": seed, **row})
        if i + 1 in SAVE_AT:
            torch.save({"state_dict": net.state_dict(), "variant": variant, "iterations": i + 1},
                       path(variant, seed, i + 1))

    train(cfg, PPOConfig(iterations=ITERATIONS, episode_seed_base=seed), net=net_for(variant),
          log=lambda *a: None, on_iteration=record)
    with CURVE.open("a") as out:
        for r in rows:
            out.write(json.dumps(r) + "\n")
    return f"{variant} {seed}"


def test_job(job) -> list:
    import torch
    torch.set_num_threads(1)
    variant, seed, it = job
    _, _, _, _, gate, migration, _ = VARIANTS[variant]
    net = net_for(variant)
    net.load_state_dict(torch.load(path(variant, seed, it), weights_only=False)["state_dict"])
    rows = []
    for s in EVAL_SEEDS:
        cfg = replace(world("mix", LUST_TEST, gate, migration).with_seed(s), horizon_s=EVAL_HORIZON)
        sim = Simulation(cfg, policy=learned_policy(cfg, net, s + seed))
        sim.run()
        rows.append({"_key": f"{variant}|{seed}|{it}", "variant": variant, "train_seed": seed,
                     "iterations": it, "seed": s, **windows(sim.task_log)})
    return rows


def pool(fn, jobs, workers, out=None):
    started = time.time()
    with ProcessPoolExecutor(workers) as ex:
        futures = {ex.submit(fn, j): j for j in jobs}
        for i, f in enumerate(as_completed(futures), 1):
            res = f.result()
            if out is not None:
                with out.open("a") as o:
                    for r in res:
                        o.write(json.dumps(r) + "\n")
            print(f"  {i}/{len(jobs)} done ({futures[f]}), {(time.time() - started) / 60:.0f} min", flush=True)


def run() -> None:
    CURVE.parent.mkdir(exist_ok=True)
    todo = [(v, s) for v in VARIANTS for s in TRAIN_SEEDS if not path(v, s, ITERATIONS).exists()]
    print(f"  training {len(todo)} networks x {ITERATIONS} iterations", flush=True)
    pool(train_job, todo, min(WORKERS, max(1, len(todo))))
    done = {json.loads(l)["_key"] for l in TEST.open()} if TEST.exists() else set()
    todo = [(v, s, it) for v in VARIANTS for s in TRAIN_SEEDS for it in SAVE_AT
            if f"{v}|{s}|{it}" not in done]
    print(f"  testing {len(todo)} saved networks ({len(todo) * len(EVAL_SEEDS)} runs)", flush=True)
    pool(test_job, todo, WORKERS, TEST)


def report() -> None:
    curve = [json.loads(l) for l in CURVE.open()]
    print("== training episodes (mean over 3 networks, 10-iteration windows): reward / urgent to attackers % / urgent missed %")
    for v in VARIANTS:
        print(f"  {v}")
        for lo in range(0, ITERATIONS, 10):
            rs = [r for r in curve if r["variant"] == v and lo <= r["iteration"] < lo + 10]
            if rs:
                print(f"    {lo + 1:3d}-{lo + 10:3d}  {statistics.fmean(r['reward'] for r in rs):7.3f}"
                      f"  {100 * statistics.fmean(r['sc_exposure'] for r in rs):5.2f}"
                      f"  {100 * statistics.fmean(r['sc_miss'] for r in rs):5.2f}")
    test = [json.loads(l) for l in TEST.open()]
    print("\n== held-out test, steady state: urgent to attackers % / urgent missed % / all missed %")
    change = {}
    for v in VARIANTS:
        for it in SAVE_AT:
            rs = [r for r in test if r["variant"] == v and r["iterations"] == it]
            if not rs:
                continue
            m = {k: 100 * statistics.fmean(r[k] for r in rs)
                 for k in ("steady_sc_exposure", "steady_sc_miss", "steady_all_miss")}
            change.setdefault(v, {})[it] = m
            print(f"  {v:8s} {it:3d} it.  {m['steady_sc_exposure']:5.2f}  {m['steady_sc_miss']:5.2f}"
                  f"  {m['steady_all_miss']:5.2f}   (n={len(rs)})")
    ok = True
    for v, m in change.items():
        if 60 in m and 120 in m:
            d = {k: m[120][k] - m[60][k] for k in ("steady_sc_exposure", "steady_sc_miss")}
            enough = all(abs(x) < 0.5 for x in d.values())
            ok &= enough
            print(f"  {v}: 60 -> 120 changes exposure {d['steady_sc_exposure']:+.2f}, "
                  f"miss {d['steady_sc_miss']:+.2f} -> {'60 enough' if enough else 'not enough'}")
    print(f"\n  RULE: {'60 iterations' if ok else '120 iterations'} for the main training")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    report() if a.report else run()
