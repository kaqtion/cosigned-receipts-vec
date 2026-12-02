"""Phase 9: how fast does the ledger need to be? (D-38)

The visibility lag - write latency + block interval + cache refresh + epoch - is currently 5.01 s,
built from Fabric's default 2-second BatchTimeout. It feeds both headline errors:

  * a newcomer's first evidence is invisible for ~5 s, and median time to qualify for urgent work
    is 5.7 s, so 11% of the time nobody in a zone qualifies and urgent work falls back on the car;
  * an attacker's first failures are invisible for the same ~5 s, which is where 37% of the
    learned scheduler's residual exposure happens.

Fabric's BatchTimeout is a configuration value; lowering it makes smaller, more frequent blocks.
Fabric's ordering has no forks, so a committed block is final - unlike Solana, whose ~300-400 ms
slots reach full finality only after ~12.8 s. Four settings are compared, epoch kept equal to the
block interval (batching finer than a block cannot settle sooner):

    block 2.0 s, cache 1.0 s   ->  visibility 5.01 s   (current, Fabric default)
    block 1.0 s, cache 0.5 s   ->  2.51 s
    block 0.5 s, cache 0.25 s  ->  1.26 s
    block 0.25 s, cache 0.1 s  ->  0.61 s

Run:  python -u -m experiments.phase9_ledger_speed
      python -u -m experiments.phase9_ledger_speed --fresh
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Dict, List

from verisched.config import SimConfig
from verisched.enums import Criticality
from verisched.env import Simulation

DEV_SEEDS = (11, 12, 13, 14, 15)
FRESH_SEEDS = (66013, 66029, 66037, 66047, 66067, 66071, 66083)
HORIZON_S = 45.0
T_CRIT = {5: 2.776, 7: 2.447}
SC = Criticality.SAFETY_CRITICAL
CHECKPOINT = Path(__file__).resolve().parent.parent / "checkpoints" / "gat_mappo.pt"

SPEEDS = {
    "5.0 s (current)": (2.0, 1.0),
    "2.5 s": (1.0, 0.5),
    "1.3 s": (0.5, 0.25),
    "0.6 s": (0.25, 0.1),
}
SETTINGS = [("trust-threshold", 1.0), ("trust-threshold", 0.3), ("GAT+MAPPO", 1.0)]


def config(speed: str, dishonesty: float, seed: int) -> SimConfig:
    block, cache = SPEEDS[speed]
    cfg = replace(SimConfig().pre_d40(), horizon_s=HORIZON_S, seed=seed)
    cfg = replace(cfg, attack=replace(cfg.attack, queue_lie_fraction=1.0 - dishonesty,
                                      capability_lie_aggression=0.9 * dishonesty))
    return replace(cfg, ledger=replace(cfg.ledger, block_interval_s=block, epoch_s=block,
                                       cache_refresh_s=cache))


def run_one(job) -> Dict:
    policy, dishonesty, speed, seed = job
    cfg = config(speed, dishonesty, seed)
    if policy == "GAT+MAPPO":
        import torch
        torch.set_num_threads(1)
        from verisched.learning.checkpoint import load_checkpoint
        from verisched.learning.model import SchedulerNet
        from verisched.learning.policy import LearnedPolicy
        net, _ = load_checkpoint(CHECKPOINT, SchedulerNet())
        sim = Simulation(cfg, policy=LearnedPolicy(cfg, net=net, train=False, stochastic=True))
    else:
        sim = Simulation(cfg, policy_name="trust_threshold")
    result = sim.run()
    sc = result.per_class[SC]
    return {
        "policy": policy, "dishonesty": dishonesty, "speed": speed, "seed": seed,
        "sc_exposure": result.safety_critical_exposure,
        "sc_miss": sc.deadline_miss_rate,
        "sc_on_car": sc.local_fallback_rate,
        "all_miss": (sum(m.late + m.dropped + m.orphaned for m in result.per_class.values())
                     / max(1, sum(m.settled for m in result.per_class.values()))),
        "writes_per_s": result.ledger.writes_submitted / HORIZON_S,
        "lag_s": sim.ledgers[0].time_to_visibility,
    }


def paired(a: List[Dict], b: List[Dict], key: str) -> tuple:
    a = sorted(a, key=lambda r: r["seed"])
    b = sorted(b, key=lambda r: r["seed"])
    d = [y[key] - x[key] for x, y in zip(a, b)]
    mean = statistics.fmean(d)
    half = T_CRIT.get(len(d), 2.447) * statistics.stdev(d) / len(d) ** 0.5
    return mean, half, (mean - half) * (mean + half) > 0


COLS = [("lag_s", "visibility", ".2f"), ("sc_exposure", "SC exposure", ".2%"),
        ("sc_miss", "SC miss", ".1%"), ("sc_on_car", "SC on car", ".1%"),
        ("all_miss", "all miss", ".1%"), ("writes_per_s", "writes/s", ".1f")]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    seeds = FRESH_SEEDS if args.fresh else DEV_SEEDS

    jobs = [(p, d, s, seed) for p, d in SETTINGS for s in SPEEDS for seed in seeds]
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(run_one, jobs))
    by = defaultdict(list)
    for r in rows:
        by[(r["policy"], r["dishonesty"], r["speed"])].append(r)

    for policy, d in SETTINGS:
        print()
        print("=" * 108)
        print(f"  {policy}, dishonesty {d}, {HORIZON_S:.0f} s, {len(seeds)} "
              f"{'held-out' if args.fresh else 'development'} seeds")
        print("=" * 108)
        print(f"  {'ledger visibility':<20}" + "".join(f"{n:>14}" for _, n, _ in COLS))
        for s in SPEEDS:
            rs = by[(policy, d, s)]
            print(f"  {s:<20}" + "".join(
                f"{statistics.fmean(r[k] for r in rs):>14{f}}" for k, _, f in COLS))
        print("  paired against the current 5.0 s:")
        base = by[(policy, d, "5.0 s (current)")]
        for s in list(SPEEDS)[1:]:
            for key, name, fmt in (COLS[1], COLS[2], COLS[3]):
                mean, half, sig = paired(base, by[(policy, d, s)], key)
                print(f"    {s:<18}{name:<13}{mean:+{fmt}}  [{mean - half:+{fmt}}, "
                      f"{mean + half:+{fmt}}]{'' if sig else '  (includes 0)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
