"""Phase 10: does the system still work on real traffic? (D-39)

The same schedulers on two roads: the ring (constant speeds, fixed 36 cars) and a 1.2 km stretch
of real Luxembourg traffic replayed from SUMO (lights, queues, cars coming and going). LuST runs
use the held-out 08:00-08:30 window; the learned model was trained on the ring only, so this is
also a test of how well it transfers.

Kept small on purpose: 5 seeds, 45 s, one table. Differences are LuST minus ring, paired on seed.

Run:  python -u -m experiments.phase10_lust
"""

from __future__ import annotations

import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from verisched.config import SimConfig
from verisched.enums import Criticality
from verisched.env import Simulation
from verisched.traces import LUST_TEST, LUST_TRACE

SEEDS = (71011, 71023, 71039, 71059, 71069)
HORIZON_S = 45.0
SC = Criticality.SAFETY_CRITICAL
CHECKPOINT = Path(__file__).resolve().parent.parent / "checkpoints" / "gat_mappo.pt"
POLICIES = ("trust-threshold", "GAT+MAPPO")
LEVELS = (1.0, 0.3)


def config(road: str, dishonesty: float, seed: int) -> SimConfig:
    cfg = replace(SimConfig().pre_d40(), horizon_s=HORIZON_S, seed=seed)
    cfg = replace(cfg, attack=replace(cfg.attack, queue_lie_fraction=1.0 - dishonesty,
                                      capability_lie_aggression=0.9 * dishonesty))
    return cfg.with_trace(LUST_TRACE, LUST_TEST) if road == "LuST" else cfg


def run_one(job) -> dict:
    policy, dishonesty, road, seed = job
    cfg = config(road, dishonesty, seed)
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
    r = sim.run()
    return {"policy": policy, "d": dishonesty, "road": road, "seed": seed,
            "exposure": r.safety_critical_exposure,
            "miss": r.per_class[SC].deadline_miss_rate,
            "on_car": r.per_class[SC].local_fallback_rate,
            "tasks": sum(m.settled for m in r.per_class.values()) / HORIZON_S}


def main() -> int:
    if not LUST_TRACE.exists():
        sys.exit(f"missing {LUST_TRACE} - see experiments/sumo_trace.py")
    jobs = [(p, d, road, s) for p in POLICIES for d in LEVELS for road in ("ring", "LuST")
            for s in SEEDS]
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(run_one, jobs))

    def pick(p, d, road):
        return sorted((r for r in rows if (r["policy"], r["d"], r["road"]) == (p, d, road)),
                      key=lambda r: r["seed"])

    print(f"\n  {len(SEEDS)} seeds, {HORIZON_S:.0f} s; LuST = held-out 08:00-08:30 traffic\n")
    print(f"  {'':<32}{'road':<6}{'urgent to attackers':>21}{'urgent missed':>15}"
          f"{'urgent on car':>15}{'jobs/s':>8}")
    for p in POLICIES:
        for d in LEVELS:
            label = f"{p}, {'obvious' if d == 1.0 else 'subtle'} lies"
            for road in ("ring", "LuST"):
                rs = pick(p, d, road)
                print(f"  {label if road == 'ring' else '':<32}{road:<6}"
                      f"{statistics.fmean(r['exposure'] for r in rs):>21.1%}"
                      f"{statistics.fmean(r['miss'] for r in rs):>15.1%}"
                      f"{statistics.fmean(r['on_car'] for r in rs):>15.1%}"
                      f"{statistics.fmean(r['tasks'] for r in rs):>8.0f}")
            ring, lust = pick(p, d, "ring"), pick(p, d, "LuST")
            for key in ("exposure", "miss"):
                diff = [b[key] - a[key] for a, b in zip(ring, lust)]
                m = statistics.fmean(diff)
                h = 2.776 * statistics.stdev(diff) / len(diff) ** 0.5
                sig = "" if (m - h) * (m + h) > 0 else "  (no clear difference)"
                print(f"  {'':<38}LuST - ring, {key:<9}{m:+.1%} [{m - h:+.1%}, {m + h:+.1%}]{sig}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
