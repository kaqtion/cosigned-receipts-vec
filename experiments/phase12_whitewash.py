"""Phase 12: whitewashing, and operator deposits as the defence (D-42).

A whitewashing attacker, once its record is worse than a fresh one's, re-registers under a new id
with the same operator's sponsorship. The defence designed in D-05 and built here: each operator
lodges a deposit, every violation by one of its nodes is slashed from it, and newcomers start at
the trust prior scaled by what is left - nothing once it is gone.

Whether that works depends on where attackers come from, so both cases are run: attackers spread
across all six operators like honest nodes, and attackers all sponsored by one operator.

Held-out LuST traffic (08:00-08:30), 5 seeds, 45 s, trust-threshold.

Run:  python -u -m experiments.phase12_whitewash
"""

from __future__ import annotations

import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

from verisched.config import SimConfig
from verisched.enums import Criticality
from verisched.env import Simulation
from verisched.traces import LUST_TEST, LUST_TRACE

SEEDS = (83003, 83009, 83023, 83029, 83039)
ARMS = [
    ("no whitewashing", False, False, False),
    ("whitewashing, attackers spread", True, False, False),
    ("  + deposits", True, False, True),
    ("whitewashing, one bad operator", True, True, False),
    ("  + deposits", True, True, True),
]


def run(job) -> tuple:
    name, whitewash, concentrated, deposits, seed = job
    cfg = replace(SimConfig(), horizon_s=45.0, seed=seed).with_trace(LUST_TRACE, LUST_TEST)
    cfg = replace(cfg, attack=replace(cfg.attack, whitewash=whitewash,
                                      attacker_operators=1 if concentrated else 0),
                  operators=replace(cfg.operators, enabled=deposits))
    sim = Simulation(cfg, policy_name="trust_threshold")
    r = sim.run()
    sc = r.per_class[Criticality.SAFETY_CRITICAL]
    refused = sim.ledgers[0].stats.refused_registrations
    return (name, concentrated, deposits, r.safety_critical_exposure, sc.deadline_miss_rate,
            sc.local_fallback_rate, r.whitewashes, r.honest_refused, refused - r.honest_refused)


def main() -> int:
    jobs = [(*arm, s) for arm in ARMS for s in SEEDS]
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(run, jobs))
    print(f"\n  held-out LuST traffic, {len(SEEDS)} seeds, 45 s, trust-threshold\n")
    print(f"  {'':<34}{'urgent to attackers':>20}{'urgent missed':>15}{'urgent on car':>15}"
          f"{'rejoins':>9}{'honest refused':>16}{'attackers refused':>19}")
    for name, _, concentrated, deposits in ARMS:
        rs = [r for r in rows if r[0] == name and r[1] == concentrated and r[2] == deposits]
        m = lambda i: statistics.fmean(r[i] for r in rs)
        print(f"  {name:<34}{m(3):>20.2%}{m(4):>15.1%}{m(5):>15.1%}{m(6):>9.0f}{m(7):>16.1f}{m(8):>19.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
