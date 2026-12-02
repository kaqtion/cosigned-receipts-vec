"""Why does MCT inside the gate miss 65.5% of urgent deadlines against obvious liars?
Hypothesis: evidence starvation. MCT (no probation) sends routine work to the liars' huge claims,
honest helpers never collect co-signed evidence, none reaches the urgent floor, urgent jobs stay
on the car and are late. Per class: share sent to attackers, share kept on the car, miss rate."""
import sys
import time
from collections import Counter
from dataclasses import replace
from multiprocessing import Pool

sys.path.insert(0, r"C:\Users\rishi\Documents\Projects\ai-task-scheduling")
from experiments.phase15_lust_all import lust, MISSED  # noqa: E402
from verisched.env import Simulation  # noqa: E402
from verisched.traces import LUST_TEST  # noqa: E402

HORIZON = 150.0


def job(args):
    policy, attack, seed = args
    t0 = time.time()
    cfg = replace(lust(attack, LUST_TEST).with_seed(seed), horizon_s=HORIZON)
    sim = Simulation(cfg, policy_name=policy)
    sim.run()
    out = {}
    for cls in sorted({r[1] for r in sim.task_log}):
        jobs = [r for r in sim.task_log if r[1] == cls and r[0] >= 60.0]
        n = max(1, len(jobs))
        out[cls] = (len(jobs), 100 * sum(r[3] for r in jobs) / n, 100 * sum(r[4] for r in jobs) / n,
                    100 * sum(r[2] in MISSED for r in jobs) / n,
                    Counter(r[2] for r in jobs if r[4]).most_common(3))
    return policy, attack, seed, out, time.time() - t0


if __name__ == "__main__":
    jobs = [(p, a, 86011) for p in ("mct", "trust_threshold") for a in ("obvious", "subtle")]
    with Pool(4) as pool:
        for policy, attack, seed, out, dt in pool.imap_unordered(job, jobs):
            print(f"== {policy} vs {attack} (seed {seed}, {dt:.0f} s)")
            for cls, (n, att, car, miss, oc) in out.items():
                print(f"   class {cls:3}: jobs {n:5d}  to attackers {att:5.1f}%  on car {car:5.1f}%  missed {miss:5.1f}%  car outcomes {oc}")
