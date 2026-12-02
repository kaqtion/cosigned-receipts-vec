"""Phase 13: the digital twin, and pipelined (DAG) applications (D-44).

The twin ranks nodes by an estimate the RSUs build themselves - outstanding work they assigned,
and the speed deliveries showed - instead of the node's own promise. Compared with the
trust-threshold rule it extends, on the four attackers of phase 11, then with 30% of efficiency
jobs turned into four-step pipelines.

Held-out LuST traffic (08:00-08:30), 5 seeds, 45 s. Paired on seed.

Run:  python -u -m experiments.phase13_twin_dag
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

SEEDS = (84011, 84017, 84023, 84047, 84053)
ATTACKS = {
    "obvious": dict(lies_about_resources=True, queue_lie_fraction=0.0, capability_lie_aggression=0.9),
    "subtle": dict(lies_about_resources=True, queue_lie_fraction=0.7, capability_lie_aggression=0.27),
    "camouflaged": dict(lies_about_resources=True, camouflage=True, queue_lie_fraction=0.0),
    "careful": dict(lies_about_resources=False),
}
POLICIES = ("trust_threshold", "twin_threshold")


def run(job) -> dict:
    policy, attack, dag, seed = job
    cfg = replace(SimConfig(), horizon_s=45.0, seed=seed).with_trace(LUST_TRACE, LUST_TEST)
    cfg = replace(cfg, attack=replace(cfg.attack, **ATTACKS[attack]),
                  dag=replace(cfg.dag, enabled=dag))
    r = Simulation(cfg, policy_name=policy).run()
    settled = sum(m.settled for m in r.per_class.values())
    return {"policy": policy, "attack": attack, "dag": dag, "seed": seed,
            "exposure": r.safety_critical_exposure,
            "sc_miss": r.per_class[Criticality.SAFETY_CRITICAL].deadline_miss_rate,
            "all_miss": sum(m.late + m.dropped + m.orphaned for m in r.per_class.values()) / max(1, settled),
            "dag_on_time": r.dag_on_time / max(1, r.dag_jobs), "dag_failed": r.dag_failed / max(1, r.dag_jobs)}


def pick(rows, policy, attack, dag, key):
    return [r[key] for r in sorted(rows, key=lambda r: r["seed"])
            if (r["policy"], r["attack"], r["dag"]) == (policy, attack, dag)]


def paired(a, b) -> str:
    d = [y - x for x, y in zip(a, b)]
    m = statistics.fmean(d)
    h = 2.776 * statistics.stdev(d) / len(d) ** 0.5
    return f"{m * 100:+.1f} [{(m - h) * 100:+.1f}, {(m + h) * 100:+.1f}]" + ("" if (m - h) * (m + h) > 0 else " n.s.")


def main() -> int:
    jobs = [(p, a, d, s) for p in POLICIES for a in ATTACKS for d in (False, True) for s in SEEDS]
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(run, jobs))
    keys = (("exposure", "urgent to attackers"), ("sc_miss", "urgent missed"), ("all_miss", "all missed"))
    print(f"\n  held-out LuST traffic, {len(SEEDS)} seeds, 45 s. twin minus rule, paired.\n")
    for dag in (False, True):
        print(f"  {'with 30% pipelined efficiency jobs' if dag else 'ordinary jobs'}")
        for a in ATTACKS:
            line = f"    {a:<12}"
            for k, n in keys:
                rule, twin = pick(rows, POLICIES[0], a, dag, k), pick(rows, POLICIES[1], a, dag, k)
                line += f"  {n}: {statistics.fmean(rule):6.1%} -> {statistics.fmean(twin):6.1%} {paired(rule, twin):<24}"
            print(line)
            if dag:
                for k, n in (("dag_on_time", "pipelines on time"), ("dag_failed", "pipelines broken")):
                    rule, twin = pick(rows, POLICIES[0], a, dag, k), pick(rows, POLICIES[1], a, dag, k)
                    print(f"    {'':<12}  {n}: {statistics.fmean(rule):6.1%} -> {statistics.fmean(twin):6.1%} {paired(rule, twin)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
