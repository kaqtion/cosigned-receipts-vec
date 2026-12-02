"""Phase 1 gate: does the environment behave sensibly before any attacker or learner exists?

Checks that the churn process hits its analytical steady state, that dwell times match the
configured mean, that an honest population produces plausible deadline-miss rates, and that
the simulated ledger reproduces the read/write asymmetry it is supposed to.

Run:  python -m experiments.phase1_sanity
"""

from __future__ import annotations

import sys
from dataclasses import replace

from verisched.config import SimConfig
from verisched.enums import Criticality
from verisched.env import Simulation
from verisched.report import format_table

CHECKS = []


def check(name: str, passed: bool, detail: str) -> None:
    CHECKS.append({"check": name, "status": "PASS" if passed else "FAIL", "detail": detail})


def main() -> int:
    # Honest population: no attackers anywhere, so anything that goes wrong here is the
    # environment's fault and not an adversary's.
    cfg = replace(
        SimConfig(horizon_s=60.0, seed=1),
        churn=replace(SimConfig().churn, attacker_fraction=0.0),
    )
    # Pinned to one zone with no relocation, because the checks below are closed-form M/M/inf
    # expectations and relocation breaks them. A node leaving one zone and reappearing in
    # another is a second arrival, so with move_probability p the effective arrival rate into
    # a zone is lambda/(1-p), and the steady state is target_population/(1-p) - not the
    # target. Run against the three-zone default this gate reported 95.6 nodes against an
    # expected 22 and failed itself, which is the gate being wrong rather than the world.
    cfg = cfg.with_zones(n_zones=1, move_probability=0.0, trust_mode="shared")

    sim = Simulation(cfg, policy_name="mct")
    result = sim.run()

    # 1. Steady-state population. M/M/inf gives lambda/mu = target, plus the static RSU nodes.
    expected_pop = cfg.churn.target_population + cfg.churn.n_static_nodes
    pop_error = abs(result.mean_population - expected_pop) / expected_pop
    check(
        "steady-state population",
        pop_error < 0.15,
        f"mean {result.mean_population:.1f} vs expected {expected_pop} ({pop_error:.1%} off)",
    )

    # 2. Arrival count over the horizon should match lambda * T.
    expected_arrivals = cfg.churn.arrival_rate * cfg.horizon_s
    mobile_arrivals = result.arrivals - cfg.churn.n_static_nodes - cfg.churn.target_population
    arr_error = abs(mobile_arrivals - expected_arrivals) / expected_arrivals
    check(
        "arrival rate",
        arr_error < 0.25,
        f"{mobile_arrivals} arrivals vs expected {expected_arrivals:.0f} ({arr_error:.1%} off)",
    )

    # 3. Deadline misses should be non-trivial but not catastrophic on an honest population.
    #    A 40 ms safety-critical deadline against a churning fog pool is meant to be tight.
    sc = result.per_class[Criticality.SAFETY_CRITICAL]
    check(
        "safety-critical miss rate plausible",
        0.0 <= sc.deadline_miss_rate < 0.5,
        f"{sc.deadline_miss_rate:.1%} misses, p95 {sc.p95_response_s * 1000:.1f} ms",
    )

    # 4. Honest nodes are occasionally recorded undelivered: a node that queues past the
    #    give-up timeout looks identical to a drop from the requester's side. That is correct
    #    behaviour, and it is the honest-node false-positive source the dead band exists to
    #    bound — so this checks the rate rather than demanding zero.
    false_undelivered = sc.dropped / sc.settled if sc.settled else 0.0
    check(
        "honest-node false undelivered rate",
        false_undelivered < 0.01,
        f"{false_undelivered:.2%} ({sc.dropped} of {sc.settled}), plus {sc.orphaned} orphaned "
        f"by departure - these cost availability trust to nodes that did nothing wrong",
    )

    # 5. Ledger asymmetry: reads vastly outnumber writes, and writes settle in seconds.
    stats = result.ledger
    check(
        "ledger read/write asymmetry",
        stats.reads > stats.writes_submitted,
        f"{stats.reads} reads vs {stats.writes_submitted} writes "
        f"(mean commit delay {stats.mean_commit_delay_s:.2f} s)",
    )
    check(
        "writes settle off the critical path",
        stats.mean_commit_delay_s >= cfg.ledger.block_interval_s,
        f"mean {stats.mean_commit_delay_s:.2f} s, p95 {stats.p95_commit_delay_s:.2f} s "
        f"vs 40 ms deadline",
    )

    # 6. No receipt may ever be signed by its own subject.
    check(
        "no self-signed receipts",
        stats.rejected_receipts == 0,
        f"{stats.rejected_receipts} rejected by the co-signing rule",
    )

    print("Phase 1 gate - honest population, no attackers\n")
    print(format_table(CHECKS, [("check", "check", ""), ("status", "status", ""), ("detail", "detail", "")]))

    print("\nPer-class behaviour")
    rows = []
    for criticality in Criticality:
        m = result.per_class[criticality]
        rows.append(
            {
                "class": criticality.value,
                "assigned": m.assigned,
                "local": m.local_fallback,
                "miss": m.deadline_miss_rate,
                "mean_ms": m.mean_response_s * 1000,
                "p95_ms": m.p95_response_s * 1000,
            }
        )
    print(
        format_table(
            rows,
            [
                ("class", "class", ""),
                ("assigned", "assigned", "d"),
                ("local", "local", "d"),
                ("miss", "miss rate", ".1%"),
                ("mean_ms", "mean ms", ".1f"),
                ("p95_ms", "p95 ms", ".1f"),
            ],
        )
    )

    print(f"\nledger: time to visibility = {sim.ledgers[0].time_to_visibility:.2f} s "
          f"(write latency + block interval + cache refresh)")
    print(f"storage: {stats.storage_bytes / 1024:.1f} KiB over {cfg.horizon_s:.0f} s")

    failed = [c for c in CHECKS if c["status"] == "FAIL"]
    print(f"\n{len(CHECKS) - len(failed)}/{len(CHECKS)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
