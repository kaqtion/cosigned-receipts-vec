"""Phase 5: the cold start. How does a stranger earn its way into safety-critical work?

A node arrives with trust at the 0.50 prior against a 0.60 safety-critical floor, so it cannot
be given the class the project exists to protect. Three mechanisms are measured here, alone and
together, against the same seeds:

  * **evidence-weighted trust** - weight each dimension by how much it has actually been
    measured, so a dimension nobody has observed stops holding a third of the score;
  * **RSU-issued probes** - challenge tasks the RSU already knows the answer to, shaped exactly
    like real safety-critical work so a class-selective attacker cannot duck them;
  * **class-segmented evidence** - score each class from its own evidence, closing the leak
    that lets an attacker bank reputation on cheap traffic and spend it on critical traffic.

Lowering the floor to the prior is the fourth option and is deliberately *not* here: it admits
every stranger to safety-critical work on arrival, which is the vulnerability being defended
against. Admission should be earned. See D-27 and D-28.

Run:  python -u -m experiments.phase5_onramp
      python -u -m experiments.phase5_onramp --fresh      # held-out seeds
      python -u -m experiments.phase5_onramp --rates      # probe-rate sweep under segmentation
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Sequence

from verisched.config import SimConfig
from verisched.enums import Criticality
from verisched.env import Simulation
from verisched.report import format_table, write_csv

DEV_SEEDS = (11, 12, 13, 14, 15)
FRESH_SEEDS = (58231, 58237, 58243, 58249, 58271, 58273, 58279)
"""Never used while any of this was being developed (project rule: re-run every headline on
seeds that had no chance to shape it)."""

RATES = (1.5, 6.0, 15.0, 30.0)
HORIZON_S = 90.0
MAX_WORKERS = 6
RESULTS = Path(__file__).resolve().parent.parent / "results"

# label, probes, evidence-weighted, class-segmented
ARMS = (
    ("baseline", False, False, False),
    ("evidence-weighted", False, True, False),
    ("probes", True, False, False),
    ("class-segmented", False, False, True),
    ("probes + segmented", True, False, True),
    ("all three", True, True, True),
)

T_CRIT = {3: 4.303, 5: 2.776, 7: 2.447}
"""Two-sided t at 0.975. Paired intervals, never a count of signs (D-24)."""


def world_of(sim: Simulation) -> Dict:
    merged: Dict = {}
    for ledger in sim.ledgers:
        merged.update(getattr(ledger, "world", {}))
    return merged


def base(seed: int) -> SimConfig:
    cfg = replace(SimConfig(), horizon_s=HORIZON_S, seed=seed)
    return cfg.with_zones(n_zones=3, move_probability=0.5, trust_mode="shared")


def run_one(job) -> Dict:
    label, probes, weighted, segmented, seed, rate = job
    cfg = base(seed)
    cfg = cfg.with_probes(probes, rate_per_zone=rate) if probes else cfg.with_probes(False)
    cfg = cfg.with_evidence_weighted_trust(weighted).with_class_segmented_trust(segmented)

    sim = Simulation(cfg, policy_name="trust_threshold")
    result = sim.run()

    spec = cfg.tasks.classes[Criticality.SAFETY_CRITICAL]
    honest, malicious = [], []
    for node_id, state in world_of(sim).items():
        if state.evidence_count < 5:
            continue
        score = state.read(HORIZON_S, Criticality.SAFETY_CRITICAL).weighted(spec.trust_weights)
        (malicious if sim._was_malicious.get(node_id) else honest).append(score)

    sc = result.per_class[Criticality.SAFETY_CRITICAL]
    over = lambda xs: sum(1 for x in xs if x >= spec.trust_floor) / max(len(xs), 1)
    return {
        "arm": label, "seed": seed, "rate": rate,
        "honest_trust": statistics.fmean(honest) if honest else 0.0,
        "malicious_trust": statistics.fmean(malicious) if malicious else 0.0,
        "honest_over_floor": over(honest), "malicious_over_floor": over(malicious),
        "sc_miss": sc.deadline_miss_rate, "sc_exposure": result.safety_critical_exposure,
        "sc_onboard": sc.local_fallback_rate, "sc_p95_ms": sc.p95_response_s * 1000.0,
        "probe_load": result.probe_load_fraction, "probe_pass": result.probe_pass_rate,
    }


def mean_rows(rows: Sequence[Dict], key: str) -> List[Dict]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[key]].append(row)
    out = []
    for value, group in grouped.items():
        summary = {key: value}
        for field in group[0]:
            if field not in ("arm", "seed", "rate"):
                summary[field] = statistics.fmean(r[field] for r in group)
        summary["gap"] = summary["honest_trust"] - summary["malicious_trust"]
        out.append(summary)
    return out


def paired(a: Sequence[Dict], b: Sequence[Dict], field: str) -> tuple:
    """Mean paired difference b - a and its interval. An interval spanning zero means the two
    are not distinguishable - never a trend, never a count of which way the signs fell."""
    a = sorted(a, key=lambda r: r["seed"])
    b = sorted(b, key=lambda r: r["seed"])
    deltas = [y[field] - x[field] for x, y in zip(a, b)]
    mean = statistics.fmean(deltas)
    if len(deltas) < 2:
        return mean, 0.0, False
    half = T_CRIT.get(len(deltas), 2.447) * statistics.stdev(deltas) / len(deltas) ** 0.5
    return mean, half, (mean - half) * (mean + half) > 0


COLUMNS = [
    ("arm", "arm", ""),
    ("honest_trust", "honest T", ".3f"),
    ("malicious_trust", "malicious T", ".3f"),
    ("gap", "gap", ".3f"),
    ("honest_over_floor", "honest >= floor", ".1%"),
    ("malicious_over_floor", "malicious >= floor", ".1%"),
    ("sc_miss", "SC miss", ".1%"),
    ("sc_exposure", "SC exposure", ".2%"),
    ("sc_onboard", "on-board", ".1%"),
    ("probe_load", "probe load", ".1%"),
]


def arms(seeds: Sequence[int], label: str) -> None:
    jobs = [(*arm, seed, 1.5) for arm in ARMS for seed in seeds]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        rows = list(pool.map(run_one, jobs))

    print()
    print("=" * 112)
    print(f"  The cold start: three mechanisms, {label} ({len(seeds)} seeds, "
          f"trust-threshold policy, floor 0.60, prior 0.50)")
    print("=" * 112)
    order = {arm[0]: i for i, arm in enumerate(ARMS)}
    print(format_table(sorted(mean_rows(rows, "arm"), key=lambda r: order[r["arm"]]), COLUMNS))

    by_arm = defaultdict(list)
    for row in rows:
        by_arm[row["arm"]].append(row)

    print()
    print("Paired against baseline, same seeds. An interval containing zero is not a trend:")
    for arm, *_ in ARMS[1:]:
        print(f"  {arm}")
        for field, fmt in (("sc_miss", ".1%"), ("sc_exposure", ".2%"),
                           ("honest_over_floor", ".1%"), ("sc_p95_ms", ".1f")):
            mean, half, sig = paired(by_arm["baseline"], by_arm[arm], field)
            mark = "" if sig else "   (includes 0)"
            print(f"      {field:<20}{mean:+{fmt}}   [{mean - half:+{fmt}}, "
                  f"{mean + half:+{fmt}}]{mark}")
    write_csv(rows, RESULTS / f"phase5_onramp_{label.replace(' ', '_')}.csv")


def rate_sweep(seeds: Sequence[int]) -> None:
    """Segmentation is only affordable if probes can supply enough class-specific evidence.
    This is the experiment that decides whether it is affordable at all."""
    jobs = [("probes + segmented", True, True, True, seed, rate)
            for rate in RATES for seed in seeds]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        rows = list(pool.map(run_one, jobs))

    print()
    print("=" * 112)
    print(f"  Class segmentation is a deadlock without probes. How many does it take? "
          f"({len(seeds)} seeds)")
    print("=" * 112)
    summary = sorted(mean_rows(rows, "rate"), key=lambda r: r["rate"])
    print(format_table(summary, [("rate", "probes/s/zone", ".1f")] + COLUMNS[1:]))
    print()
    print("  Read the probe-load column as the price. Segmentation pays for itself on deadline")
    print("  misses somewhere past 6 probes/s/zone, and by 15 it is spending a quarter of all")
    print("  offload capacity on admission control. Note also that the honest and malicious")
    print("  score *means* converge and cross at the high rates even while outcomes improve -")
    print("  that is unexplained, and it is why this is not a default (D-28).")
    write_csv(rows, RESULTS / "phase5_rate_sweep.csv")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", action="store_true",
                        help="use held-out seeds instead of the development ones")
    parser.add_argument("--rates", action="store_true",
                        help="sweep the probe rate under class segmentation")
    args = parser.parse_args()

    seeds = FRESH_SEEDS if args.fresh else DEV_SEEDS
    if args.rates:
        rate_sweep(seeds[:3])
    else:
        arms(seeds, "held-out seeds" if args.fresh else "development seeds")
    return 0


if __name__ == "__main__":
    sys.exit(main())
