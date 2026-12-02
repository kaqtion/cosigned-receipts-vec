"""Phase 2c: trade-off curves for shared versus agent-local trust, with significance (D-23).

Phases 2a and 2b compared the arms at a single operating point that turned out to be broken:
prior 0.50 against a 0.60 floor left **99.6% of safety-critical tasks with no eligible
candidate at all**, so the class was never offloaded and the miss rate being compared was the
on-board unit missing its own deadline.

This version fixes three things about how the comparison is made:

  * **Curves, not points.** The floor is swept, which moves exposure and miss together.
  * **Paired confidence intervals.** Both arms run the same seeds against the same streams
    (D-15), so the difference is paired and seed variance cancels. A sign that repeats across
    seeds is not evidence; an interval excluding zero is. Counting signs was how the first
    version of this analysis overstated its case.
  * **A seed set never used while debugging.** This result flipped twice after analysis fixes
    on seeds 1-7, so it is re-run on fresh seeds and both are reported. If the two disagree,
    the earlier ones were fitted to.

Effect size is reported against hop fraction, because the claim is not merely that shared trust
helps but that it helps *in proportion to adversarial mobility*.

Run:  python -u -m experiments.phase2c_tradeoff
"""

from __future__ import annotations

import statistics
import sys
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Sequence

from verisched.config import SimConfig
from verisched.plotting import tradeoff_chart
from verisched.report import format_table, paired_ci, run_seeds, write_csv
from verisched.zones import horizon_for_reencounter

DEBUG_SEEDS = (1, 2, 3, 4, 5, 6, 7)
FRESH_SEEDS = (8017, 8023, 8039, 8053, 8069, 8081, 8093)
"""Never used during development. Chosen before looking at any result from them."""

FLOORS = (0.45, 0.50, 0.53, 0.56, 0.60, 0.65)
HOP_FRACTIONS = (0.0, 0.25, 0.5, 1.0)
PLAUSIBLE_MISS = 0.20
POLICY = "trust_threshold"
RESULTS = Path(__file__).resolve().parent.parent / "results"
FIGURES = Path(__file__).resolve().parent.parent / "figures"


def base_config() -> SimConfig:
    cfg = SimConfig()
    return replace(cfg, horizon_s=horizon_for_reencounter(cfg.churn.mean_dwell_s, visits=8.0))


def arm(base: SimConfig, hop_frac: float, floor: float, mode: str,
        seeds: Sequence[int]) -> List[Dict[str, float]]:
    cfg = (replace(base, attack=replace(base.attack, zone_hopping_fraction=hop_frac))
           .with_sc_floor(floor)
           .with_zones(n_zones=3, move_probability=0.5, trust_mode=mode))
    return [r.summary() for r in run_seeds(cfg, POLICY, seeds)]


def compare(base: SimConfig, seeds: Sequence[int], label: str) -> List[Dict]:
    rows: List[Dict] = []
    for hop_frac in HOP_FRACTIONS:
        for floor in FLOORS:
            shared = arm(base, hop_frac, floor, "shared", seeds)
            local = arm(base, hop_frac, floor, "local", seeds)
            exposure = paired_ci([r["sc_exposure"] for r in local],
                                 [r["sc_exposure"] for r in shared])
            miss = paired_ci([r["sc_miss_rate"] for r in local],
                             [r["sc_miss_rate"] for r in shared])
            rows.append({
                "seeds": label, "hop_frac": hop_frac, "floor": floor,
                "shared_exp": statistics.fmean(r["sc_exposure"] for r in shared),
                "local_exp": statistics.fmean(r["sc_exposure"] for r in local),
                "shared_miss": statistics.fmean(r["sc_miss_rate"] for r in shared),
                "local_miss": statistics.fmean(r["sc_miss_rate"] for r in local),
                "exp_diff": exposure["mean"], "exp_lo": exposure["lo"], "exp_hi": exposure["hi"],
                "exp_sig": exposure["significant"],
                "miss_diff": miss["mean"], "miss_lo": miss["lo"], "miss_hi": miss["hi"],
                "miss_sig": miss["significant"],
                "usable": min(statistics.fmean(r["sc_miss_rate"] for r in shared),
                              statistics.fmean(r["sc_miss_rate"] for r in local)) < PLAUSIBLE_MISS,
            })
    return rows


def report(rows: List[Dict], label: str) -> None:
    print("=" * 124)
    print(f"Seed set: {label}.  Paired 95% CI on (agent-local - shared); positive means shared "
          f"is better.")
    print("=" * 124)
    for hop_frac in HOP_FRACTIONS:
        subset = [r for r in rows if r["hop_frac"] == hop_frac]
        print(f"\n  hopping attackers {hop_frac:.0%}")
        print(format_table(subset, [
            ("floor", "floor", ".2f"),
            ("shared_exp", "shared exp", ".2%"),
            ("local_exp", "local exp", ".2%"),
            ("exp_diff", "exp diff", "+.2%"),
            ("exp_lo", "CI lo", "+.2%"),
            ("exp_hi", "CI hi", "+.2%"),
            ("exp_sig", "sig", ""),
            ("shared_miss", "shared miss", ".1%"),
            ("miss_diff", "miss diff", "+.1%"),
            ("miss_sig", "sig", ""),
            ("usable", "usable", ""),
        ]))
        sig_exp = [r for r in subset if r["exp_sig"] and r["usable"] and r["exp_diff"] > 0]
        sig_miss = [r for r in subset if r["miss_sig"] and r["usable"] and r["miss_diff"] > 0]
        print(f"    floors with a significant exposure gap favouring shared: "
              f"{[f'{r['floor']:.2f}' for r in sig_exp] or 'none'}")
        print(f"    floors with a significant miss gap favouring shared:     "
              f"{[f'{r['floor']:.2f}' for r in sig_miss] or 'none'}")


def effect_size_by_hop(rows: List[Dict], label: str) -> None:
    print()
    print("-" * 124)
    print(f"Effect size against adversarial mobility ({label}), averaged over usable floors")
    print("-" * 124)
    for hop_frac in HOP_FRACTIONS:
        subset = [r for r in rows if r["hop_frac"] == hop_frac and r["usable"]]
        if not subset:
            continue
        exp_gap = statistics.fmean(r["exp_diff"] for r in subset)
        miss_gap = statistics.fmean(r["miss_diff"] for r in subset)
        n_sig = sum(1 for r in subset if r["exp_sig"] and r["exp_diff"] > 0)
        print(f"  hop {hop_frac:4.0%}  mean exposure gap {exp_gap:+.2%}  "
              f"mean miss gap {miss_gap:+.1%}  significant exposure floors {n_sig}/{len(subset)}")


def main() -> int:
    base = base_config()
    all_rows: List[Dict] = []
    for seeds, label in ((DEBUG_SEEDS, "debug 1-7"), (FRESH_SEEDS, "fresh 8017-8093")):
        rows = compare(base, seeds, label)
        report(rows, label)
        effect_size_by_hop(rows, label)
        all_rows += rows
        print()

    panels = []
    for hop_frac in (0.0, 1.0):
        series = {}
        for key, name in (("shared", "shared ledger"), ("local", "agent-local trust")):
            series[name] = [
                (r[f"{key}_miss"], r[f"{key}_exp"], f"{r['floor']:.2f}")
                for r in all_rows
                if r["hop_frac"] == hop_frac and r["seeds"] == "fresh 8017-8093"
            ]
        panels.append((f"{hop_frac:.0%} of attackers relocate when burned", series))
    tradeoff_chart(
        panels,
        title="Trade-off curves: does portable reputation dominate?",
        subtitle="Each point is a safety-critical trust floor (labelled). Lower and further "
                 "left is better. Fresh seeds, trust-threshold policy.",
        x_label="safety-critical deadline miss rate",
        y_label="safety-critical tasks on malicious nodes",
        annotate="prior = 0.50; floors at or below it admit every stranger",
        path=FIGURES / "trust_tradeoff_curves.png",
    )

    write_csv(all_rows, RESULTS / "phase2c_tradeoff.csv")
    print(f"figure: {FIGURES / 'trust_tradeoff_curves.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
