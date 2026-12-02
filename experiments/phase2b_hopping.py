"""Phase 2b: the zone-hopping attacker — the direct test of contribution #3 (D-22).

Phase 2a moved attackers randomly, which is not the threat a shared ledger defends against. The
threat is *adversarial* mobility: a node that defects until its trust falls below the floor
where it is, then drives to a zone that has never met it. That is whitewashing **without a new
identity**, so the operator anchor (D-05) does nothing about it — the identity never changes.
Under agent-local trust the destination starts it at the neutral prior. Under a shared ledger
its record is already waiting.

Run on **MCT plus the gates**, not trust-threshold: the latter drives exposure to ~0 and leaves
no headroom for a difference to appear in, which is what made Phase 2a's null hard to interpret
(D-21).

The prediction is explicit, and so is the failure condition: **the gap should widen with hop
fraction. If it does not widen here, contribution #3 is genuinely null.**

Run:  python -u -m experiments.phase2b_hopping
"""

from __future__ import annotations

import statistics
import sys
from dataclasses import replace
from pathlib import Path
from typing import Dict, List

from verisched.config import SimConfig
from verisched.env import Simulation
from verisched.plotting import line_chart
from verisched.report import format_table, run_seeds, write_csv
from verisched.zones import horizon_for_reencounter

SEEDS = (1, 2, 3, 4, 5, 6, 7)
HOP_FRACTIONS = (0.0, 0.25, 0.5, 1.0)
RESULTS = Path(__file__).resolve().parent.parent / "results"
FIGURES = Path(__file__).resolve().parent.parent / "figures"


def base_config() -> SimConfig:
    cfg = SimConfig()
    return replace(cfg, horizon_s=horizon_for_reencounter(cfg.churn.mean_dwell_s, visits=8.0))


def measure(cfg: SimConfig) -> Dict[str, float]:
    results = run_seeds(cfg, "mct", SEEDS)
    rows = [r.summary() for r in results]
    merged: Dict[str, float] = {}
    for key in rows[0]:
        values = [r[key] for r in rows if isinstance(r[key], (int, float)) and r[key] == r[key]]
        merged[key] = statistics.fmean(values) if values else float("nan")
    merged["_sd_exposure"] = statistics.pstdev([r["sc_exposure"] for r in rows])
    merged["_sd_miss"] = statistics.pstdev([r["sc_miss_rate"] for r in rows])
    # Isolation is censored: an attacker that is never caught contributes no sample, so the
    # count matters as much as the mean.
    merged["isolated"] = statistics.fmean([r.attackers_isolated for r in results])
    merged["escaped"] = statistics.fmean([r.attackers_escaped for r in results])
    return merged


COLUMNS = [
    ("hop_frac", "hop frac", ".0%"),
    ("trust", "trust", ""),
    ("hops", "hops", ".0f"),
    ("sc_exposure", "SC exposure", ".2%"),
    ("_sd_exposure", "+/-", ".4f"),
    ("sc_miss_rate", "SC miss", ".1%"),
    ("local_fallback", "local", ".1%"),
    ("mean_isolation_s", "isolate s", ".2f"),
    ("isolated", "n isolated", ".1f"),
    ("escaped", "escaped", ".1f"),
]


def main() -> int:
    base = base_config()
    print("=" * 118)
    print("Zone-hopping attacker: defect until burned, then move somewhere with no local history")
    print("Base policy MCT + trust gate (headroom), 3 zones, horizon scaled to dwell,")
    print(f"{len(SEEDS)} seeds, detector off.")
    print("=" * 118)

    rows = []
    for hop_frac in HOP_FRACTIONS:
        attack = replace(base.attack, zone_hopping_fraction=hop_frac)
        for mode in ("shared", "local"):
            cfg = replace(base, attack=attack).with_zones(
                n_zones=3, move_probability=0.5, trust_mode=mode)
            rows.append({"hop_frac": hop_frac, "trust": mode, **measure(cfg)})
    print(format_table(rows, COLUMNS))

    print()
    print("  gap (agent-local minus shared) against hop fraction:")
    exposure_gaps, miss_gaps = [], []
    for hop_frac in HOP_FRACTIONS:
        shared = next(r for r in rows if r["trust"] == "shared" and r["hop_frac"] == hop_frac)
        local = next(r for r in rows if r["trust"] == "local" and r["hop_frac"] == hop_frac)
        eg = local["sc_exposure"] - shared["sc_exposure"]
        mg = local["sc_miss_rate"] - shared["sc_miss_rate"]
        exposure_gaps.append(eg)
        miss_gaps.append(mg)
        print(f"    hop {hop_frac:.0%}  exposure gap {eg:+.2%}  (sd shared {shared['_sd_exposure']:.4f}, "
              f"local {local['_sd_exposure']:.4f})   miss gap {mg:+.1%}")

    widened = exposure_gaps[-1] - exposure_gaps[0]
    print()
    if widened > 0.005:
        print(f"  The exposure gap widens by {widened:+.2%} from no hopping to all hopping.")
        print("  Adversarial mobility is what portable reputation defends against, and random")
        print("  mobility (Phase 2a) did not test it. Contribution #3 has its experiment.")
    else:
        print(f"  The exposure gap does NOT widen ({widened:+.2%}) even under adversarial")
        print("  mobility, which was the strongest remaining case for it. On this evidence")
        print("  contribution #3 is null as a performance claim, and the ledger should be")
        print("  reframed as an accountability layer rather than re-cut against a fifth axis.")

    print()
    print("  Read the miss-rate column beside the exposure column, not instead of it. A shared")
    print("  ledger keeps burned nodes burned everywhere, which shrinks the eligible pool and")
    print("  pushes work on-board; agent-local trust keeps re-admitting them, which is worse")
    print("  for safety and better for deadlines. The comparison that matters is at matched")
    print("  exposure (D-17), not either column alone.")

    line_chart(
        list(HOP_FRACTIONS),
        {
            "shared ledger": [r["sc_exposure"] for r in rows if r["trust"] == "shared"],
            "agent-local trust": [r["sc_exposure"] for r in rows if r["trust"] == "local"],
        },
        errors={
            "shared ledger": [r["_sd_exposure"] for r in rows if r["trust"] == "shared"],
            "agent-local trust": [r["_sd_exposure"] for r in rows if r["trust"] == "local"],
        },
        title="Does portable reputation stop a zone-hopping attacker?",
        subtitle="Attackers that relocate once burned. MCT + trust gate, 3 zones, "
                 f"{len(SEEDS)} seeds.",
        x_label="fraction of attackers that relocate when burned",
        y_label="safety-critical tasks on malicious nodes",
        path=FIGURES / "zone_hopping.png",
    )

    write_csv(rows, RESULTS / "phase2b_hopping.csv")
    print(f"\nfigure: {FIGURES / 'zone_hopping.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
