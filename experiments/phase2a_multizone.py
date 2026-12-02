"""Phase 2a: does ledger-shared trust actually beat agent-local trust? (D-20)

This is the experiment for contribution #3, and the only one that justifies the blockchain.
It did not exist before: in a single-zone system the two arms are identical by definition, and
even with several zones they stay identical while departure means deletion, because a node that
never reappears anywhere has no history to port.

The two arms differ by one substitution and nothing else - whether the zones hold the same
ledger object or one each. Same trust update, same floor, same policies, same attackers.

The primary axis is the **achieved re-encounter fraction**: the share of candidates a zone is
choosing between that have served somewhere else. That is the quantity the ledger is supposed
to monetise. It is measured per run and reported, never inferred from `move_probability`.
Churn rate is secondary.

The honest failure mode is stated up front: **if the gap does not widen with re-encounter, the
ledger is not earning its cost and the write-up has to say so.**

Run:  python -m experiments.phase2a_multizone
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
from verisched.report import format_table, write_csv
from verisched.zones import horizon_for_reencounter

SEEDS = (1, 2, 3, 4, 5, 6, 7)
RESULTS = Path(__file__).resolve().parent.parent / "results"
FIGURES = Path(__file__).resolve().parent.parent / "figures"


def base_config(churn_rate: float = 0.05) -> SimConfig:
    cfg = SimConfig().with_churn(churn_rate)
    # Horizon from dwell time and geometry, not a fixed 45 s: a node has to complete a dwell,
    # move, and be chosen again before it counts as a re-encounter.
    return replace(cfg, horizon_s=horizon_for_reencounter(cfg.churn.mean_dwell_s, visits=8.0))


def measure(cfg: SimConfig) -> Dict[str, float]:
    rows: List[Dict[str, float]] = []
    for seed in SEEDS:
        rows.append(Simulation(cfg.with_seed(seed), policy_name="trust_threshold").run().summary())
    merged: Dict[str, float] = {}
    for key in rows[0]:
        values = [r[key] for r in rows if isinstance(r[key], (int, float)) and r[key] == r[key]]
        merged[key] = statistics.fmean(values) if values else float("nan")
    merged["_sd_exposure"] = statistics.pstdev([r["sc_exposure"] for r in rows])
    return merged


COLUMNS = [
    ("trust", "trust", ""),
    ("move_p", "move p", ".2f"),
    ("reencounter", "achieved re-enc", ".1%"),
    ("sc_exposure", "SC exposure", ".1%"),
    ("_sd_exposure", "+/-", ".3f"),
    ("sc_miss_rate", "SC miss", ".1%"),
    ("local_fallback", "local", ".1%"),
    ("graduation_rate", "graduated", ".0%"),
    ("mean_isolation_s", "isolate s", ".2f"),
    ("handoffs", "handoffs", ".0f"),
]


def main() -> int:
    print("=" * 118)
    print("Primary axis: achieved re-encounter fraction (3 zones, horizon scaled to dwell)")
    print("Shared trust = every zone reads one ledger. Agent-local = a private store per zone,")
    print("fed only by the tasks that zone scheduled. One substitution, nothing else differs.")
    print("=" * 118)

    move_probs = (0.0, 0.25, 0.5, 0.75, 0.9)
    rows = []
    for move_p in move_probs:
        for mode in ("shared", "local"):
            cfg = base_config().with_zones(n_zones=3, move_probability=move_p, trust_mode=mode)
            rows.append({"trust": mode, "move_p": move_p, **measure(cfg)})
    print(format_table(rows, COLUMNS))

    print()
    print("  gap (agent-local exposure minus shared) against achieved re-encounter:")
    gaps, achieved = [], []
    for move_p in move_probs:
        shared = next(r for r in rows if r["trust"] == "shared" and r["move_p"] == move_p)
        local = next(r for r in rows if r["trust"] == "local" and r["move_p"] == move_p)
        gap = local["sc_exposure"] - shared["sc_exposure"]
        miss_gap = local["sc_miss_rate"] - shared["sc_miss_rate"]
        gaps.append(gap)
        achieved.append(shared["reencounter"])
        print(f"    move_p {move_p:.2f}  achieved re-enc {shared['reencounter']:5.1%}  "
              f"exposure gap {gap:+.1%}  miss gap {miss_gap:+.1%}")
    widened = gaps[-1] - gaps[0]
    print()
    if widened > 0.02:
        print(f"  The gap widens by {widened:+.1%} across the axis: shared trust earns more as")
        print("  more of the population is made of nodes seen elsewhere. That is contribution #3.")
    else:
        print(f"  The gap does NOT widen ({widened:+.1%}). On this evidence the ledger is not")
        print("  earning its cost, and the write-up has to say so rather than reaching for a")
        print("  different axis until one cooperates.")

    print()
    print("=" * 118)
    print("Secondary axis: churn rate (move probability fixed at 0.75)")
    print("=" * 118)
    churn_rows = []
    for churn in (0.02, 0.05, 0.1, 0.2):
        for mode in ("shared", "local"):
            cfg = base_config(churn).with_zones(n_zones=3, move_probability=0.75, trust_mode=mode)
            churn_rows.append({"trust": mode, "churn": churn, "dwell": 1.0 / churn,
                               "move_p": 0.75, **measure(cfg)})
    print(format_table(churn_rows, [("trust", "trust", ""), ("churn", "churn /s", ".3f"),
                                    ("dwell", "dwell s", ".0f")] + COLUMNS[2:]))

    line_chart(
        achieved,
        {
            "shared ledger": [r["sc_exposure"] for r in rows if r["trust"] == "shared"],
            "agent-local trust": [r["sc_exposure"] for r in rows if r["trust"] == "local"],
        },
        errors={
            "shared ledger": [r["_sd_exposure"] for r in rows if r["trust"] == "shared"],
            "agent-local trust": [r["_sd_exposure"] for r in rows if r["trust"] == "local"],
        },
        title="Does portable reputation earn its cost?",
        subtitle="Safety-critical tasks on malicious nodes, against the measured share of "
                 f"candidates that have served elsewhere. {len(SEEDS)} seeds.",
        x_label="achieved re-encounter fraction (share of candidates with history elsewhere)",
        y_label="safety-critical tasks on malicious nodes",
        path=FIGURES / "shared_vs_local_trust.png",
    )

    write_csv(rows + churn_rows, RESULTS / "phase2a_multizone.csv")
    print(f"\nfigure: {FIGURES / 'shared_vs_local_trust.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
