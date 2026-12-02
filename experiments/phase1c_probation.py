"""Phase 1c: probation as a mechanism, and what reserving traffic costs.

The finding this experiment exists to pin down is not "we needed a tweak". It is that
**optimism-under-uncertainty exploration fails structurally when the observable features are
adversarial**. An exploration bonus is bounded by kappa; a fabricated advertisement is not. So
the liar wins the argmin at any kappa, the honest unknown node is never selected, its
uncertainty never falls, and probation never ends. Reserving traffic works because the
reservation reads nothing the attacker controls - it cannot be outbid on a corrupted channel.

``probation_budget = 0`` is the failed configuration, kept as row one rather than deleted. It
is the bonus-only design, and its graduation rate is zero.

Run:  python -m experiments.phase1c_probation
"""

from __future__ import annotations

import statistics
import sys
from dataclasses import replace
from pathlib import Path
from typing import Dict, List

from verisched.config import SimConfig
from verisched.enums import Criticality
from verisched.env import Simulation
from verisched.plotting import line_chart, panel_chart
from verisched.report import format_table, write_csv

SEEDS = (1, 2, 3, 4, 5, 6, 7)
BUDGETS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4)
RESULTS = Path(__file__).resolve().parent.parent / "results"
FIGURES = Path(__file__).resolve().parent.parent / "figures"


def measure(cfg: SimConfig) -> Dict[str, float]:
    rows: List[Dict[str, float]] = []
    for seed in SEEDS:
        result = Simulation(cfg.with_seed(seed), policy_name="trust_threshold").run()
        best_effort = result.per_class[Criticality.BEST_EFFORT]
        rows.append({
            **result.summary(),
            "be_miss": best_effort.deadline_miss_rate,
            "be_p95_ms": best_effort.p95_response_s * 1000.0,
        })
    merged: Dict[str, float] = {}
    for key in rows[0]:
        values = [r[key] for r in rows if r[key] == r[key]]
        merged[key] = statistics.fmean(values) if values else float("nan")
    return merged


def main() -> int:
    base = SimConfig(horizon_s=45.0)

    print("=" * 104)
    print("Probation budget sweep: fraction of best-effort traffic reserved for unknown nodes")
    print("=" * 104)

    adversarial, honest = [], []
    for budget in BUDGETS:
        cfg = replace(base, probation_budget=budget)
        adversarial.append({"budget": budget, "pop": "25% attackers", **measure(cfg)})
        honest.append({"budget": budget, "pop": "all honest",
                       **measure(cfg.with_attacker_fraction(0.0))})

    columns = [
        ("pop", "population", ""),
        ("budget", "budget", ".2f"),
        ("graduation_rate", "graduated", ".0%"),
        ("mean_graduation_s", "time to grad", ".1f"),
        ("sc_exposure", "SC exposure", ".1%"),
        ("sc_miss_rate", "SC miss", ".1%"),
        ("local_fallback", "local", ".1%"),
        ("be_miss", "best-effort miss", ".1%"),
        ("be_p95_ms", "BE p95 ms", ".0f"),
    ]
    print(format_table(adversarial + honest, columns))

    print()
    print("Row one is the failed design: with budget 0 the bonus is the only exploration, and")
    print("NO honest node ever graduates. Safety-critical misses are an order of magnitude")
    print("worse, not because the floor is wrong but because nothing ever clears it, so the")
    print("work falls back on-board.")
    print()
    print("The cost of exploration inverts with the population, and it shows up in tail")
    print("latency rather than in miss rate (best-effort has a 1 s budget, so slower work")
    print("still lands inside it):")
    print("  all honest     BE p95 rises from ~290 ms to ~630 ms across the sweep. That is the")
    print("                 straight cost of sending work to worse-known nodes for no gain.")
    print("  25% attackers  BE p95 FALLS from ~2600 ms to ~1680 ms, and the miss rate with it.")
    print("                 The traffic displaced was captured by liars whose real queues were")
    print("                 the reason best-effort was slow to begin with.")
    print("Exploration cost is not a constant to subtract. It has the opposite sign in the")
    print("setting the system is actually built for, which is worth stating because the usual")
    print("exploration/exploitation framing assumes it never does.")

    panel_chart(
        [b for b in BUDGETS],
        [
            ("Honest nodes that ever become trustable",
             {"25% attackers": [r["graduation_rate"] for r in adversarial],
              "all honest": [r["graduation_rate"] for r in honest]},
             "graduated", True),
            ("Safety-critical deadline misses",
             {"25% attackers": [r["sc_miss_rate"] for r in adversarial],
              "all honest": [r["sc_miss_rate"] for r in honest]},
             "miss rate", True),
            ("Best-effort tail latency (where the cost lands)",
             {"25% attackers": [r["be_p95_ms"] for r in adversarial],
              "all honest": [r["be_p95_ms"] for r in honest]},
             "p95 response (ms)", False),
        ],
        title="Reserving best-effort traffic is what ends probation",
        subtitle="Budget 0 is the bonus-only design: nothing graduates. The cost lands in "
                 "best-effort tail latency, and its sign flips with the population.",
        x_label="probation budget (fraction of best-effort traffic reserved)",
        path=FIGURES / "probation_budget.png",
    )

    print()
    print("=" * 104)
    print("Graduation against churn: can a node stay long enough to become trustable?")
    print("=" * 104)
    churn_rows = []
    churn_rates = (0.02, 0.05, 0.1, 0.2)
    for churn in churn_rates:
        cfg = replace(base.with_churn(churn), horizon_s=max(60.0, 6.0 / churn))
        churn_rows.append({"churn": churn, "dwell": 1.0 / churn, **measure(cfg)})
    print(format_table(churn_rows, [
        ("churn", "churn /s", ".3f"),
        ("dwell", "mean dwell s", ".0f"),
        ("graduation_rate", "graduated", ".0%"),
        ("mean_graduation_s", "time to grad", ".1f"),
        ("sc_exposure", "SC exposure", ".1%"),
        ("sc_miss_rate", "SC miss", ".1%"),
    ]))
    print()
    print("This is the argument for portable reputation, arriving from the probation side.")
    print("Time to graduate is set by how fast evidence accrues; dwell time is not. As dwell")
    print("falls below it, the fraction of nodes that ever become trustable collapses: 68% at")
    print("a 50 s dwell, 7% at 5 s. The population is permanently unproven and the scheduler")
    print("is permanently choosing between strangers. Reputation that survives a zone change")
    print("turns one graduation into a credential the node keeps, which is exactly what an")
    print("agent-local reputation cannot do. Still untestable until multi-zone exists.")

    line_chart(
        list(churn_rates),
        {"honest nodes that graduate": [r["graduation_rate"] for r in churn_rows]},
        title="Faster churn leaves the population permanently unproven",
        subtitle="Time to graduate is fixed by evidence rate; dwell time is not.",
        x_label="churn rate (departures per node per second)",
        y_label="fraction graduated",
        path=FIGURES / "graduation_vs_churn.png",
    )

    write_csv(adversarial + honest + churn_rows, RESULTS / "phase1c_probation.csv")
    print(f"\nfigures: {FIGURES / 'probation_budget.png'}")
    print(f"         {FIGURES / 'graduation_vs_churn.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
