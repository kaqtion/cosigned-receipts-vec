"""Presentation figures, drawn from recorded results (no simulation is run here).

  fig1_headline.png   the learned scheduler against the hand-written rules, both lie levels
  fig2_ablations.png  what each component of the proposed system is worth, with 95% intervals
  fig3_ledger.png     what a faster ledger does (D-38)
  fig4_final.png      the final evaluation on real traffic, steady state (D-46)

Figures 1 and 2 read `results/phase7_brief_ablations_full.jsonl` (the D-34 run). Figure 3 uses the
held-out means recorded in D-38, because that run printed a table rather than saving rows.

Run:  python -m experiments.make_figures
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "results" / "phase7_brief_ablations_full.jsonl"
FINAL = ROOT / "results" / "phase14_steady.jsonl"
OUT = ROOT / "docs" / "presentation" / "figures"

# Reference palette, validated (scripts/validate_palette.js): blue then orange; grey for context.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
GREY = "#b9b7b0"
T_CRIT = {3: 4.303, 5: 2.776, 7: 2.447}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "font.size": 13,
    "axes.titlesize": 15, "axes.titleweight": "bold", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
})


def load() -> List[Dict]:
    if not DATA.exists():
        sys.exit(f"missing {DATA} - run experiments.phase7_brief_ablations --tag full first")
    return [json.loads(line) for line in DATA.open()]


def per_seed(rows: List[Dict], label: str, level: float, key: str) -> Dict[int, float]:
    by: Dict[int, List[float]] = {}
    for r in rows:
        if r["row"] == label and r["dishonesty"] == level:
            by.setdefault(r["eval_seed"], []).append(r[key])
    return {s: statistics.fmean(v) for s, v in by.items()}


def mean_ci(values: List[float]) -> tuple:
    m = statistics.fmean(values)
    h = T_CRIT.get(len(values), 2.447) * statistics.stdev(values) / len(values) ** 0.5
    return m, h


def paired(rows, ref, other, level, key) -> tuple:
    a, b = per_seed(rows, ref, level, key), per_seed(rows, other, level, key)
    return mean_ci([b[s] - a[s] for s in sorted(a)])


def fig1(rows: List[Dict]) -> None:
    order = [("1 round robin", "Round\nrobin"), ("2 minimum completion time", "Fastest\nclaim"),
             ("3 mobility-aware", "Mobility-\naware"), ("3b trust-threshold", "Trust\nthreshold"),
             ("8 GNN-MAPPO, multidim trust", "GAT +\nMAPPO")]
    fig, axes = plt.subplots(2, 2, figsize=(16, 9))
    for col, (level, title) in enumerate(((1.0, "Obvious lies (dishonesty 1.0)"),
                                          (0.3, "Subtle lies (dishonesty 0.3)"))):
        for row, (key, ylabel) in enumerate((("sc_exposure", "Urgent tasks sent to attackers"),
                                             ("sc_miss", "Urgent deadlines missed"))):
            ax = axes[row][col]
            xs, ms, hs, colors = [], [], [], []
            for i, (label, short) in enumerate(order):
                m, h = mean_ci(list(per_seed(rows, label, level, key).values()))
                xs.append(short)
                ms.append(m * 100)
                hs.append(h * 100)
                colors.append(BLUE if label.startswith("8") else GREY)
            ax.bar(xs, ms, color=colors, width=0.62, edgecolor=SURFACE, linewidth=2)
            ax.errorbar(xs, ms, yerr=hs, fmt="none", ecolor=INK_2, elinewidth=1.4, capsize=5)
            for i, (label, _) in enumerate(order):
                if label.startswith(("3b", "8")):
                    ax.annotate(f"{ms[i]:.1f}%", (i, ms[i] + hs[i]), textcoords="offset points",
                                xytext=(0, 5), ha="center", fontsize=13, fontweight="bold",
                                color=INK)
            ax.set_ylabel(f"{ylabel} (%)")
            ax.set_ylim(0, max(m + h for m, h in zip(ms, hs)) * 1.18 + 0.5)
            ax.grid(axis="x", visible=False)
            if row == 0:
                ax.set_title(title)
    fig.suptitle("The learned scheduler (blue) against the hand-written rules",
                 fontsize=18, fontweight="bold", x=0.02, ha="left")
    fig.text(0.02, 0.005, "Mean over 5 unseen evaluation seeds (learned: also over 3 training "
             "seeds). Error bars: 95% confidence interval.", color=INK_2, fontsize=11)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    fig.savefig(OUT / "fig1_headline.png", dpi=110)
    plt.close(fig)


def fig2(rows: List[Dict]) -> None:
    ref = "8 GNN-MAPPO, multidim trust"
    rows_to_show = [("5 MAPPO without GNN", "No graph network (MLP)"),
                    ("7 GNN-MAPPO, scalar trust", "One trust number, not four"),
                    ("6a no trust in network", "No trust inside the network"),
                    ("6b no trust anywhere", "No trust at all (no gate)"),
                    ("8m 8 without migration", "No migration / transfer")]
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharey=True)
    for ax, (key, title) in zip(axes, (("sc_exposure", "Change in urgent tasks sent to attackers"),
                                        ("sc_miss", "Change in urgent deadlines missed"))):
        for j, (level, color, name) in enumerate(((1.0, BLUE, "obvious lies"),
                                                  (0.3, ORANGE, "subtle lies"))):
            for i, (label, _) in enumerate(rows_to_show):
                m, h = paired(rows, ref, label, level, key)
                y = i + (0.15 if j == 0 else -0.15)
                ax.plot([100 * (m - h), 100 * (m + h)], [y, y], color=color, linewidth=2.2,
                        solid_capstyle="round")
                ax.plot(100 * m, y, "o", color=color, markersize=9, markeredgecolor=SURFACE,
                        markeredgewidth=2, label=name if i == 0 else None)
        ax.axvline(0, color=INK_2, linewidth=1.2)
        ax.set_title(title)
        ax.set_xlabel("percentage points vs the full system  (left of 0 = removing it helped)",
                      fontsize=11)
        ax.set_yticks(range(len(rows_to_show)))
        ax.set_yticklabels([name for _, name in rows_to_show])
        ax.grid(axis="y", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, fontsize=13,
               bbox_to_anchor=(0.99, 0.975))
    fig.suptitle("What each component is worth: a bar crossing 0 means no measurable effect",
                 fontsize=18, fontweight="bold", x=0.02, ha="left")
    fig.text(0.02, 0.01, "Paired on 5 unseen evaluation seeds; 95% confidence intervals. "
             "The no-trust result is explained in D-34/D-37 (on-car fallback and an easily "
             "recognised lie), not evidence that trust is unnecessary.", color=INK_2, fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(OUT / "fig2_ablations.png", dpi=110)
    plt.close(fig)


def fig3() -> None:
    # Held-out means recorded in D-38 (7 seeds). Visibility lag in seconds.
    lag = [5.01, 2.51, 1.26, 0.61]
    ai_miss = [9.9, 6.2, 4.1, 3.1]
    rule_subtle_exposure = [14.87, 16.40, 17.38, 17.51]
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    for ax, ys, title, ylabel, color in (
            (axes[0], ai_miss, "GAT + MAPPO: urgent deadlines missed", "missed (%)", BLUE),
            (axes[1], rule_subtle_exposure, "Rule vs subtle liars: urgent tasks to attackers",
             "sent to attackers (%)", ORANGE)):
        ax.plot(lag, ys, color=color, linewidth=2.2, marker="o", markersize=9,
                markeredgecolor=SURFACE, markeredgewidth=2)
        for x, y in zip(lag, ys):
            ax.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(0, 10),
                        ha="center", color=INK, fontsize=12)
        ax.set_xlim(5.4, 0.3)
        ax.set_ylim(0, max(ys) * 1.25)
        ax.set_xlabel("time for new evidence to reach the scheduler (s)  ->  faster")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.axvline(1.26, color=GRID, linewidth=6, zorder=0)
    fig.suptitle("A faster ledger halves the AI's misses - and lets careful attackers in sooner",
                 fontsize=18, fontweight="bold", x=0.02, ha="left")
    fig.text(0.02, 0.01, "7 unseen seeds. Shaded line: 1.26 s (Fabric 0.5 s block). Current "
             "default is 5.01 s (Fabric's 2 s default).", color=INK_2, fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(OUT / "fig3_ledger.png", dpi=110)
    plt.close(fig)


def fig4() -> None:
    if not FINAL.exists():
        return
    rows = [json.loads(line) for line in FINAL.open()]
    attacks = ("obvious", "subtle", "camouflaged", "careful")
    series = (("3b trust-threshold", "Best rule", GREY), ("8 GAT+MAPPO", "AI with trust", BLUE),
              ("6b no trust anywhere", "AI without trust", ORANGE))

    def seed_means(row, attack, key):
        by: Dict[int, List[float]] = {}
        for r in rows:
            if r["row"] == row and r["attack"] == attack:
                by.setdefault(r["seed"], []).append(r["steady_" + key])
        return [statistics.fmean(v) for v in by.values()]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    width = 0.26
    for ax, (key, title) in zip(axes, (("sc_exposure", "Urgent jobs sent to attackers (%)"),
                                        ("sc_miss", "Urgent deadlines missed (%)"))):
        for j, (row, name, color) in enumerate(series):
            ms, hs = [], []
            for a in attacks:
                m, h = mean_ci(seed_means(row, a, key))
                ms.append(100 * m)
                hs.append(100 * h)
            xs = [i + (j - 1) * width for i in range(len(attacks))]
            ax.bar(xs, ms, width=width - 0.02, color=color, label=name, edgecolor=SURFACE, linewidth=2)
            ax.errorbar(xs, ms, yerr=hs, fmt="none", ecolor=INK_2, elinewidth=1.2, capsize=4)
        ax.set_xticks(range(len(attacks)))
        ax.set_xticklabels([a.capitalize() for a in attacks])
        ax.set_title(title)
        ax.set_ylim(bottom=0)
        ax.grid(axis="x", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", ncol=3, frameon=False, fontsize=13,
               bbox_to_anchor=(0.015, 0.915))
    fig.suptitle("Final evaluation on real traffic, steady state: the AI is safer, and trust pays",
                 fontsize=18, fontweight="bold", x=0.02, ha="left")
    fig.text(0.02, 0.01, "Held-out LuST traffic (08:00-08:30), 300 s runs, jobs after the first 60 s; 5 seeds, "
             "learned rows averaged over 3 training seeds. Error bars: 95% interval over seeds.",
             color=INK_2, fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.86))
    fig.savefig(OUT / "fig4_final.png", dpi=110)
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load()
    fig1(rows)
    fig2(rows)
    fig3()
    fig4()
    for f in sorted(OUT.glob("*.png")):
        print("wrote", f.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
