"""Figure helpers.

One place for the chart conventions so every figure in the project reads the same way:
validated categorical hues, recessive chrome, a legend plus direct end-labels so identity is
never carried by colour alone, and no second y-axis ever.

Palette slots are the validated categorical order (blue, orange, aqua). Aqua sits below 3:1
against the chart surface, so direct labels are not optional here — they are the relief that
makes it legible.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "sans-serif"],
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "text.color": INK,
    "axes.labelcolor": INK_SECONDARY,
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
    "axes.edgecolor": AXIS,
})


def _style_axes(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1.0)


def _percent(_x, _pos=None) -> str:
    return f"{_x * 100:.0f}%"


def _place_end_labels(ax, entries) -> None:
    """Direct labels at the right-hand end of each line, nudged apart when they collide."""
    entries = sorted(entries, key=lambda e: e[1])
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    minimum_gap = span * 0.06
    for i in range(1, len(entries)):
        x, y, label, colour = entries[i]
        _, prev_y, _, _ = entries[i - 1]
        if y - prev_y < minimum_gap:
            entries[i] = (x, prev_y + minimum_gap, label, colour)
    for x, y, label, colour in entries:
        ax.annotate(
            label, xy=(x, y), xytext=(8, 0), textcoords="offset points",
            va="center", ha="left", fontsize=9, color=colour, fontweight="medium",
        )


def line_chart(
    x: Sequence[float],
    series: Mapping[str, Sequence[float]],
    *,
    title: str,
    subtitle: str = "",
    x_label: str,
    y_label: str,
    path: Path,
    errors: Optional[Mapping[str, Sequence[float]]] = None,
    reference: Optional[tuple[float, str]] = None,
    percent_y: bool = True,
    invert_x: bool = False,
    figsize: tuple[float, float] = (7.2, 4.4),
) -> Path:
    """A single-axis line chart with a legend, direct end-labels and optional spread band."""
    fig, ax = plt.subplots(figsize=figsize)
    _style_axes(ax)

    end_labels = []
    for index, (name, values) in enumerate(series.items()):
        colour = SERIES[index % len(SERIES)]
        ax.plot(x, values, color=colour, linewidth=2.0, marker="o", markersize=5.5,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=name, zorder=3)
        if errors and name in errors:
            lo = [v - e for v, e in zip(values, errors[name])]
            hi = [v + e for v, e in zip(values, errors[name])]
            ax.fill_between(x, lo, hi, color=colour, alpha=0.13, linewidth=0, zorder=2)
        end_labels.append((x[-1], values[-1], name, colour))

    if reference is not None:
        level, caption = reference
        ax.axhline(level, color=INK_MUTED, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
        ax.annotate(caption, xy=(x[0], level), xytext=(0, 5), textcoords="offset points",
                    fontsize=8.5, color=INK_MUTED, ha="left", va="bottom")

    _place_end_labels(ax, end_labels)

    if percent_y:
        ax.yaxis.set_major_formatter(FuncFormatter(_percent))
    if invert_x:
        ax.invert_xaxis()

    ax.set_xlabel(x_label, fontsize=10)
    ax.set_ylabel(y_label, fontsize=10)
    ax.set_title(title, fontsize=13, color=INK, fontweight="semibold", loc="left", pad=16)
    if subtitle:
        ax.annotate(subtitle, xy=(0, 1.02), xycoords="axes fraction", fontsize=9.5,
                    color=INK_SECONDARY, ha="left", va="bottom")
    # A legend is always present for two or more series, so identity never rests on colour.
    ax.legend(frameon=False, fontsize=9, loc="best", labelcolor=INK_SECONDARY)

    # Room for the direct labels outside the plot area.
    ax.margins(x=0.02)
    fig.subplots_adjust(right=0.80)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def panel_chart(
    x: Sequence[float],
    panels: Sequence[tuple[str, Mapping[str, Sequence[float]], str, bool]],
    *,
    title: str,
    subtitle: str,
    x_label: str,
    path: Path,
    figsize: tuple[float, float] = (11.0, 4.2),
) -> Path:
    """Small multiples. Two measures on different scales get two panels, never two y-axes."""
    fig, axes = plt.subplots(1, len(panels), figsize=figsize)
    if len(panels) == 1:
        axes = [axes]

    for ax, (panel_title, series, y_label, as_percent) in zip(axes, panels):
        _style_axes(ax)
        end_labels = []
        for index, (name, values) in enumerate(series.items()):
            colour = SERIES[index % len(SERIES)]
            ax.plot(x, values, color=colour, linewidth=2.0, marker="o", markersize=5.5,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, label=name, zorder=3)
            end_labels.append((x[-1], values[-1], name, colour))
        _place_end_labels(ax, end_labels)
        if as_percent:
            ax.yaxis.set_major_formatter(FuncFormatter(_percent))
        ax.set_xlabel(x_label, fontsize=10)
        ax.set_ylabel(y_label, fontsize=10)
        ax.set_title(panel_title, fontsize=11, color=INK, loc="left", pad=10)
        if len(series) > 1:
            ax.legend(frameon=False, fontsize=9, loc="best", labelcolor=INK_SECONDARY)
        ax.margins(x=0.06)

    fig.suptitle(title, fontsize=13, color=INK, fontweight="semibold", x=0.06, y=1.02, ha="left")
    fig.text(0.06, 0.955, subtitle, fontsize=9.5, color=INK_SECONDARY, ha="left", va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def tradeoff_chart(
    panels,
    *,
    title: str,
    subtitle: str,
    x_label: str,
    y_label: str,
    path: Path,
    annotate: str = "",
    figsize: tuple = (11.0, 4.6),
) -> Path:
    """Parametric trade-off curves: each series carries its own (x, y) pairs.

    Used where a swept parameter moves both axes at once - a floor sweep moves exposure and
    miss rate together, so neither is the independent variable and a shared x-axis would be a
    lie about what was varied.
    """
    fig, axes = plt.subplots(1, len(panels), figsize=figsize, sharey=True)
    if len(panels) == 1:
        axes = [axes]

    for ax, (panel_title, series) in zip(axes, panels):
        _style_axes(ax)
        for index, (name, points) in enumerate(series.items()):
            colour = SERIES[index % len(SERIES)]
            ordered = sorted(points, key=lambda p: p[0])
            xs = [p[0] for p in ordered]
            ys = [p[1] for p in ordered]
            ax.plot(xs, ys, color=colour, linewidth=2.0, marker="o", markersize=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, label=name, zorder=3)
            for x, y, label in ordered:
                if label:
                    ax.annotate(label, xy=(x, y), xytext=(0, 7), textcoords="offset points",
                                fontsize=7.5, color=INK_MUTED, ha="center")
        ax.xaxis.set_major_formatter(FuncFormatter(_percent))
        ax.yaxis.set_major_formatter(FuncFormatter(_percent))
        ax.set_xlabel(x_label, fontsize=10)
        ax.set_title(panel_title, fontsize=11, color=INK, loc="left", pad=10)
        ax.legend(frameon=False, fontsize=9, loc="best", labelcolor=INK_SECONDARY)
    axes[0].set_ylabel(y_label, fontsize=10)

    if annotate:
        axes[0].annotate(annotate, xy=(0.02, 0.02), xycoords="axes fraction", fontsize=8.5,
                         color=INK_MUTED, ha="left", va="bottom")

    fig.suptitle(title, fontsize=13, color=INK, fontweight="semibold", x=0.06, y=1.02, ha="left")
    fig.text(0.06, 0.955, subtitle, fontsize=9.5, color=INK_SECONDARY, ha="left", va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path
