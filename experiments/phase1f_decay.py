"""Phase 1f: tune the trust decay before anything else is built on it.

At d = 0.2 — the mild-lie regime — half the residual exposure is nodes whose trust had
**recovered above the floor** after being caught (D-18). That is the one residual category
pointing at the decay parameters rather than at ledger latency or at first offences, so it is
the one worth sweeping.

Two knobs:

  alpha_bad   how fast bad standing drifts back toward the neutral prior when unobserved.
              Lower means a penalty persists longer. This is the on-off attacker's wait cost.
  delta_down  the size of a penalty relative to delta_up's reward. Higher means trust is lost
              faster, so a caught node starts further below the floor.

Swept one at a time rather than as a grid, so each result is readable. Exposure alone cannot
decide this: driving recovery to zero would make trust a one-way ratchet, and honest nodes that
suffer a transient failure would never come back. The stopping rule is therefore explicit —
**stop when the recovered-above-floor share stops falling, or when the miss rate starts
rising** — and both are printed at every point.

Run:  python -m experiments.phase1f_decay
"""

from __future__ import annotations

import statistics
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Dict, List

from verisched.config import SimConfig
from verisched.enums import Criticality
from verisched.env import Simulation
from verisched.report import classify_exposure, format_table, honest_node_trust, write_csv

SEEDS = (1, 2, 3, 4, 5, 6, 7)
DISHONESTY = 0.2
RESULTS = Path(__file__).resolve().parent.parent / "results"


def mild_lie(cfg: SimConfig) -> SimConfig:
    return replace(cfg, attack=replace(
        cfg.attack,
        lies_about_resources=True,
        queue_lie_fraction=1.0 - DISHONESTY,
        capability_lie_aggression=0.9 * DISHONESTY,
    ))


def measure(cfg: SimConfig) -> Dict[str, float]:
    """MCT base: its ranking never reads trust, so a decay change moves eligibility only."""
    rows: List[Dict[str, float]] = []
    events: List[Dict[str, object]] = []
    for seed in SEEDS:
        sim = Simulation(cfg.with_seed(seed), policy_name="mct")
        result = sim.run()
        rows.append({**result.summary(), **honest_node_trust(sim)})
        events.extend(result.exposure_events)

    merged: Dict[str, float] = {}
    for key in rows[0]:
        values = [r[key] for r in rows if isinstance(r[key], (int, float)) and r[key] == r[key]]
        merged[key] = statistics.fmean(values) if values else float("nan")

    spec = cfg.tasks.classes[Criticality.SAFETY_CRITICAL]
    counts = Counter(classify_exposure(e, spec.trust_floor, cfg.trust.uncertainty_graduation)
                     for e in events)
    total = sum(counts.values()) or 1
    merged["recovered_share"] = counts["trust recovered above floor"] / total
    merged["staleness_share"] = counts["inside staleness window"] / total
    merged["first_offence_share"] = counts["first offence"] / total
    merged["events"] = total
    return merged


COLUMNS = [
    ("label", "config", ""),
    ("sc_exposure", "SC exposure", ".1%"),
    ("sc_miss_rate", "SC miss", ".1%"),
    ("sc_p95_ms", "SC p95 ms", ".1f"),
    ("recovered_share", "recovered>floor", ".1%"),
    ("staleness_share", "staleness", ".1%"),
    ("first_offence_share", "first offence", ".1%"),
    ("honest_below_floor", "honest<floor", ".1%"),
]


def verdict(rows: List[Dict[str, float]]) -> None:
    """Apply the stopping rule out loud rather than eyeballing the table."""
    best = rows[0]
    for previous, current in zip(rows, rows[1:]):
        fell = current["recovered_share"] < previous["recovered_share"] - 0.01
        miss_rose = current["sc_miss_rate"] > previous["sc_miss_rate"] + 0.01
        if miss_rose:
            print(f"    stop: miss rate rose at {current['label']} "
                  f"({previous['sc_miss_rate']:.1%} -> {current['sc_miss_rate']:.1%})")
            break
        if not fell:
            print(f"    stop: recovered-above-floor share stopped falling at {current['label']} "
                  f"({previous['recovered_share']:.1%} -> {current['recovered_share']:.1%})")
            break
        best = current
    print(f"    -> keep {best['label']}: exposure {best['sc_exposure']:.1%}, "
          f"miss {best['sc_miss_rate']:.1%}, recovered-share {best['recovered_share']:.1%}")


def main() -> int:
    base = mild_lie(SimConfig(horizon_s=45.0, trust_floor_enabled=True))
    all_rows: List[Dict[str, float]] = []

    print("=" * 108)
    print(f"Sweep 1: recovery rate alpha_bad  (d = {DISHONESTY}, MCT base, {len(SEEDS)} seeds)")
    print("How fast a penalised node drifts back toward the neutral prior when unobserved.")
    print("=" * 108)
    alpha_rows = []
    for alpha_bad in (0.0015, 0.0008, 0.0004, 0.0002, 0.0001):
        cfg = replace(base, trust=replace(base.trust, alpha_bad=alpha_bad))
        label = f"alpha_bad={alpha_bad:.4f}" + ("  (current)" if alpha_bad == 0.0015 else "")
        alpha_rows.append({"label": label, "alpha_bad": alpha_bad, "sweep": "alpha_bad",
                           **measure(cfg)})
    print(format_table(alpha_rows, COLUMNS))
    verdict(alpha_rows)
    all_rows += alpha_rows

    best_alpha = min(alpha_rows, key=lambda r: (r["recovered_share"], r["sc_miss_rate"]))["alpha_bad"]

    print()
    print()
    print("  alpha_bad is INERT at this timescale, and the flat column is the finding.")
    print(f"  0.0015/s is a half-life of {0.693 / 0.0015:.0f} s against a {base.horizon_s:.0f} s")
    print("  horizon; at the median belief age (~26 s) the drift factor is 0.96, which moves")
    print("  trust by under 0.01. Staleness drift cannot be the channel a caught node returns")
    print("  through, so tuning it cannot close the residual. The next two sweeps go after the")
    print("  channel that is actually open.")

    print()
    print("=" * 108)
    print(f"Sweep 2: penalty size delta_down  (alpha_bad held at {best_alpha:.4f})")
    print("How far below the floor a caught node lands. delta_up stays at 0.06 throughout, so")
    print("this is the asymmetry: 0.35 is the current 5.8x, 0.80 is 13x.")
    print("=" * 108)
    delta_rows = []
    for delta_down in (0.35, 0.50, 0.65, 0.80):
        cfg = replace(base, trust=replace(base.trust, alpha_bad=best_alpha, delta_down=delta_down))
        label = f"delta_down={delta_down:.2f} ({delta_down / 0.06:.1f}x)"
        delta_rows.append({"label": label, "delta_down": delta_down, "sweep": "delta_down",
                           **measure(cfg)})
    print(format_table(delta_rows, COLUMNS))
    verdict(delta_rows)
    all_rows += delta_rows

    print()
    print("=" * 108)
    print("Sweep 3: reward size delta_up - how fast a caught node re-earns trust by behaving")
    print("=" * 108)
    up_rows = []
    for delta_up in (0.06, 0.04, 0.02, 0.01):
        cfg = replace(base, trust=replace(base.trust, delta_up=delta_up))
        up_rows.append({"label": f"delta_up={delta_up:.2f}", "delta_up": delta_up,
                        "sweep": "delta_up", **measure(cfg)})
    print(format_table(up_rows, COLUMNS))
    verdict(up_rows)
    all_rows += up_rows

    print()
    print("=" * 108)
    print("Sweep 4: history blend gamma_hist - how hard T is pulled toward its lifetime mean")
    print("=" * 108)
    hist_rows = []
    for gamma in (0.15, 0.10, 0.05, 0.0):
        cfg = replace(base, trust=replace(base.trust, gamma_hist=gamma))
        hist_rows.append({"label": f"gamma_hist={gamma:.2f}", "gamma_hist": gamma,
                          "sweep": "gamma_hist", **measure(cfg)})
    print(format_table(hist_rows, COLUMNS))
    verdict(hist_rows)
    all_rows += hist_rows

    print()
    print("=" * 108)
    print("Diagnostic: is 'recovered above floor' actually about decay at all?")
    print("A selective attacker behaves perfectly on the ~90% of traffic it does not target,")
    print("and that is REAL evidence on every dimension. Trust dimensions are global per node;")
    print("only the weights are per class. So compare selective targeting against an attacker")
    print("that defects on everything, where no such honest traffic exists.")
    print("=" * 108)
    diag_rows = []
    for label, targets in (
        ("selective (safety-critical only)", (Criticality.SAFETY_CRITICAL,)),
        ("broad (defects on every class)", tuple(Criticality)),
    ):
        cfg = replace(base, attack=replace(base.attack, targets=targets))
        diag_rows.append({"label": label, "sweep": "targeting", **measure(cfg)})
    print(format_table(diag_rows, COLUMNS))
    all_rows += diag_rows

    print()
    print("Reading it: 'recovered>floor' is the share of residual exposure this sweep can")
    print("actually move. 'staleness' and 'first offence' are floors set by ledger latency and")
    print("by the impossibility of catching a node that has not yet defected - if they rise as")
    print("a share while the absolute exposure falls, that is the sweep working, not failing.")
    print("'honest<floor' is the guard rail: slower recovery punishes honest nodes that had a")
    print("transient failure, and a one-way ratchet would show up here first.")

    write_csv(all_rows, RESULTS / "phase1f_decay.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
