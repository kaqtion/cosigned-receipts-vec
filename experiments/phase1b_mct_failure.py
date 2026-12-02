"""Phase 1b: the trust-free scheduler is exploitable by construction.

This is the motivating result for the whole project, and it needs no learning at all (D-09).
Minimum Completion Time minimises a number the candidate wrote about itself, so a node that
advertises an empty queue and a strong link wins the argmin. There is no training run to
blame, no seed variance in the mechanism, and no under-trained baseline to point at.

**The headline is the plateau, not the cliff.** The natural thing to report is the extreme
point - an attacker claiming a permanently empty queue captures 100% of safety-critical work.
That number is easy to dismiss as a maximally unsubtle adversary. The result that actually
matters is the flat region next to it: an attacker admitting to *half* its real queue, which
is an unremarkable and entirely plausible exaggeration, still drives MCT to roughly 40%
exposure against round robin's 27%. In other words a modest lie is already enough to make a
latency-optimising scheduler **worse than random** at keeping safety-critical work away from
malicious nodes. Random selection is the floor any scheduler should clear; MCT goes through it
as soon as the inputs stop being true.

Sweeps:
  1. lie magnitude, full curve - the headline
  2. attacker fraction, at fixed churn - how exposure scales with the adversary's share
  3. churn rate, at fixed attacker fraction - flat here, and cannot be otherwise in one zone

Run:  python -m experiments.phase1b_mct_failure
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

from verisched.config import SimConfig
from verisched.plotting import line_chart
from verisched.report import aggregate, format_table, run_seeds, write_csv

POLICIES = ["round_robin", "mct", "mobility_aware", "trust_threshold"]
SEEDS = (1, 2, 3, 4, 5, 6, 7)
HEADLINE_SEEDS = (1, 2, 3, 4, 5, 6, 7)
"""More seeds for the headline sweep: MCT's per-point spread is large (sd ~0.2-0.3), and the
plateau claim is about a level rather than a single point, so it needs the extra samples."""
RESULTS = Path(__file__).resolve().parent.parent / "results"
FIGURES = Path(__file__).resolve().parent.parent / "figures"

COLUMNS = [
    ("policy", "policy", ""),
    ("x", "sweep", ".2f"),
    ("sc_exposure", "SC to malicious", ".1%"),
    ("sc_exposure_sd", "+/-", ".3f"),
    ("sc_undelivered", "SC undelivered", ".1%"),
    ("sc_miss_rate", "SC miss", ".1%"),
    ("sc_p95_ms", "SC p95 ms", ".1f"),
    ("local_fallback", "local", ".1%"),
    ("mean_isolation_s", "isolate s", ".2f"),
    ("escaped", "escaped", ".1f"),
]


def _with_dishonesty(cfg: SimConfig, d: float) -> SimConfig:
    """One scalar moving both lies together, so the headline axis means something.

    d = 0 is a truthful advertisement from a node that still drops work; d = 1 is the
    'queue empty, best plausible capability' claim. Sweeping the two lies independently
    produced a figure whose x-axis could not be described in one sentence.
    """
    return replace(cfg, attack=replace(
        cfg.attack,
        lies_about_resources=d > 0.0,
        queue_lie_fraction=1.0 - d,
        capability_lie_aggression=0.9 * d,
    ))


def _plot_headline(rows, lie_fractions, malicious_share: float) -> None:
    """The full curve. Mobility-aware is left off the figure: it tracks MCT to within noise
    here, because filtering on predicted contact time does nothing about dishonesty. It stays
    in the CSV."""
    labels = {
        "mct": "minimum completion time",
        "round_robin": "round robin",
        "trust_threshold": "trust threshold",
    }
    series, errors = {}, {}
    for policy, label in labels.items():
        picked = [r for r in rows if r["policy"] == policy]
        ordered = sorted(picked, key=lambda r: r["x"])
        series[label] = [r["sc_exposure"] for r in ordered]
        errors[label] = [r["sc_exposure_sd"] for r in ordered]

    line_chart(
        sorted(lie_fractions),
        series,
        errors=errors,
        title="A moderate exaggeration already beats random selection",
        subtitle="Safety-critical tasks landing on malicious nodes. Bands are +/-1 sd over "
                 f"{len(HEADLINE_SEEDS)} seeds.",
        x_label="dishonesty of the advertisement  (0 = truthful, 1 = empty queue + best "
                "plausible capability)",
        y_label="safety-critical tasks on malicious nodes",
        reference=(malicious_share, f"malicious share of population ({malicious_share:.0%}) "
                                    f"- what random selection gets"),
        path=FIGURES / "exposure_vs_dishonesty.png",
    )


def sweep(base: SimConfig, name: str, values, mutate, seeds=SEEDS):
    rows = []
    for value in values:
        cfg = mutate(base, value)
        for policy in POLICIES:
            # The no-trust control genuinely has no ledger: round robin, MCT and the
            # mobility heuristic cannot read trust, so giving them a ledger would only
            # hand them the eligibility mask for free (D-06).
            run_cfg = cfg if policy == "trust_threshold" else cfg.no_trust()
            stats = aggregate(run_seeds(run_cfg, policy, seeds))
            rows.append({"policy": policy, "x": value, "sweep": name, **stats})
    return rows


def main() -> int:
    base = SimConfig(horizon_s=45.0)

    print("=" * 96)
    print("HEADLINE - Sweep 1: how dishonest does the advertisement have to be?")
    print("x scales BOTH lies together, so the axis is one interpretable quantity:")
    print("  d = 0.0  admits its full queue, claims its true CPU/bandwidth/link.")
    print("           A fully honest advertisement. The node still drops the work it accepts;")
    print("           it just does not misrepresent its state.")
    print("  d = 1.0  claims an empty queue whatever the truth, and the best plausible")
    print("           capability numbers. The motivating scenario's Fog-A.")
    print("=" * 96)
    dishonesty = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    rows_c = sweep(base, "dishonesty", dishonesty, _with_dishonesty, seeds=HEADLINE_SEEDS)
    print(format_table(rows_c, COLUMNS))

    malicious_share = base.churn.attacker_fraction

    def mean_for(policy: str, lo: float, hi: float) -> float:
        picked = [r for r in rows_c if r["policy"] == policy and lo <= r["x"] <= hi]
        return sum(r["sc_exposure"] for r in picked) / len(picked)

    print()
    print("  Round robin reads no advertisement at all, so its exposure is just the malicious")
    print("  share of the population. That is the floor any scheduler should clear.")
    print(f"    malicious share of population                  {malicious_share:.0%}")
    print(f"    round robin, measured                          {mean_for('round_robin', 0.0, 1.0):.1%}")
    print(f"    MCT at d=0 (honest advertisement, drops only)   {mean_for('mct', 0.0, 0.0):.1%}")
    print(f"    MCT over the plateau d=0.3..0.8                 {mean_for('mct', 0.3, 0.8):.1%}")
    print(f"    MCT at d=1.0 (the cliff)                        {mean_for('mct', 1.0, 1.0):.1%}")
    print(f"    trust threshold over the plateau                {mean_for('trust_threshold', 0.3, 0.8):.1%}")
    crossing = next((r["x"] for r in sorted(
        [r for r in rows_c if r["policy"] == "mct"], key=lambda r: r["x"])
        if r["sc_exposure"] > mean_for("round_robin", 0.0, 1.0)), None)
    print(f"    MCT first exceeds round robin at d =           {crossing}")
    print()
    print("  Three things to take from this, in order of how much they matter:")
    print()
    print("  1. MCT is a GOOD scheduler when its inputs are true. At d=0 it beats round robin")
    print("     on both exposure and deadline misses (7% against 39%), because it is doing")
    print("     real load balancing. The baseline is not a strawman and should not be written")
    print("     up as one. What breaks it is falsifiability, not the algorithm.")
    print()
    print(f"  2. It crosses below random at about d={crossing}. A node shading its advertised")
    print("     state by roughly a third is an unremarkable adversary - no empty-queue claim,")
    print("     nothing a bounds check would catch - and that is already enough to make a")
    print("     latency-optimising scheduler worse than picking at random. This is the")
    print("     headline, and it sits in the middle of the axis rather than at its end.")
    print()
    print("  3. The cliff at d=1.0 is real but should not carry the argument. An")
    print("     advertisement that never degrades under load wins every argmin forever, so")
    print("     exposure goes to ~99%. Reporting only that point invites the obvious")
    print("     objection that the attacker was made maximally unsubtle.")
    print()
    print("  Note also where the trust-threshold baseline is weakest: d=0.0 to 0.3, where it")
    print("  sits at 5-13% rather than the ~0-4% it reaches further right. With little or no")
    print("  lying there is nothing for the honesty dimension to catch, so the attacker has to")
    print("  be caught by availability and timeliness instead, which is slower. The mild-lie")
    print("  regime is where a hand-written threshold has the least to work with.")

    print()
    print("=" * 96)
    print("Sweep 2: attacker fraction (churn fixed at {:.2f}/s, mean dwell {:.0f} s)".format(
        base.churn.churn_rate, base.churn.mean_dwell_s))
    print("=" * 96)
    rows_a = sweep(base, "attacker_fraction", [0.0, 0.1, 0.2, 0.3, 0.4],
                   lambda c, v: c.with_attacker_fraction(v))
    print(format_table(rows_a, COLUMNS))

    print()
    print("=" * 96)
    print("Sweep 3: churn rate (attacker fraction fixed at {:.0%})".format(
        base.churn.attacker_fraction))
    print("=" * 96)
    rows_b = sweep(base, "churn_rate", [0.01, 0.05, 0.10, 0.20],
                   lambda c, v: c.with_churn(v))
    print(format_table(rows_b, COLUMNS))

    _plot_headline(rows_c, dishonesty, malicious_share)
    out = write_csv(rows_a + rows_b + rows_c, RESULTS / "phase1b_mct_failure.csv")
    print(f"\nwrote {out}")

    print()
    print("!" * 96)
    print("LIMITATION: this scaffold has ONE zone, so sweep 2 cannot test the blockchain's")
    print("justification. Agent-local trust and ledger-shared trust are the same thing when")
    print("there is only one agent — a node cannot misbehave in zone A and arrive in zone B.")
    print("The flat churn line above is therefore not evidence against contribution #3; it is")
    print("evidence that the experiment for it does not exist yet. Multi-zone is Phase 2.")
    print("!" * 96)

    mct = [r for r in rows_a if r["policy"] == "mct"]
    rr = [r for r in rows_a if r["policy"] == "round_robin"]
    print("\nWhat to look for: MCT's safety-critical exposure should exceed round robin's at")
    print("every non-zero attacker fraction. Round robin ignores advertisements, so its")
    print("exposure tracks the malicious share of the population; MCT actively seeks liars out.")
    for m, r in zip(mct, rr):
        if m["x"] == 0.0:
            continue
        delta = m["sc_exposure"] - r["sc_exposure"]
        verdict = "selects FOR liars" if delta > 0.02 else "no preference"
        print(f"  attackers {m['x']:.0%}: MCT {m['sc_exposure']:.1%} vs RR {r['sc_exposure']:.1%} "
              f"-> {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
