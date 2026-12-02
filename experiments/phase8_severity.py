"""Phase 8: severity-weighted penalties and implied correctness against the selective attacker (D-36).

A proposal to close D-28's hole without class segmentation: scale the penalty step by the class
of the task that failed (2.5x for safety-critical, so one failure takes a trusted node below the
permanent-violation line), halve the reward step for best-effort work, and score correctness 0
whenever a safety-critical task is undelivered or late.

Two things in the code predict trouble before any run:

  * the default attacker contests its drops, so they produce disputed receipts that score
    nobody - there is no negative evidence for a multiplier to amplify;
  * honest nodes deliver safety-critical work late routinely, and a delivery at 1.5x the
    deadline scores timeliness 0 - under a 0.875 penalty step that is a permanent ban.

So the arms are measured on three attackers and on honest nodes, which is where the second
prediction would show up:

  selective, silent      honest adverts, drops half its safety-critical work, never contests
                         (the attacker the proposal is written against)
  selective, contesting  the same, but files false completion claims (the K1 default)
  default attack         resource lies at full dishonesty, drops, contests

Arms: baseline; the proposal as written; implied correctness only for non-deliveries by a node
still in coverage (the one failure an RSU can pin on the node); that plus a milder 1.5x step; the
existing dispute detector, which targets contesting droppers; and the detector with implied
correctness.

Run:  python -u -m experiments.phase8_severity
      python -u -m experiments.phase8_severity --fresh
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import Dict, List

from verisched.config import SimConfig
from verisched.enums import Criticality
from verisched.env import Simulation

DEV_SEEDS = (11, 12, 13, 14, 15)
FRESH_SEEDS = (64013, 64019, 64033, 64037, 64063, 64067, 64081)
HORIZON_S = 60.0
T_CRIT = {5: 2.776, 7: 2.447}
SC = Criticality.SAFETY_CRITICAL

SCENARIOS = {
    "selective, silent": dict(lies_about_resources=False, contests_nondelivery=False),
    "selective, contesting": dict(lies_about_resources=False, contests_nondelivery=True),
    "default attack": dict(),
}

ARMS = {
    "baseline": dict(),
    "proposal as written": dict(severity_down=(2.5, 1.0, 0.5), severity_up=(1.0, 1.0, 0.5),
                                implied_correctness="undelivered_or_late"),
    "attributable drops only": dict(implied_correctness="attributable_drop"),
    "attributable + 1.5x step": dict(implied_correctness="attributable_drop",
                                     severity_down=(1.5, 1.0, 1.0)),
    "dispute detector on": dict(_detector=True),
    "attributable + detector": dict(implied_correctness="attributable_drop", _detector=True),
}


def run_one(job) -> Dict:
    scenario, arm, seed = job
    cfg = replace(SimConfig().pre_d40(), horizon_s=HORIZON_S, seed=seed)
    spec_arm = dict(ARMS[arm])
    detector = spec_arm.pop("_detector", False)
    cfg = replace(cfg, attack=replace(cfg.attack, **SCENARIOS[scenario]),
                  trust=replace(cfg.trust, **spec_arm),
                  disputes=replace(cfg.disputes, detector_enabled=detector))
    sim = Simulation(cfg, policy_name="trust_threshold")
    result = sim.run()

    world = {}
    for ledger in sim.ledgers:
        world.update(getattr(ledger, "world", {}))
    spec = cfg.tasks.classes[SC]
    honest, malicious = [], []
    for node_id, state in world.items():
        if state.evidence_count < 5:
            continue
        view = state.read(HORIZON_S)
        row = (len(state.violations) > 0, view.weighted(spec.trust_weights) >= spec.trust_floor)
        (malicious if sim._was_malicious.get(node_id) else honest).append(row)
    frac = lambda rows, i: sum(1 for r in rows if r[i]) / len(rows) if rows else 0.0
    sc = result.per_class[SC]
    return {
        "scenario": scenario, "arm": arm, "seed": seed,
        "sc_exposure": result.safety_critical_exposure,
        "sc_miss": sc.deadline_miss_rate,
        "sc_onboard": sc.local_fallback_rate,
        "honest_banned": frac(honest, 0),
        "honest_over_floor": frac(honest, 1),
        "attackers_banned": frac(malicious, 0),
    }


def paired(a: List[Dict], b: List[Dict], key: str) -> tuple:
    a = sorted(a, key=lambda r: r["seed"])
    b = sorted(b, key=lambda r: r["seed"])
    d = [y[key] - x[key] for x, y in zip(a, b)]
    mean = statistics.fmean(d)
    half = T_CRIT.get(len(d), 2.447) * statistics.stdev(d) / len(d) ** 0.5
    return mean, half, (mean - half) * (mean + half) > 0


COLS = [("sc_exposure", "SC exposure", ".2%"), ("sc_miss", "SC miss", ".1%"),
        ("sc_onboard", "SC on-board", ".1%"), ("honest_banned", "honest banned", ".1%"),
        ("honest_over_floor", "honest>=floor", ".1%"), ("attackers_banned", "attackers banned", ".1%")]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    seeds = FRESH_SEEDS if args.fresh else DEV_SEEDS

    jobs = [(s, a, seed) for s in SCENARIOS for a in ARMS for seed in seeds]
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(run_one, jobs))
    by = defaultdict(list)
    for r in rows:
        by[(r["scenario"], r["arm"])].append(r)

    for scenario in SCENARIOS:
        print()
        print("=" * 124)
        print(f"  {scenario}  -  trust-threshold, {HORIZON_S:.0f} s, "
              f"{len(seeds)} {'held-out' if args.fresh else 'development'} seeds")
        print("=" * 124)
        print(f"  {'arm':<28}" + "".join(f"{name:>16}" for _, name, _ in COLS))
        for arm in ARMS:
            rs = by[(scenario, arm)]
            print(f"  {arm:<28}" + "".join(
                f"{statistics.fmean(r[k] for r in rs):>16{f}}" for k, _, f in COLS))
        print("  paired against baseline:")
        for arm in list(ARMS)[1:]:
            for key, name, fmt in (COLS[0], COLS[1], COLS[3]):
                mean, half, sig = paired(by[(scenario, "baseline")], by[(scenario, arm)], key)
                print(f"    {arm:<28}{name:<16}{mean:+{fmt}}  [{mean - half:+{fmt}}, "
                      f"{mean + half:+{fmt}}]{'' if sig else '  (includes 0)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
