"""Phase 6: the brief's last two attacks, and whether the defences hold (D-33).

Section 8 of the brief lists eight attacks. Six were built by phase 5. The remaining two -
colluding fog nodes and false trust-feedback submission - are measured here, each as an attack
with and without its defence, paired on seed.

**Colluding verifiers.** Malicious nodes form a ring and corrupt safety-critical results. A spot
check is the only way correctness is ever established, and the verifier is another node; a ring
member picked to check a partner's result vouches for it. Defences: draw the verifier at random
from a different operator instead of handing the role to the most trusted node, and require two
independent verifiers.

**Ballot-stuffing.** Colluding vehicles sign on-time deliveries for malicious partners that
dropped their work. The vehicle is the only witness to delivery, so the receipt is valid.
Defence: cap the positive evidence one vehicle can give one node per minute.

**Bad-mouthing by timestamp.** Selfish vehicles sign deliveries they did receive, but late, to
damage honest nodes' timeliness. Defence: a vehicle time that trails the node's own signed
completion claim is a contradiction, and the receipt scores nobody.

Run:  python -u -m experiments.phase6_attacks
      python -u -m experiments.phase6_attacks --fresh      # held-out seeds
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Callable, Dict, List

from verisched.config import SimConfig
from verisched.enums import Criticality, TrustDim
from verisched.env import Simulation
from verisched.report import write_csv

DEV_SEEDS = (11, 12, 13, 14, 15)
FRESH_SEEDS = (63001, 63013, 63029, 63031, 63059, 63067, 63079)
HORIZON_S = 60.0
T_CRIT = {5: 2.776, 7: 2.447}
SC = Criticality.SAFETY_CRITICAL
RESULTS = Path(__file__).resolve().parent.parent / "results"


def base(seed: int) -> SimConfig:
    return replace(SimConfig().pre_d40(), horizon_s=HORIZON_S, seed=seed)


# -- scenario builders ---------------------------------------------------------------------

def collusion(verifier: str, verifiers: int, ring: bool, strong: bool = False,
              every_class: bool = False) -> Callable[[int], SimConfig]:
    def build(seed: int) -> SimConfig:
        cfg = base(seed)
        if strong:
            # Where detection can work at all: nodes stay a minute, half of tasks are checked.
            cfg = replace(cfg, churn=replace(cfg.churn, churn_rate=1.0 / 60.0))
        # A ring that behaves impeccably except for corrupting safety-critical results: no
        # resource lies and no drops, so correctness - and therefore the verifier - is the only
        # thing that can catch it.
        return replace(
            cfg,
            attack=replace(cfg.attack, collusion=ring, lies_about_resources=False,
                           drop_prob=0.0, corrupt_prob=0.5,
                           targets=tuple(Criticality) if every_class else cfg.attack.targets),
            spot_check_rate=0.5 if strong else 0.15,
            disputes=replace(cfg.disputes, verifier_selection=verifier, verifiers=verifiers),
        )
    return build


def stuffing(fraction: float, cap: int) -> Callable[[int], SimConfig]:
    def build(seed: int) -> SimConfig:
        cfg = base(seed)
        return replace(cfg, vehicles=replace(cfg.vehicles, colluding_fraction=fraction),
                       disputes=replace(cfg.disputes, pair_evidence_cap=cap))
    return build


def badmouth(attack: bool, tolerance: float) -> Callable[[int], SimConfig]:
    def build(seed: int) -> SimConfig:
        cfg = base(seed)
        return replace(
            cfg,
            vehicles=replace(cfg.vehicles, selfish_fraction=0.3 if attack else 0.0,
                             withhold_prob=0.0, false_timestamp_prob=1.0),
            disputes=replace(cfg.disputes, timestamp_tolerance_s=tolerance),
        )
    return build


SCENARIOS: Dict[str, List[tuple]] = {
    "collusion": [
        ("no ring (reference)", collusion("max_trust", 1, False)),
        ("ring, max-trust verifier (old rule)", collusion("max_trust", 1, True)),
        ("ring, random cross-operator verifier", collusion("random", 1, True)),
        ("ring, two random verifiers", collusion("random", 2, True)),
    ],
    "collusion, strong detection": [
        ("no ring (reference)", collusion("max_trust", 1, False, True)),
        ("ring, max-trust verifier (old rule)", collusion("max_trust", 1, True, True)),
        ("ring, random cross-operator verifier", collusion("random", 1, True, True)),
        ("ring, two random verifiers", collusion("random", 2, True, True)),
    ],
    "collusion, every class corrupted": [
        ("no ring (reference)", collusion("max_trust", 1, False, True, True)),
        ("ring, max-trust verifier (old rule)", collusion("max_trust", 1, True, True, True)),
        ("ring, random cross-operator verifier", collusion("random", 1, True, True, True)),
        ("ring, two random verifiers", collusion("random", 2, True, True, True)),
    ],
    "ballot-stuffing": [
        ("no colluding vehicles (reference)", stuffing(0.0, 0)),
        ("25% colluding vehicles, no cap", stuffing(0.25, 0)),
        ("25% colluding vehicles, cap 3/min", stuffing(0.25, 3)),
        ("no colluding vehicles, cap 3/min (cost)", stuffing(0.0, 3)),
    ],
    "ballot-stuffing, half the fleet": [
        ("no colluding vehicles (reference)", stuffing(0.0, 0)),
        ("50% colluding vehicles, no cap", stuffing(0.5, 0)),
        ("50% colluding vehicles, cap 3/min", stuffing(0.5, 3)),
    ],
    "bad-mouthing": [
        ("no selfish vehicles (reference)", badmouth(False, 0.01)),
        ("30% late-signing, vehicle always wins (old)", badmouth(True, float("inf"))),
        ("30% late-signing, timestamp dispute rule", badmouth(True, 0.01)),
    ],
}


def run_one(job) -> Dict:
    scenario, label, seed = job
    build = dict(SCENARIOS[scenario])[label]
    cfg = build(seed)
    sim = Simulation(cfg, policy_name="trust_threshold")
    result = sim.run()

    world = {}
    for ledger in sim.ledgers:
        world.update(getattr(ledger, "world", {}))
    spec = cfg.tasks.classes[SC]
    honest_t, honest_time, mal_corr = [], [], []
    for node_id, state in world.items():
        if state.evidence_count < 5:
            continue
        view = state.read(HORIZON_S)
        if sim._was_malicious.get(node_id):
            mal_corr.append(view.values[TrustDim.CORRECTNESS])
        else:
            honest_t.append(view.weighted(spec.trust_weights))
            honest_time.append(view.values[TrustDim.TIMELINESS])
    sc = result.per_class[SC]
    return {
        "scenario": scenario, "arm": label, "seed": seed,
        "sc_exposure": result.safety_critical_exposure,
        "sc_miss": sc.deadline_miss_rate,
        "sc_corrupted": sc.corrupted / sc.settled if sc.settled else 0.0,
        "cover_ups": result.cover_ups,
        "ballots_stuffed": result.ballots_stuffed,
        "capped": result.capped_evidence,
        "malicious_correctness": statistics.fmean(mal_corr) if mal_corr else float("nan"),
        "honest_trust": statistics.fmean(honest_t) if honest_t else 0.0,
        "honest_over_floor": (sum(1 for t in honest_t if t >= spec.trust_floor)
                              / len(honest_t)) if honest_t else 0.0,
        "honest_timeliness": statistics.fmean(honest_time) if honest_time else 0.0,
        "disputes": result.disputes,
    }


METRICS = {
    "collusion": [("sc_corrupted", "SC wrong results", ".2%"),
                  ("cover_ups", "cover-ups", ".0f"),
                  ("malicious_correctness", "ring correctness", ".3f"),
                  ("sc_miss", "SC miss", ".1%")],
    "ballot-stuffing": [("sc_exposure", "SC exposure", ".2%"),
                        ("sc_miss", "SC miss", ".1%"),
                        ("ballots_stuffed", "stuffed", ".0f"),
                        ("honest_over_floor", "honest >= floor", ".1%")],
    "collusion, strong detection": [("sc_corrupted", "SC wrong results", ".2%"),
                                    ("cover_ups", "cover-ups", ".0f"),
                                    ("malicious_correctness", "ring correctness", ".3f"),
                                    ("sc_miss", "SC miss", ".1%")],
    "collusion, every class corrupted": [("sc_corrupted", "SC wrong results", ".2%"),
                                         ("cover_ups", "cover-ups", ".0f"),
                                         ("malicious_correctness", "ring correctness", ".3f"),
                                         ("sc_miss", "SC miss", ".1%")],
    "ballot-stuffing, half the fleet": [("sc_exposure", "SC exposure", ".2%"),
                                        ("sc_miss", "SC miss", ".1%"),
                                        ("ballots_stuffed", "stuffed", ".0f"),
                                        ("honest_over_floor", "honest >= floor", ".1%")],
    "bad-mouthing": [("honest_timeliness", "honest timeliness", ".3f"),
                     ("honest_over_floor", "honest >= floor", ".1%"),
                     ("sc_miss", "SC miss", ".1%"),
                     ("disputes", "disputes", ".0f")],
}


def paired(a: List[Dict], b: List[Dict], key: str) -> tuple:
    a = sorted(a, key=lambda r: r["seed"])
    b = sorted(b, key=lambda r: r["seed"])
    d = [y[key] - x[key] for x, y in zip(a, b)]
    mean = statistics.fmean(d)
    half = T_CRIT.get(len(d), 2.447) * statistics.stdev(d) / len(d) ** 0.5 if len(d) > 1 else 0.0
    return mean, half, (mean - half) * (mean + half) > 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    seeds = FRESH_SEEDS if args.fresh else DEV_SEEDS
    label = "held-out seeds" if args.fresh else "development seeds"

    jobs = [(sc, arm, seed) for sc, arms in SCENARIOS.items() for arm, _ in arms for seed in seeds]
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(run_one, jobs))
    by = defaultdict(list)
    for row in rows:
        by[(row["scenario"], row["arm"])].append(row)

    for scenario, arms in SCENARIOS.items():
        print()
        print("=" * 100)
        print(f"  {scenario}  -  trust-threshold policy, {HORIZON_S:.0f} s, {len(seeds)} {label}")
        print("=" * 100)
        cols = METRICS[scenario]
        print(f"  {'arm':<46}" + "".join(f"{name:>18}" for _, name, _ in cols))
        for arm, _ in arms:
            rs = by[(scenario, arm)]
            cells = "".join(f"{statistics.fmean(r[k] for r in rs):>18{f}}" for k, _, f in cols)
            print(f"  {arm:<46}{cells}")
        print()
        attacked = arms[1][0]
        print(f"  Paired against '{attacked}':")
        for arm, _ in arms[2:]:
            for key, name, fmt in cols[:2]:
                mean, half, sig = paired(by[(scenario, attacked)], by[(scenario, arm)], key)
                print(f"    {arm:<44}{name:<18}{mean:+{fmt}}  [{mean - half:+{fmt}}, "
                      f"{mean + half:+{fmt}}]{'' if sig else '  (includes 0)'}")
        ref = arms[0][0]
        print(f"  Harm of the attack, paired against '{ref}':")
        for key, name, fmt in cols[:2]:
            mean, half, sig = paired(by[(scenario, ref)], by[(scenario, attacked)], key)
            print(f"    {name:<18}{mean:+{fmt}}  [{mean - half:+{fmt}}, {mean + half:+{fmt}}]"
                  f"{'' if sig else '  (includes 0)'}")

    write_csv(rows, RESULTS / f"phase6_attacks_{'fresh' if args.fresh else 'dev'}.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
