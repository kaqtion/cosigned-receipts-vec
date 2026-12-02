"""Sizing pilot for Stage 2 (supervisor, email 6, point 2): the gap per attacker for each
comparator, and from the smallest gap the main claim depends on, the number of networks.

Fixed before running (6 Nov 2026):
  networks   ours, no-trust and per-RSU trust (trained with per-RSU trust), 3 each, training
             seeds 121000/122000/123000, the full Step 2 recipe (strict co-signing, 120 s
             episodes, 120 iterations, training mix). Saved under Stage 2's names, so they are
             Stage 2's first three networks of each method - the pilot data therefore also
             enters the final analysis, which the supervisor is told.
  tests      the Stage 2 default setting: all 7 attackers, held-out 08:00-08:30, test seeds
             86011-86041, 300 s; plus the best rule (margin tuned on the training window), the
             rule under the co-signing rule as built, and Beta (tuned the same way).
  measure    steady-state urgent jobs sent to attackers.
  sizing     per attacker and comparator, the networks per method for 80% power at the
             Holm worst case (two-sided alpha 0.05/4), from the gap and the spread across the
             3 networks:
               learned comparator (no-trust, per-RSU): n = 2 ((z + z_b) s / d)^2, s the pooled sd
               rule, Beta (no training seed): n = ((z + z_b) s_D / d)^2, s_D the sd across
                 networks of (comparator - ours) on the same test seeds
             with z = 2.498, z_b = 0.842; d <= 0 means ours is not ahead: no n.
             Per comparator, the claim needs 5 of 7 attackers with 2 of the 3 unseen, so its n
             is the smallest n reaching that. Stage 2 uses the largest over the comparators,
             at least 10; above 20, the comparator driving it is reported instead and the claim
             against it narrowed, not 20+ networks trained.
  also       the deadline cost against no-trust (urgent misses), sized the same way.

Seeds: run with step2_main as it then was (test seeds 86011-86041, training 121000-123000).
step2_main has since moved to fresh seeds (email 8), so rerunning this file now would not
reproduce the pilot; set step2_main.EVAL_SEEDS to PILOT_EVAL_SEEDS to do that.

Run:  python -u -m experiments.pilot_sizing            # train (resumes), then test
      python -u -m experiments.pilot_sizing --report
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Dict, List

from experiments.step2 import SEVEN, UNSEEN
from experiments.step2_main import (EVAL_SEEDS, eval_job, key, model_path, run_pool, train_job)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "pilot_sizing.jsonl"
SEEDS = (121000, 122000, 123000)
LEARNED = ("proposed", "notrust", "local")
COMPARATORS = ("notrust", "local", "rule", "beta")
Z, ZB = 2.498, 0.842


def jobs() -> List[tuple]:
    out = [("default", "-", att, m, s) for att in SEVEN for m in LEARNED for s in SEEDS]
    out += [("default", arm, att, "rule", None) for att in SEVEN for arm in ("-", "asbuilt")]
    out += [("default", "-", att, "beta", None) for att in SEVEN]
    return out


def run() -> None:
    todo = [(m, s, "cpu") for m in LEARNED for s in SEEDS if not model_path(m, s).exists()]
    print(f"  training {len(todo)} networks", flush=True)
    run_pool(train_job, todo)
    from experiments.step2_main import TUNING
    while not TUNING.exists():                 # the rule and Beta are tested with tuned margins
        print("  waiting for results/rule_tuning.json (python -m experiments.tune_rule)", flush=True)
        time.sleep(300)
    done = {json.loads(l)["_key"] for l in OUT.open()} if OUT.exists() else set()
    todo = [j for j in jobs() if key(j) not in done]
    todo.sort(key=lambda j: j[4] is None)
    print(f"  testing {len(todo)} jobs ({len(todo) * len(EVAL_SEEDS)} runs)", flush=True)
    run_pool(eval_job, todo, OUT)


# ------------------------------------------------------------------------------- report

def per_net(rows, method, attack, field, arm="-") -> Dict:
    """Learned: {train_seed: mean over test seeds}. Rule/Beta: {test_seed: value}."""
    out: Dict = {}
    for r in rows:
        if r["method"] == method and r["attack"] == attack and r["arm"] == arm:
            k = r["train_seed"] if r["train_seed"] is not None else r["seed"]
            out.setdefault(k, []).append(100 * r[field])
    return {k: statistics.fmean(v) for k, v in out.items()}


def needed(rows, comparator, attack, field="steady_sc_exposure", arm="-"):
    ours = per_net(rows, "proposed", attack, field)
    if comparator in LEARNED:
        other = per_net(rows, comparator, attack, field)
        d = statistics.fmean(other.values()) - statistics.fmean(ours.values())
        s = math.sqrt((statistics.variance(other.values()) + statistics.variance(ours.values())) / 2)
        n = 2 * ((Z + ZB) * s / d) ** 2 if d > 0 else math.inf
    else:
        rule = per_net(rows, comparator, attack, field, arm)
        rule_mean = statistics.fmean(rule.values())
        diffs = [rule_mean - v for v in ours.values()]
        d = statistics.fmean(diffs)
        s = statistics.stdev(diffs)
        n = ((Z + ZB) * s / d) ** 2 if d > 0 else math.inf
    return d, s, max(2, math.ceil(n)) if n != math.inf else math.inf


def claim_n(per_attack: Dict[str, float]) -> float:
    """Smallest n at which 5 of 7 attackers, 2 of them unseen, reach 80% power."""
    for n in sorted(set(v for v in per_attack.values() if v != math.inf)):
        ok = [a for a, v in per_attack.items() if v <= n]
        if len(ok) >= 5 and sum(a in UNSEEN for a in ok) >= 2:
            return n
    return math.inf


def report() -> None:
    rows = [json.loads(l) for l in OUT.open()]
    print("== urgent jobs sent to attackers, steady state (%), mean over networks / test seeds")
    print(f"  {'attacker':13s}" + "".join(f"{m:>10s}" for m in ("ours", "notrust", "local", "rule",
                                                               "rule-asb", "beta")))
    for att in SEVEN:
        vals = [statistics.fmean(per_net(rows, m, att, "steady_sc_exposure", arm).values())
                for m, arm in (("proposed", "-"), ("notrust", "-"), ("local", "-"), ("rule", "-"),
                               ("rule", "asbuilt"), ("beta", "-"))]
        tag = " (unseen)" if att in UNSEEN else ""
        print(f"  {att:13s}" + "".join(f"{v:10.2f}" for v in vals) + tag)

    print("\n== gap (comparator - ours), its spread, networks needed per method")
    overall = {}
    for c in COMPARATORS:
        per_attack = {}
        print(f"  {c}")
        for att in SEVEN:
            d, s, n = needed(rows, c, att)
            per_attack[att] = n
            print(f"    {att:13s} gap {d:+6.2f}  sd {s:5.2f}  n {n}{'  (unseen)' if att in UNSEEN else ''}")
        overall[c] = claim_n(per_attack)
        print(f"    -> the claim against {c} needs {overall[c]} networks")
    print("\n== deadline cost against no-trust (urgent misses, no-trust - ours; negative = ours misses more)")
    for att in SEVEN:
        d, s, n = needed(rows, "notrust", att, "steady_sc_miss")
        print(f"    {att:13s} gap {d:+6.2f}  sd {s:5.2f}")
    worst = max(overall.values())
    if worst <= 20:
        print(f"\n  RULE: Stage 2 uses {max(10, worst)} networks for ours and each learned comparator")
    else:
        driving = [c for c, v in overall.items() if v > 20]
        print(f"\n  RULE: more than 20 needed against {', '.join(driving)}; report it and narrow the "
              f"claim against {'it' if len(driving) == 1 else 'them'}; Stage 2 sized from the rest: "
              f"{max(10, max(v for v in overall.values() if v <= 20) if any(v <= 20 for v in overall.values()) else 10)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    report() if ap.parse_args().report else run()
