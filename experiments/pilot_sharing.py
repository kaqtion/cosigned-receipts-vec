"""Sizing pilot for the two sharing settings moved into Stage 2 (supervisor, email 7, point 1):
helpers that stay 10 s, and operator-selective attackers against per-operator trust.

Fixed before running (11 Nov 2026):
  networks   per-operator trust ("operator"), trained with per-operator trust, 3 networks at
             Stage 2's first three training seeds (121000/122000/123000), full Step 2 recipe.
             Ours, no-trust and per-RSU trust reuse the sizing pilot's 3 networks each. All are
             Stage 2's first three networks of their method, so the pilot data enters the final
             analysis (the supervisor knows).
  tests      held-out 08:00-08:30, test seeds 86011-86041, 300 s.
             shortstay: mean stay 10 s (churn rate 0.1), camouflaged and careful attackers;
                        ours, no-trust, per-RSU trust.
             selective: cheats 5 of 6 operators / cheats 1 / cheats 1 then moves at 150 s;
                        ours (shared trust), per-operator trust (its own networks), no-trust,
                        and the rule under shared and per-operator trust.
  measure    shortstay: steady-state urgent jobs sent to attackers.
             selective: steady-state urgent jobs sent to an attacker that cheats that car
                        (sc_targeted): landing on a selective attacker is harmless when it serves
                        that car honestly.
  sizing     as experiments/pilot_sizing.py: networks per method for 80% power at the Holm worst
             case (two-sided alpha 0.05/4), n = 2((z + z_b) s / d)^2 with s the pooled sd across
             networks, z = 2.498, z_b = 0.842; d <= 0 means ours is not ahead.
               C3 (shortstay) vs per-RSU trust: needs both attackers.
               C4 (selective) vs per-operator trust: needs 2 of the 3 attackers.
             Each claim's n is the smallest n meeting its condition. Stage 2 uses, for these
             settings, the largest n over the two claims, at least 10. A claim needing more than
             20 is reported and narrowed instead (shown, not claimed), and the count comes from
             the other. No-trust is reported beside them, not sized.

Seeds: run with step2_main as it then was (test seeds 86011-86041, training 121000-123000).
step2_main has since moved to fresh seeds (email 8), so rerunning this file now would not
reproduce the pilot; set step2_main.EVAL_SEEDS to PILOT_EVAL_SEEDS to do that.

Run:  python -u -m experiments.pilot_sharing           # train (resumes), then test
      python -u -m experiments.pilot_sharing --report
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

from experiments.step2_main import (EVAL_SEEDS, SELECTIVE, STAYTIME, eval_job, key, model_path,
                                    run_pool, train_job)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "pilot_sharing.jsonl"
SEEDS = (121000, 122000, 123000)
Z, ZB = 2.498, 0.842


def jobs():
    out = [("shortstay", "-", a, m, s) for a in STAYTIME for m in ("proposed", "notrust", "local")
           for s in SEEDS]
    out += [("selective", arm, a, m, s) for a in SELECTIVE
            for m, arm in (("proposed", "shared"), ("operator", "operator"), ("notrust", "shared"))
            for s in SEEDS]
    out += [("selective", arm, a, "rule", None) for a in SELECTIVE for arm in ("shared", "operator")]
    return out


def run() -> None:
    for m in ("proposed", "notrust", "local"):
        missing = [s for s in SEEDS if not model_path(m, s).exists()]
        assert not missing, f"sizing pilot network missing: {m} {missing}"
    todo = [("operator", s, "cpu") for s in SEEDS if not model_path("operator", s).exists()]
    print(f"  training {len(todo)} per-operator networks", flush=True)
    run_pool(train_job, todo)
    done = {json.loads(l)["_key"] for l in OUT.open()} if OUT.exists() else set()
    todo = [j for j in jobs() if key(j) not in done]
    todo.sort(key=lambda j: j[4] is None)
    print(f"  testing {len(todo)} jobs ({len(todo) * len(EVAL_SEEDS)} runs)", flush=True)
    run_pool(eval_job, todo, OUT)


def per_net(rows, setting, method, attack, field, arm):
    out = {}
    for r in rows:
        if (r["setting"], r["method"], r["attack"], r["arm"]) == (setting, method, attack, arm):
            k = r["train_seed"] if r["train_seed"] is not None else r["seed"]
            out.setdefault(k, []).append(100 * r[field])
    return {k: statistics.fmean(v) for k, v in out.items()}


def needed(rows, setting, attack, field, ours_arm, other, other_arm):
    a = per_net(rows, setting, "proposed", attack, field, ours_arm)
    b = per_net(rows, setting, other, attack, field, other_arm)
    d = statistics.fmean(b.values()) - statistics.fmean(a.values())
    s = math.sqrt((statistics.variance(b.values()) + statistics.variance(a.values())) / 2)
    n = 2 * ((Z + ZB) * s / d) ** 2 if d > 0 and s > 0 else (2 if d > 0 else math.inf)
    return statistics.fmean(a.values()), statistics.fmean(b.values()), d, s, \
        (max(2, math.ceil(n)) if n != math.inf else math.inf)


def report() -> None:
    rows = [json.loads(l) for l in OUT.open()]
    claims = {}

    print("== C3: helpers stay 10 s (urgent jobs sent to attackers, steady state, %)")
    per = {}
    for att in STAYTIME:
        nt = statistics.fmean(per_net(rows, "shortstay", "notrust", att, "steady_sc_exposure", "-").values())
        o, l, d, s, n = needed(rows, "shortstay", att, "steady_sc_exposure", "-", "local", "-")
        per[att] = n
        print(f"  {att:12s} ours {o:6.2f}  per-RSU {l:6.2f}  no-trust {nt:6.2f}  "
              f"gap to per-RSU {d:+6.2f}  sd {s:5.2f}  n {n}")
    claims["C3 vs per-RSU (both attackers)"] = max(per.values())

    print("\n== C4: operator-selective attackers (urgent jobs sent to an attacker that cheats "
          "that car, steady state, %)")
    per = {}
    for att in SELECTIVE:
        nt = statistics.fmean(per_net(rows, "selective", "notrust", att, "steady_sc_targeted", "shared").values())
        rs = statistics.fmean(per_net(rows, "selective", "rule", att, "steady_sc_targeted", "shared").values())
        ro = statistics.fmean(per_net(rows, "selective", "rule", att, "steady_sc_targeted", "operator").values())
        o, p, d, s, n = needed(rows, "selective", att, "steady_sc_targeted", "shared", "operator", "operator")
        per[att] = n
        print(f"  {att:15s} ours {o:6.2f}  per-operator {p:6.2f}  no-trust {nt:6.2f}  "
              f"rule shared {rs:6.2f}  rule per-operator {ro:6.2f}  gap {d:+6.2f}  sd {s:5.2f}  n {n}")
    ok = sorted(v for v in per.values() if v != math.inf)
    claims["C4 vs per-operator (2 of 3 attackers)"] = ok[1] if len(ok) >= 2 else math.inf

    print()
    for c, n in claims.items():
        print(f"  {c}: needs {n} networks")
    within = [n for n in claims.values() if n <= 20]
    over = [c for c, n in claims.items() if n > 20]
    count = max([10] + within)
    if over:
        print(f"\n  RULE: more than 20 needed for {', '.join(over)}: reported and narrowed (shown, not "
              f"claimed). These settings use {count} networks per method.")
    else:
        print(f"\n  RULE: these settings use {count} networks per method.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    report() if ap.parse_args().report else run()
