"""Numbers in the final (university) report that are not printed by `tuned_report dec7`: the final design at
the default attacker share against each comparator (same claim rule and Holm correction as dec7 section 9a),
and the standard measures averaged over the seven attackers.

    python -m experiments.final_report_numbers > results/final_report_numbers.txt

Final design = ours + R2 + relay check (arm "-_r2_rc"). Rule-based methods come from Stage 2, the learned
comparators from the tuned reruns, as in experiments/tuned_report.py.
"""
from __future__ import annotations

import statistics as st

from experiments import tuned_report as T
from experiments.step2 import SEVEN

COMP = {"no-trust": (T.OLD, "notrust"), "best rule": (T.OLD, "rule"), "plain Beta": (T.OLD, "beta"),
        "Beta in our scheduler": (T.ROWS, "betanet"), "per-RSU": (T.ROWS, "local")}


def verdicts(setting="default"):
    ours = {a: T.per_net(T.REV, setting, "-_r2_rc", a, "proposed", "steady_sc_exposure") for a in SEVEN}
    res = {}
    for a in SEVEN:
        pv = {}
        for name, (rows, m) in COMP.items():
            if m in T.HEUR:
                val = st.mean(r["steady_sc_exposure"] * 100 for r in rows
                              if (r["setting"], r["attack"], r["method"]) == (setting, a, m))
                d = [x - val for x in ours[a].values()]
            else:
                d = T.paired(ours[a], T.per_net(rows, setting, "-", a, m, "steady_sc_exposure"))
            t = T.tstat(d)
            pv[name] = (t[3], t[0])
        sig = T.holm({n: p for n, (p, _) in pv.items()})
        res[a] = {n: sig[n] and pv[n][1] < 0 for n in COMP}
    for name in COMP:
        wins = [a for a in SEVEN if res[a][name]]
        unseen = sum(a in T.UNSEEN_SET for a in wins)
        print(f"  {setting} vs {name:22s} {len(wins)}/7 ({unseen} unseen) -> "
              f"{'PASS' if len(wins) >= 5 and unseen >= 2 else 'fail'}   {', '.join(wins)}")


def average(rows, arm, method, k):
    if method in T.HEUR:
        return st.mean(st.mean(r[k] for r in rows if (r["setting"], r["attack"], r["method"]) == ("default", a, method))
                       for a in SEVEN) * (1 if k.endswith(("_ms", "_mj")) else 100)
    v = st.mean(T.mean(rows, "default", arm, a, method, k) for a in SEVEN)
    return v / 100 if k.endswith(("_ms", "_mj")) else v


if __name__ == "__main__":
    print("Final design, default setting (25% attackers): attackers (of 7) with significantly lower exposure,")
    print("Holm over the 5 comparators; a claim needs 5 of 7 with 2 unseen")
    verdicts()
    print()
    print("Standard measures, default setting, mean over the seven attackers")
    keys = [("steady_sc_exposure", "to attackers %"), ("steady_sc_failed", "urgent failed %"),
            ("steady_sc_harmed", "harmed %"), ("steady_all_miss", "missed %"), ("steady_sc_p95_ms", "p95 ms"),
            ("steady_energy_mj", "energy mJ")]
    print("  " + f"{'method':24s}" + "".join(f"{lab:>17s}" for _, lab in keys))
    for lab, rows, arm, m in [("ours (final)", T.REV, "-_r2_rc", "proposed"), ("ours + R2", T.REV, "-_r2", "proposed"),
                              ("Beta in our scheduler", T.ROWS, "-", "betanet"), ("no-trust", T.OLD, "-", "notrust"),
                              ("best rule", T.OLD, "-", "rule"), ("plain Beta", T.OLD, "-", "beta"),
                              ("MCT", T.OLD, "-", "mct")]:
        print("  " + f"{lab:24s}" + "".join(f"{average(rows, arm, m, k):17.2f}" for k, _ in keys))
