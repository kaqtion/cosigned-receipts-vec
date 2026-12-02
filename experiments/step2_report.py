"""Stage 2 analysis, as fixed in docs/step2-analysis-plan.md (v3). Reads results/step2_stage2.jsonl only.

Unit: one network (mean over its 5 test seeds). Learned vs learned: paired by training seed, t-interval.
Learned vs rule-type (rule, beta, mct): per network, ours minus the comparator's mean on the same 5 test
seeds, t-interval across networks. Claim rule (C1 and betanet): ours lower on urgent jobs sent to
attackers, Holm-corrected across the five comparators (notrust, rule, beta, betanet, local), for >= 5 of
7 attackers incl. >= 2 of 3 unseen. Holm is applied per attacker over the five comparators' p-values.

Run: python -m experiments.step2_report > results/step2_report.txt
"""
import collections
import json
import statistics as st
import sys

from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")
SEEN = ("obvious", "subtle", "camouflaged", "on-off")
UNSEEN = ("careful", "delayed", "manipulation")
ATT = SEEN + UNSEEN
LEARNED = {"proposed", "notrust", "local", "betanet", "nognn", "scalar", "operator"}
COMPARATORS = ("notrust", "rule", "beta", "betanet", "local")
CLAIMED = ("notrust", "rule", "beta", "betanet")  # local is reported, not claimed (v2)
NAMES = {"proposed": "ours", "notrust": "no-trust", "local": "per-RSU", "betanet": "Beta-in-net",
         "rule": "best rule", "beta": "Beta", "mct": "MCT", "nognn": "no GNN", "scalar": "scalar trust",
         "operator": "per-operator"}
import os
SOURCE = os.environ.get("STEP2_ROWS", "results/step2_stage2.jsonl")
"""Input rows. experiments/tuned_merge.py points this at Stage 2 with the tuned cells swapped in."""
ROWS = [json.loads(l) for l in open(SOURCE, encoding="utf-8")]
for _r in ROWS:
    # Urgent failed (supervisor, 22 Nov): missed (late, dropped, lost) or came back wrong; disjoint outcomes.
    _r["steady_sc_failed"] = _r["steady_sc_miss"] + _r["steady_sc_wrong"]


def runs(setting, method, attack, key, arm=None):
    """{train_seed or None: [values over test seeds]}"""
    d = collections.defaultdict(list)
    for r in ROWS:
        if (r["setting"], r["method"], r["attack"]) == (setting, method, attack) and \
                (arm is None or r["arm"] == arm):
            d[r["train_seed"]].append(100 * r[key])
    assert d and all(len(v) == 5 for v in d.values()), (setting, method, attack, arm)
    return d


def per_net(setting, method, attack, key, arm=None):
    return {k: st.mean(v) for k, v in runs(setting, method, attack, key, arm).items()}


def mean_of(setting, method, attack, key, arm=None):
    return st.mean(per_net(setting, method, attack, key, arm).values())


def default_arm(setting, method):
    if method == "rule" and setting == "default":
        return "-"
    return None


def diff(setting, attack, key, other, ours="proposed", ours_arm=None, other_arm=None):
    """Per-network differences ours - other."""
    o = per_net(setting, ours, attack, key, ours_arm)
    other_arm = other_arm or default_arm(setting, other)
    if other in LEARNED:
        b = per_net(setting, other, attack, key, other_arm)
        seeds = sorted(set(o) & set(b))
        return [o[s] - b[s] for s in seeds]
    bm = mean_of(setting, other, attack, key, other_arm)
    return [o[s] - bm for s in sorted(o)]


def tstat(d, alpha=0.05):
    n = len(d)
    m = st.mean(d)
    se = st.stdev(d) / n ** 0.5
    if se == 0:
        return m, m, m, 0.0 if m else 1.0
    t = stats.t.ppf(1 - alpha / 2, n - 1)
    return m, m - t * se, m + t * se, 2 * stats.t.sf(abs(m / se), n - 1)


def holm(pvals):
    """{name: p} -> {name: rejected at familywise 0.05}"""
    out, m = {}, len(pvals)
    stop = False
    for i, (k, p) in enumerate(sorted(pvals.items(), key=lambda kv: kv[1])):
        if not stop and p <= 0.05 / (m - i):
            out[k] = True
        else:
            stop = True
            out[k] = False
    return out


def table(setting, key, methods, label):
    print(f"\n{label}")
    print(f"{'attacker':14s}" + "".join(f"{NAMES[m]:>13s}" for m in methods))
    for a in ATT:
        cells = []
        for m in methods:
            arm = default_arm(setting, m)
            cells.append(f"{mean_of(setting, m, a, key, arm):13.2f}")
        print(f"{a + ('*' if a in UNSEEN else ''):14s}" + "".join(cells))


def claim(setting, key="steady_sc_exposure"):
    print(f"\n--- Claim rule, {setting}: ours lower on urgent jobs sent to attackers (Holm over 5 comparators) ---")
    print(f"{'attacker':14s}" + "".join(f"{NAMES[c]:>30s}" for c in COMPARATORS))
    wins = collections.defaultdict(list)
    for a in ATT:
        res = {c: tstat(diff(setting, a, key, c)) for c in COMPARATORS}
        rej = holm({c: res[c][3] for c in COMPARATORS})
        cells = []
        for c in COMPARATORS:
            m, lo, hi, p = res[c]
            win = rej[c] and m < 0
            if win:
                wins[c].append(a)
            mark = "W" if win else ("L" if rej[c] else " ")
            cells.append(f"{m:7.2f} [{lo:6.2f},{hi:6.2f}] {mark}")
        print(f"{a + ('*' if a in UNSEEN else ''):14s}" + "".join(f"{c:>30s}" for c in cells))
    print("(95% intervals shown; W = ours lower after Holm, L = ours higher after Holm)")
    for c in COMPARATORS:
        w = wins[c]
        nu = sum(a in UNSEEN for a in w)
        ok = len(w) >= 5 and nu >= 2
        tag = "PASS" if ok else "FAIL"
        if c not in CLAIMED:
            tag += " (reported, not claimed)"
        print(f"  vs {NAMES[c]:12s}: lower on {len(w)}/7 ({nu}/3 unseen) {w} -> {tag}")


def pairwise(setting, attacks, key, other, label, ours_arm=None, other_arm=None, ours="proposed"):
    print(f"\n{label}")
    for a in attacks:
        d = diff(setting, a, key, other, ours, ours_arm, other_arm)
        m, lo, hi, p = tstat(d)
        o = mean_of(setting, ours, a, key, ours_arm)
        b = mean_of(setting, other, a, key, other_arm or default_arm(setting, other))
        print(f"  {a + ('*' if a in UNSEEN else ''):16s} ours {o:6.2f}  {NAMES[other]} {b:6.2f}  "
              f"diff {m:6.2f} [{lo:6.2f}, {hi:6.2f}]  p={p:.1e}  n={len(d)}")


ALL = ("proposed", "notrust", "local", "betanet", "rule", "beta")
for setting in ("default", "att10", "att40"):
    head = {"default": "DEFAULT (25% attackers)", "att10": "10% ATTACKERS", "att40": "40% ATTACKERS"}[setting]
    print("\n" + "=" * 100 + f"\n{head}\n" + "=" * 100)
    extra = ("mct", "nognn", "scalar") if setting == "default" else ()
    table(setting, "steady_sc_exposure", ALL + extra, "Urgent jobs sent to attackers (%), steady state")
    table(setting, "steady_sc_harmed", ALL + extra, "Urgent jobs harmed (%)")
    table(setting, "steady_sc_miss", ALL + extra, "Urgent deadlines missed (%)")
    table(setting, "steady_sc_failed", ALL + extra, "Urgent jobs failed: missed or wrong (%)")
    table(setting, "steady_all_miss", ALL + extra, "All jobs missed (%)")
    claim(setting)
    pairwise(setting, ATT, "steady_sc_harmed", "notrust", "Urgent harmed, ours - no-trust (paired)")
    pairwise(setting, ATT, "steady_sc_miss", "notrust", "C2 deadline cost: urgent misses, ours - no-trust (paired)")
    pairwise(setting, ATT, "steady_sc_failed", "notrust", "Urgent failed (missed or wrong), ours - no-trust (paired)")
    pairwise(setting, ATT, "steady_sc_failed", "beta", "Urgent failed (missed or wrong), ours - Beta")
    pairwise(setting, ATT, "steady_sc_failed", "betanet", "Urgent failed (missed or wrong), ours - Beta-in-net (paired)")

print("\n" + "=" * 100 + "\nDEFAULT: rule as built vs tuned; ablations (C6)\n" + "=" * 100)
pairwise("default", ATT, "steady_sc_exposure", "rule", "Urgent to attackers, ours - rule AS BUILT",
         other_arm="asbuilt")
pairwise("default", ATT, "steady_sc_exposure", "nognn", "C6 urgent to attackers, ours - no GNN (paired, 8 nets)")
pairwise("default", ATT, "steady_sc_exposure", "scalar", "C6 urgent to attackers, ours - scalar trust (paired, 8 nets)")
pairwise("default", ATT, "steady_sc_miss", "nognn", "C6 urgent misses, ours - no GNN")
pairwise("default", ATT, "steady_sc_miss", "scalar", "C6 urgent misses, ours - scalar trust")

print("\n" + "=" * 100 + "\nC3 SHORT STAYS (10 s)\n" + "=" * 100)
for key, lab in (("steady_sc_exposure", "urgent to attackers"), ("steady_sc_harmed", "urgent harmed"),
                 ("steady_sc_miss", "urgent misses")):
    pairwise("shortstay", ("camouflaged", "careful"), key, "local", f"{lab}: ours - per-RSU (paired)")
    pairwise("shortstay", ("camouflaged", "careful"), key, "notrust", f"{lab}: ours - no-trust (paired)")

print("\n" + "=" * 100 + "\nC4 OPERATOR-SELECTIVE (shown, not claimed): urgent jobs sent to an attacker cheating that car's operator\n" + "=" * 100)
SEL = ("selective", "selective-one", "selective-move")
for a in SEL:
    print(f"  {a:16s} ours {mean_of('selective', 'proposed', a, 'steady_sc_targeted', 'shared'):6.2f}"
          f"  per-operator {mean_of('selective', 'operator', a, 'steady_sc_targeted', 'operator'):6.2f}"
          f"  no-trust {mean_of('selective', 'notrust', a, 'steady_sc_targeted', 'shared'):6.2f}"
          f"  rule shared {mean_of('selective', 'rule', a, 'steady_sc_targeted', 'shared'):6.2f}"
          f"  rule per-op {mean_of('selective', 'rule', a, 'steady_sc_targeted', 'operator'):6.2f}")
pairwise("selective", SEL, "steady_sc_targeted", "operator", "ours - per-operator (paired)",
         ours_arm="shared", other_arm="operator")
pairwise("selective", SEL, "steady_sc_targeted", "notrust", "ours - no-trust (paired)",
         ours_arm="shared", other_arm="shared")
