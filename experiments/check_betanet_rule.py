"""Pre-registered betanet rule (plan v3): ours lower than betanet on urgent jobs sent to attackers,
Holm-corrected 95% interval excluding zero, >= 5 of 7 attackers incl. >= 2 of 3 unseen.
Learned vs learned: paired by training seed (t-interval over 10 networks).
Holm across five comparators, applied here at its worst case (alpha/5), since the other comparators
are not run yet; passing at alpha/5 passes under Holm whatever the others give.
Also: ours vs Beta (rule-type: per network, ours minus Beta on the same 5 test seeds)."""
import collections
import json
import statistics as st
import sys

from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")
SEEN = ("obvious", "subtle", "camouflaged", "on-off")
UNSEEN = ("careful", "delayed", "manipulation")
ATT = SEEN + UNSEEN
rows = [json.loads(l) for l in open("results/step2_stage2.jsonl", encoding="utf-8")]
rows = [r for r in rows if r["setting"] == "default"]


def per_net(method, attack, key):
    d = collections.defaultdict(list)
    for r in rows:
        if r["method"] == method and r["attack"] == attack:
            d[r["train_seed"]].append(r[key])
    assert all(len(v) == 5 for v in d.values()), (method, attack, {k: len(v) for k, v in d.items()})
    return {k: 100 * st.mean(v) for k, v in d.items()}


def beta_mean(attack, key):
    v = [r[key] for r in rows if r["method"] == "beta" and r["attack"] == attack]
    assert len(v) == 5
    return 100 * st.mean(v)


def ci(diffs, alpha):
    n = len(diffs)
    m = st.mean(diffs)
    se = st.stdev(diffs) / n ** 0.5
    t = stats.t.ppf(1 - alpha / 2, n - 1)
    p = 2 * stats.t.sf(abs(m / se), n - 1) if se > 0 else 0.0
    return m, m - t * se, m + t * se, p


A5 = 0.05 / 5
for key, label in (("steady_sc_exposure", "Urgent jobs sent to attackers (%)"),
                   ("steady_sc_harmed", "Urgent jobs harmed (%)"),
                   ("steady_sc_miss", "Urgent misses (%)")):
    print(f"\n=== {label} — ours minus comparator; 99% interval (= Holm worst case 0.05/5) ===")
    print(f"{'attacker':13s} {'ours':>6s} {'betanet':>8s} {'beta':>6s} | {'ours-betanet [99% CI]':>28s} {'p':>8s} "
          f"| {'ours-beta [99% CI]':>28s}")
    wins = {"betanet": [], "beta": []}
    gaps = []
    for a in ATT:
        o = per_net("proposed", a, key)
        b = per_net("betanet", a, key)
        bm = beta_mean(a, key)
        seeds = sorted(o)
        assert seeds == sorted(b)
        d = [o[s] - b[s] for s in seeds]
        m, lo, hi, p = ci(d, A5)
        d2 = [o[s] - bm for s in seeds]
        m2, lo2, hi2, p2 = ci(d2, A5)
        gaps.append(-m)
        if hi < 0:
            wins["betanet"].append(a)
        if hi2 < 0:
            wins["beta"].append(a)
        tag = "*" if a in UNSEEN else " "
        print(f"{a+tag:13s} {st.mean(o.values()):6.2f} {st.mean(b.values()):8.2f} {bm:6.2f} | "
              f"{m:7.2f} [{lo:7.2f}, {hi:7.2f}] {p:8.1e} | {m2:7.2f} [{lo2:7.2f}, {hi2:7.2f}]")
    if key == "steady_sc_exposure":
        for c in ("betanet", "beta"):
            w = wins[c]
            nu = sum(a in UNSEEN for a in w)
            ok = len(w) >= 5 and nu >= 2
            print(f"RULE vs {c}: lower on {len(w)}/7 ({nu}/3 unseen): {w} -> {'PASS' if ok else 'FAIL'}")
        print(f"mean gap ours vs betanet: {st.mean(gaps):.2f} points (early warning if < 1)")
