"""Analysis of the tuned test reruns, by the rules committed before they ran:
  default  docs/tuning-plan.md section 6.2
  a3       docs/a3-dishonest-requesters.md section 4

    python -m experiments.tuned_report default
    python -m experiments.tuned_report a3
"""

from __future__ import annotations

import collections
import json
import statistics as st
import sys
from pathlib import Path

from scipy import stats

from experiments.step2 import SEVEN

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
ROWS = [json.loads(l) for l in open(ROOT / "results" / "tuned_runs.jsonl", encoding="utf-8")]
OLD = [json.loads(l) for l in open(ROOT / "results" / "step2_stage2.jsonl", encoding="utf-8")]
for _r in ROWS + OLD:
    _r["steady_sc_failed"] = _r["steady_sc_miss"] + _r["steady_sc_wrong"]
MARGIN = 0.5
NAMES = {"proposed": "ours", "betanet": "Beta-in-net"}


def per_net(rows, setting, arm, attack, method, k):
    d = collections.defaultdict(list)
    for r in rows:
        if (r["setting"], r["arm"], r["attack"], r["method"]) == (setting, arm, attack, method):
            d[r["train_seed"]].append(100 * r[k])
    assert d and all(len(v) == 5 for v in d.values()), (setting, arm, attack, method, k)
    return {s: st.mean(v) for s, v in d.items()}


def mean(rows, *a):
    return st.mean(per_net(rows, *a).values())


def tstat(d, alpha=0.05):
    n, m = len(d), st.mean(d)
    se = st.stdev(d) / n ** 0.5
    if se == 0:
        return m, m, m, 0.0 if m else 1.0
    t = stats.t.ppf(1 - alpha / 2, n - 1)
    return m, m - t * se, m + t * se, 2 * stats.t.sf(abs(m / se), n - 1)


def holm(pvals):
    out, m, stop = {}, len(pvals), False
    for i, (k, p) in enumerate(sorted(pvals.items(), key=lambda kv: kv[1])):
        out[k] = not stop and p <= 0.05 / (m - i)
        stop = stop or not out[k]
    return out


def paired(a, b):
    seeds = sorted(set(a) & set(b))
    return [a[s] - b[s] for s in seeds]


def default() -> list:
    L = ["Tuned default rerun, test seeds, ours vs Beta inside our scheduler (docs/tuning-plan.md 6.2)",
         "Values in %, mean over networks of each network's mean over 5 seeds; diffs ours - Beta, 95% t-interval.", ""]
    keys = (("steady_sc_exposure", "to attackers"), ("steady_sc_failed", "urgent failed"),
            ("steady_sc_miss", "urgent missed"), ("honest_below", "honest refused"),
            ("attacker_below", "attackers refused"), ("steady_all_miss", "all missed"))
    L.append(f"{'attacker':13s}" + "".join(f"{lab:>26s}" for _, lab in keys))
    for a in SEVEN:
        L.append(f"{a:13s}" + "".join(
            f"{mean(ROWS, 'default', '-', a, 'proposed', k):12.2f} /{mean(ROWS, 'default', '-', a, 'betanet', k):6.2f}"
            .rjust(26) for k, _ in keys))
    L += ["", "Stage 2 (untuned gate) for reference, ours / Beta:"]
    for a in SEVEN:
        L.append(f"{a:13s}" + "".join(
            f"{mean(OLD, 'default', '-', a, 'proposed', k):12.2f} /{mean(OLD, 'default', '-', a, 'betanet', k):6.2f}"
            .rjust(26) for k, _ in keys[:4]))
    de = {a: paired(per_net(ROWS, "default", "-", a, "proposed", "steady_sc_exposure"),
                    per_net(ROWS, "default", "-", a, "betanet", "steady_sc_exposure")) for a in SEVEN}
    df = {a: paired(per_net(ROWS, "default", "-", a, "proposed", "steady_sc_failed"),
                    per_net(ROWS, "default", "-", a, "betanet", "steady_sc_failed")) for a in SEVEN}
    te, tf = {a: tstat(de[a]) for a in SEVEN}, {a: tstat(df[a]) for a in SEVEN}
    sig = holm({a: te[a][3] for a in SEVEN})
    L += ["", f"{'attacker':13s}{'to attackers diff [CI] p':>36s}{'failed diff [CI]':>28s}  verdict"]
    count = collections.Counter()
    for a in SEVEN:
        m, lo, hi, p = te[a]
        fm, flo, fhi, _ = tf[a]
        if sig[a] and m < 0 and fhi < MARGIN:
            v = "ours better"
        elif (sig[a] and m > 0) or flo > MARGIN:
            v = "ours worse"
        else:
            v = "no difference shown"
        count[v] += 1
        L.append(f"{a:13s}{m:+8.2f} [{lo:+6.2f}, {hi:+6.2f}] p={p:.4f}{'*' if sig[a] else ' '}"
                 f"{fm:+10.2f} [{flo:+6.2f}, {fhi:+6.2f}]  {v}")
    L += ["", "* significant after Holm over 7 attackers. Margin for urgent failed: +%.1f points." % MARGIN,
          "Overall: " + ", ".join(f"{v} {count[v]}/7" for v in ("ours better", "no difference shown", "ours worse"))]
    return L


A3 = {  # setting: (primary measure, ours' dishonest arm, betanet's dishonest arm, control arm)
    "badmouth": ("honest_below", "badmouth", "badmouth", "none"),
    "framing": ("honest_below", "frame", "frame", "none"),
    "colluding": ("steady_sc_exposure", "strict", "strict", "none"),
}
ATTACK = {"badmouth": "all", "framing": "all", "colluding": "careful"}


def a3() -> list:
    L = ["A3: dishonest requesters, tuned gates, test seeds (docs/a3-dishonest-requesters.md section 4)",
         "Damage = with dishonest cars minus the same network's control arm. Diffs ours - Beta, 95% t-interval.", ""]
    tests, pv = {}, {}
    for s, (k, arm_o, arm_b, ctrl) in A3.items():
        att = ATTACK[s]
        dmg = {}
        for m, arm in (("proposed", arm_o), ("betanet", arm_b)):
            dmg[m] = dict(zip(sorted(per_net(ROWS, s, arm, att, m, k)),
                              paired(per_net(ROWS, s, arm, att, m, k), per_net(ROWS, s, ctrl, att, m, k))))
        d = paired(dmg["proposed"], dmg["betanet"])
        tests[s] = (tstat(list(dmg["proposed"].values())), tstat(list(dmg["betanet"].values())), tstat(d))
        pv[s] = tests[s][2][3]
    sig = holm(pv)
    passed = worse = 0
    for s, (k, *_rest) in A3.items():
        (om, olo, ohi, _), (bm, blo, bhi, _), (m, lo, hi, p) = tests[s]
        ok = sig[s] and m < 0
        bad = sig[s] and m > 0
        passed += ok
        worse += bad
        L.append(f"{s:10s} primary {k}: damage ours {om:+.2f} [{olo:+.2f}, {ohi:+.2f}], Beta {bm:+.2f} "
                 f"[{blo:+.2f}, {bhi:+.2f}]; ours - Beta {m:+.2f} [{lo:+.2f}, {hi:+.2f}] p={p:.4f}"
                 f"{'*' if sig[s] else ''} -> {'PASS' if ok else ('ours WORSE' if bad else 'not shown')}")
    L += ["", f"A3 overall: {passed}/3 settings pass, ours significantly worse in {worse} -> "
          f"{'PASS' if passed >= 2 and worse == 0 else 'FAIL'}  (* = significant after Holm over 3)", "",
          "Absolute values per arm (%), shown, not claimed:",
          f"{'setting':10s}{'arm':10s}{'method':10s}{'failed':>8s}{'missed':>8s}{'to att.':>8s}"
          f"{'hon. ref.':>10s}{'hon. bar.':>10s}{'fakes blk/pass':>16s}"]
    for s in A3:
        att = ATTACK[s]
        arms = sorted({(r["arm"], r["method"]) for r in ROWS if r["setting"] == s})
        for arm, m in arms:
            f = [r for r in ROWS if (r["setting"], r["arm"], r["method"]) == (s, arm, m)]
            L.append(f"{s:10s}{arm:10s}{NAMES.get(m, m):10s}"
                     + "".join(f"{mean(ROWS, s, arm, att, m, k):8.2f}" for k in
                               ("steady_sc_failed", "steady_sc_miss", "steady_sc_exposure"))
                     + "".join(f"{mean(ROWS, s, arm, att, m, k):10.2f}" for k in ("honest_below", "honest_barred"))
                     + f"{st.mean(r['fakes_blocked'] for r in f):8.1f}/{st.mean(r['fakes_passed'] for r in f):.1f}")
    # Shown: ours as built vs ours strict, colluding (paired).
    d = paired(per_net(ROWS, "colluding", "asbuilt", "careful", "proposed", "steady_sc_exposure"),
               per_net(ROWS, "colluding", "strict", "careful", "proposed", "steady_sc_exposure"))
    m, lo, hi, p = tstat(d)
    L += ["", f"Shown: colluding, ours as built - ours strict, to attackers {m:+.2f} [{lo:+.2f}, {hi:+.2f}] p={p:.4f}"]
    return L


def damage(method, s, k=None):
    k = k or A3[s][0]
    arm = A3[s][1]
    dis = per_net(ROWS, s, arm, ATTACK[s], method, k)
    ctrl = per_net(ROWS, s, A3[s][3], ATTACK[s], method, k)
    return {ts: dis[ts] - ctrl[ts] for ts in sorted(set(dis) & set(ctrl))}


FILTERS = {"betanet_wj": "Beta + quantile filter", "betanet_cred": "Beta + credibility filter"}


def a3f() -> list:
    L = ["A3 against filtered Beta, tuned gates, test seeds (docs/a3-filtered-beta.md)",
         "Damage = with dishonest cars minus the same network's control arm. Diffs ours - baseline, 95% t-interval.", ""]
    tests = {}
    for b in FILTERS:
        for s in A3:
            o, f = damage("proposed", s), damage(b, s)
            tests[(b, s)] = (tstat(list(o.values())), tstat(list(f.values())), tstat(paired(o, f)))
    sig = holm({bs: t[2][3] for bs, t in tests.items()})
    verdict = {}
    for b, name in FILTERS.items():
        passed = worse = 0
        L.append(name + ":")
        for s in A3:
            (om, olo, ohi, _), (fm, flo, fhi, _), (m, lo, hi, p) = tests[(b, s)]
            ok, bad = sig[(b, s)] and m < 0, sig[(b, s)] and m > 0
            passed += ok
            worse += bad
            L.append(f"  {s:10s} {A3[s][0]}: damage ours {om:+.2f} [{olo:+.2f}, {ohi:+.2f}], {b} {fm:+.2f} "
                     f"[{flo:+.2f}, {fhi:+.2f}]; ours - {b} {m:+.2f} [{lo:+.2f}, {hi:+.2f}] p={p:.4f}"
                     f"{'*' if sig[(b, s)] else ''} -> {'PASS' if ok else ('ours WORSE' if bad else 'not shown')}")
        verdict[b] = passed >= 2 and worse == 0
        L.append(f"  -> {passed}/3 pass, ours worse in {worse}: {'PASS' if verdict[b] else 'FAIL'}")
    L += ["", "* significant after Holm over 6 (3 settings x 2 baselines).",
          "Ours more robust than filtered Beta (both must pass): " + ("YES" if all(verdict.values()) else
          ("against " + ", ".join(b for b, v in verdict.items() if v) + " only" if any(verdict.values()) else "NO")),
          "", "Shown, not claimed: damage of each filter minus plain Beta's (negative = the filter helps Beta)"]
    for b in FILTERS:
        for s in A3:
            m, lo, hi, p = tstat(paired(damage(b, s), damage("betanet", s)))
            L.append(f"  {b:13s} {s:10s} {m:+.2f} [{lo:+.2f}, {hi:+.2f}] p={p:.4f}")
    L += ["", "Absolute values per arm (%), shown, not claimed; ratings filtered per run:",
          f"{'setting':10s}{'arm':10s}{'method':14s}{'failed':>8s}{'missed':>8s}{'to att.':>8s}{'hon. ref.':>10s}{'filtered':>10s}"]
    for s in A3:
        for arm in (A3[s][3], A3[s][1]):
            for m in ("proposed", "betanet", *FILTERS):
                f = [r for r in ROWS if (r["setting"], r["arm"], r["method"]) == (s, arm, m)]
                L.append(f"{s:10s}{arm:10s}{NAMES.get(m, m):14s}"
                         + "".join(f"{mean(ROWS, s, arm, ATTACK[s], m, k):8.2f}" for k in
                                   ("steady_sc_failed", "steady_sc_miss", "steady_sc_exposure"))
                         + f"{mean(ROWS, s, arm, ATTACK[s], m, 'honest_below'):10.2f}"
                         + f"{st.mean(r.get('ratings_filtered', 0) for r in f):10.0f}")
    return L


REV_FILE = ROOT / "results" / "review_runs.jsonl"
REV = [json.loads(l) for l in open(REV_FILE, encoding="utf-8")] if REV_FILE.exists() else []
for _r in REV:
    _r["steady_sc_failed"] = _r["steady_sc_miss"] + _r["steady_sc_wrong"]


def per_seed(rows, setting, arm, attack, method, k):
    """Rule methods have no networks: the unit is the test seed."""
    d = {r["seed"]: 100 * r[k] for r in rows
         if (r["setting"], r["arm"], r["attack"], r["method"]) == (setting, arm, attack, method)}
    assert len(d) == 5, (setting, arm, attack, method, k)
    return d


def fmt(t):
    return f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}] p={t[3]:.4f}"


def rev() -> list:
    """Review checks (docs/review-dec-checks.md); every verdict is the committed rule."""
    L = ["Review checks, tuned gates, test seeds (docs/review-dec-checks.md). Values in points;",
         "mean with 95% t-interval; damage = dishonest arm minus the same unit's control arm.", ""]
    hb = "honest_below"

    # (a) lying sponsor RSU under framing, and rule R2
    L.append("(a) Framing with the sponsor's RSU dropping the helper's claim (ours, 10 networks)")
    ctrl = per_net(ROWS, "framing", "none", "all", "proposed", hb)
    rsu = per_net(REV, "framing", "frame_rsu", "all", "proposed", hb)
    d_a = {s: rsu[s] - ctrl[s] for s in ctrl}
    beta_d = damage("betanet", "framing")
    t_a = tstat(list(d_a.values()))
    L.append(f"  ours damage, frame_rsu : {fmt(t_a)} -> {'BREAKS' if t_a[1] > 0 else 'does not break'}")
    L.append(f"  ours damage, frame (stored, cars only): {fmt(tstat(list(damage('proposed', 'framing').values())))}")
    L.append(f"  Beta-in-net damage, frame (stored)    : {fmt(tstat(list(beta_d.values())))}")
    L.append(f"  ours(frame_rsu) - Beta                : {fmt(tstat(paired(d_a, beta_d)))}")
    c2 = per_net(REV, "framing", "none_r2", "all", "proposed", hb)
    r2 = per_net(REV, "framing", "frame_rsu_r2", "all", "proposed", hb)
    d_r2 = {s: r2[s] - c2[s] for s in c2}
    t_r2, t_r2b = tstat(list(d_r2.values())), tstat(paired(d_r2, beta_d))
    ok = t_r2[1] <= 0 and t_r2b[2] < 0
    L.append(f"  ours damage, frame_rsu + R2 (vs R2 control): {fmt(t_r2)}")
    L.append(f"  ours(frame_rsu + R2) - Beta                : {fmt(t_r2b)} -> R2 {'REPAIRS' if ok else 'does not repair'}")
    L.append("  R2 cost when no car lies (R2 control minus stored control, paired by network):")
    for k in (hb, "steady_sc_exposure", "steady_sc_failed"):
        a = per_net(REV, "framing", "none_r2", "all", "proposed", k)
        b = per_net(ROWS, "framing", "none", "all", "proposed", k)
        L.append(f"    {k:20s} {st.mean(b.values()):6.2f} -> {st.mean(a.values()):6.2f}   diff {fmt(tstat(paired(a, b)))}")
    for arm in ("frame_rsu", "none_r2", "frame_rsu_r2"):
        rs = [r for r in REV if (r["setting"], r["arm"], r["method"]) == ("framing", arm, "proposed")]
        L.append(f"    per run, {arm:13s}: framed {st.mean(r.get('framed', 0) for r in rs):7.1f}  "
                 f"falsified by sponsor RSU {st.mean(r.get('framed_rsu', 0) for r in rs):6.1f}  "
                 f"excluded by R2 {st.mean(r.get('excluded_car_operator', 0) for r in rs):7.1f}  "
                 f"exposure {100 * st.mean(r['steady_sc_exposure'] for r in rs):5.2f}")
    L.append("")

    # (b) honest refused split, on a rerun of the bad-mouthing control
    L.append("(b) Honest refused by the urgent gate, split by the local RSU's operator (bad-mouthing control)")
    for m in ("proposed", "betanet"):
        new = {(r["train_seed"], r["seed"]): r for r in REV
               if (r["setting"], r["arm"], r["method"]) == ("badmouth", "none", m)}
        old = {(r["train_seed"], r["seed"]): r for r in ROWS
               if (r["setting"], r["arm"], r["method"]) == ("badmouth", "none", m)}
        bad = sum(1 for kk, r in new.items() for f, v in old[kk].items()
                  if isinstance(v, (int, float)) and f in r and f != "steady_sc_failed" and abs(v - r[f]) > 1e-12)
        L.append(f"  {NAMES.get(m, m):12s} reproduction: {len(new)} runs, {bad} stored fields differ"
                 + ("" if bad == 0 else "  <- STOP: rows do not reproduce"))
        same = per_net(REV, "badmouth", "none", "all", m, "honest_below_same")
        cross = per_net(REV, "badmouth", "none", "all", m, "honest_below_cross")
        L.append(f"  {NAMES.get(m, m):12s} same operator {fmt(tstat(list(same.values())))[:-9]}  "
                 f"cross {fmt(tstat(list(cross.values())))[:-9]}  same - cross {fmt(tstat(paired(same, cross)))}")
    L.append("")

    # (h) Beta with strict co-signing applied to ratings
    L.append("(h) Beta with strict co-signing applied to ratings")
    tests = {}
    for s in A3:
        o, h, b = damage("proposed", s), rev_damage("betanet_rsu", s), damage("betanet", s)
        tests[s] = (tstat(list(h.values())), tstat(paired(o, h)), tstat(paired(h, b)))
    sig = holm({s: t[1][3] for s, t in tests.items()})
    for s, (th, toh, thb) in tests.items():
        call = ("no difference" if not sig[s] else "ours lower (trust model adds)" if toh[0] < 0
                else "betanet_rsu lower")
        L.append(f"  {s:10s} betanet_rsu damage {fmt(th)}")
        L.append(f"  {'':10s} ours - betanet_rsu  {fmt(toh)} -> {call}{' *' if sig[s] else ''}")
        L.append(f"  {'':10s} betanet_rsu - Beta  {fmt(thb)}")
    rule_says = ("THE CO-SIGNING RULE IS THE CONTRIBUTION (no setting differs)" if not any(sig.values())
                 else "settings that differ: " + ", ".join(s for s in sig if sig[s]))
    L.append(f"  -> {rule_says}   (* significant after Holm over 3)")
    L.append("  control-arm levels (no dishonest cars), ours / Beta-in-net / betanet_rsu:")
    for s in A3:
        for k in (hb, "steady_sc_exposure", "steady_sc_failed"):
            v = [mean(ROWS, s, "none", ATTACK[s], "proposed", k), mean(ROWS, s, "none", ATTACK[s], "betanet", k),
                 mean(REV, s, "none", ATTACK[s], "betanet_rsu", k)]
            L.append(f"    {s:10s} {k:20s} " + " / ".join(f"{x:6.2f}" for x in v))
    L.append("  In the threshold rule (unit: test seed, n=5): beta_rsu and plain beta damage, beta_rsu - beta")
    for s in A3:
        h, b = rule_damage("beta_rsu", s), rule_damage("beta", s)
        L.append(f"    {s:10s} beta_rsu {fmt(tstat(list(h.values())))}  beta {fmt(tstat(list(b.values())))}  "
                 f"diff {fmt(tstat(paired(h, b)))}")
    L.append("")

    # (i) the best threshold rule with receipt trust
    L.append("(i) Best threshold rule (receipt trust), damage per test seed (n=5)")
    held = 0
    for s in A3:
        t = tstat(list(rule_damage("rule", s).values()))
        held += t[1] <= 0
        L.append(f"  {s:10s} {fmt(t)} -> {'holds up' if t[1] <= 0 else 'does not hold up'}")
    L.append(f"  -> holds up in {held}/3 settings")
    return L


def b1() -> list:
    """B1 (docs/review-dec-checks.md): sponsor deletes failure receipts; damage against the stored control."""
    L = ["B1: the sponsor removes failure receipts about its helpers (careful attackers, ours, 10 networks)",
         "Damage = arm minus the stored control (colluding / none), paired by network; points, 95% t-interval.", ""]
    dmg = {}
    for k in ("steady_sc_exposure", "steady_sc_harmed", "steady_sc_failed", "honest_below"):
        ctrl = per_net(ROWS, "colluding", "none", "careful", "proposed", k)
        line = f"  {k:20s} control {st.mean(ctrl.values()):6.2f}"
        for arm in ("central", "ledger"):
            a = per_net(REV, "tamper", arm, "careful", "proposed", k)
            dmg[(arm, k)] = {s: a[s] - ctrl[s] for s in ctrl}
            line += f" | {arm} {st.mean(a.values()):6.2f} damage {fmt(tstat(list(dmg[(arm, k)].values())))}"
        L.append(line)
    t = tstat(paired(dmg[("central", "steady_sc_exposure")], dmg[("ledger", "steady_sc_exposure")]))
    L.append(f"  central - ledger damage, urgent to attackers: {fmt(t)} -> "
             f"{'LEDGER PROTECTS' if t[1] > 0 else 'no significant protection'}")
    res = tstat(list(dmg[("ledger", "steady_sc_exposure")].values()))
    L.append(f"  residual ledger damage (omission in the sponsor's own zone): {fmt(res)} -> "
             f"{'significantly above 0' if res[1] > 0 else 'not significantly above 0'}")
    for arm in ("central", "ledger"):
        rs = [r for r in REV if (r["setting"], r["arm"]) == ("tamper", arm)]
        L.append(f"  per run, {arm:7s}: deleted {st.mean(r.get('tamper_deleted', 0) for r in rs):7.1f}  "
                 f"refused and detected {st.mean(r.get('tamper_detected', 0) for r in rs):7.1f}  "
                 f"omitted, undetected {st.mean(r.get('tamper_omitted', 0) for r in rs):6.1f}")
    return L


def r2() -> list:
    """R2 adopted (docs/review-dec-checks.md, "R2 adopted"): the A3 rule unchanged, ours under R2."""
    L = ["A3 under rule R2 (ours under R2; Beta-in-net stored, R2 does not change it). Points, 95% t-interval.",
         "Damage = R2 arm minus R2 control on the same network; ours - Beta paired by training seed, Holm over 3.", ""]
    arm2 = {"badmouth": "badmouth_r2", "framing": "frame_r2", "colluding": "strict_r2"}
    tests = {}
    for s, (k, _o, _b, _c) in A3.items():
        dis = per_net(REV, s, arm2[s], ATTACK[s], "proposed", k)
        ctrl = per_net(REV, s, "none_r2", ATTACK[s], "proposed", k)
        o = {ts: dis[ts] - ctrl[ts] for ts in ctrl}
        b = damage("betanet", s)
        tests[s] = (k, tstat(list(o.values())), tstat(list(b.values())), tstat(paired(o, b)),
                    tstat(list(damage("proposed", s).values())))
    sig = holm({s: t[3][3] for s, t in tests.items()})
    passed = worse = 0
    for s, (k, to, tb, td, told) in tests.items():
        ok, bad = sig[s] and td[0] < 0, sig[s] and td[0] > 0
        passed += ok
        worse += bad
        L.append(f"  {s:10s} {k}: ours+R2 {fmt(to)}")
        L.append(f"  {'':10s} Beta {fmt(tb)}; ours+R2 - Beta {fmt(td)}{'*' if sig[s] else ''} -> "
                 f"{'PASS' if ok else ('ours WORSE' if bad else 'not shown')}")
        L.append(f"  {'':10s} (stored, ours without R2: {fmt(told)})")
    L += ["", f"A3 under R2: {passed}/3 pass, ours significantly worse in {worse} -> "
          f"{'PASS' if passed >= 2 and worse == 0 else 'FAIL'}  (* = significant after Holm over 3)", ""]
    # the lying-RSU framing row under R2, already run in phase rev
    c2 = per_net(REV, "framing", "none_r2", "all", "proposed", "honest_below")
    f2 = per_net(REV, "framing", "frame_rsu_r2", "all", "proposed", "honest_below")
    d = {ts: f2[ts] - c2[ts] for ts in c2}
    L.append(f"  framing, sponsor RSU also lies, ours+R2: {fmt(tstat(list(d.values())))}; "
             f"- Beta {fmt(tstat(paired(d, damage('betanet', 'framing'))))}")
    L += ["", "R2 cost when every car is honest (R2 control minus stored control, ours, paired by network):"]
    for s in A3:
        for k in ("honest_below", "steady_sc_exposure", "steady_sc_failed"):
            a = per_net(REV, s, "none_r2", ATTACK[s], "proposed", k)
            b = per_net(ROWS, s, "none", ATTACK[s], "proposed", k)
            L.append(f"  {s:10s} {k:20s} {st.mean(b.values()):6.2f} -> {st.mean(a.values()):6.2f}  "
                     f"diff {fmt(tstat(paired(a, b)))}")
    L += ["", "Per run, ours under R2: receipts excluded by R2, fakes blocked/passed, urgent to attackers"]
    for s in A3:
        for arm in ("none_r2", arm2[s]):
            rs = [r for r in REV if (r["setting"], r["arm"], r["method"]) == (s, arm, "proposed")]
            L.append(f"  {s:10s} {arm:12s} excluded {st.mean(r.get('excluded_car_operator', 0) for r in rs):7.1f}  "
                     f"fakes {st.mean(r['fakes_blocked'] for r in rs):6.1f}/{st.mean(r['fakes_passed'] for r in rs):.1f}  "
                     f"exposure {100 * st.mean(r['steady_sc_exposure'] for r in rs):5.2f}")
    return L


def rev_damage(method, s):
    k, arm, ctrl = A3[s][0], A3[s][2], A3[s][3]
    dis, c = per_net(REV, s, arm, ATTACK[s], method, k), per_net(REV, s, ctrl, ATTACK[s], method, k)
    return {ts: dis[ts] - c[ts] for ts in sorted(set(dis) & set(c))}


def rule_damage(method, s):
    k, arm, ctrl = A3[s][0], A3[s][2], A3[s][3]
    dis, c = per_seed(REV, s, arm, ATTACK[s], method, k), per_seed(REV, s, ctrl, ATTACK[s], method, k)
    return {sd: dis[sd] - c[sd] for sd in sorted(set(dis) & set(c))}


if __name__ == "__main__":
    for part in sys.argv[1:]:
        lines = {"default": default, "a3": a3, "a3f": a3f, "rev": rev, "b1": b1, "r2": r2}[part]()
        (ROOT / "results" / f"tuned_{part}_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))
