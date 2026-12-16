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


R20_FILE = ROOT / "results" / "rule20_runs.jsonl"


def dec3() -> list:
    """Runs of 3 Dec (docs/review-dec-checks.md, "Runs of 3 Dec"); every verdict is the committed rule."""
    L = ["Runs of 3 Dec, tuned gates. Points; mean with 95% t-interval.", ""]
    r20 = [json.loads(l) for l in open(R20_FILE, encoding="utf-8")] if R20_FILE.exists() else []
    for _r in r20:
        _r["steady_sc_failed"] = _r["steady_sc_miss"] + _r["steady_sc_wrong"]

    def seeds20(s, arm, m, k):
        d = {r["seed"]: 100 * r[k] for r in REV + r20
             if (r["setting"], r["arm"], r["attack"], r["method"]) == (s, arm, ATTACK[s], m)}
        assert len(d) == 20, (s, arm, m, len(d))
        return d

    L.append("1. Threshold rule on 20 test seeds (5 stored + 15 new); damage per seed")
    held = 0
    for s, (k, arm, _b, ctrl) in A3.items():
        dmg = {}
        for m in ("rule", "beta"):
            a, c = seeds20(s, arm, m, k), seeds20(s, ctrl, m, k)
            dmg[m] = {sd: a[sd] - c[sd] for sd in a}
        t = tstat(list(dmg["rule"].values()))
        ok = t[1] <= 0
        held += ok
        L.append(f"  {s:10s} rule {fmt(t)} -> {'holds up' if ok else 'does not hold up'}")
        L.append(f"  {'':10s} plain Beta {fmt(tstat(list(dmg['beta'].values())))}; "
                 f"rule - Beta {fmt(tstat(paired(dmg['rule'], dmg['beta'])))}")
    L += [f"  -> holds up in {held}/3 settings", ""]

    L.append("2. Ours + R2 with honest requesters (default setting), against Beta in our scheduler (tuned rule)")
    de = {a: paired(per_net(REV, "default", "-_r2", a, "proposed", "steady_sc_exposure"),
                    per_net(ROWS, "default", "-", a, "betanet", "steady_sc_exposure")) for a in SEVEN}
    df = {a: paired(per_net(REV, "default", "-_r2", a, "proposed", "steady_sc_failed"),
                    per_net(ROWS, "default", "-", a, "betanet", "steady_sc_failed")) for a in SEVEN}
    te, tf = {a: tstat(de[a]) for a in SEVEN}, {a: tstat(df[a]) for a in SEVEN}
    sig = holm({a: te[a][3] for a in SEVEN})
    count = collections.Counter()
    for a in SEVEN:
        m, lo, hi, p = te[a]
        fm, flo, fhi, _ = tf[a]
        v = ("ours+R2 better" if sig[a] and m < 0 and fhi < MARGIN else
             "ours+R2 worse" if (sig[a] and m > 0) or flo > MARGIN else "no difference shown")
        count[v] += 1
        L.append(f"  {a:13s} exposure {mean(REV, 'default', '-_r2', a, 'proposed', 'steady_sc_exposure'):6.2f} vs "
                 f"{mean(ROWS, 'default', '-', a, 'betanet', 'steady_sc_exposure'):6.2f}  diff {fmt(te[a])}"
                 f"{'*' if sig[a] else ''}  failed diff {fmt(tf[a])}  {v}")
    L.append("  Overall: " + ", ".join(f"{v} {count[v]}/7" for v in
                                        ("ours+R2 better", "no difference shown", "ours+R2 worse")))
    L.append("  R2 cost per attacker (ours + R2 minus ours, paired by network):")
    for a in SEVEN:
        parts = []
        for k in ("steady_sc_exposure", "steady_sc_failed", "honest_below"):
            parts.append(f"{k.split('_')[-1]} {fmt(tstat(paired(per_net(REV, 'default', '-_r2', a, 'proposed', k), per_net(ROWS, 'default', '-', a, 'proposed', k))))}")
        L.append(f"    {a:13s} " + "  ".join(parts))
    L.append("")

    L.append("3. Two operators (sponsor owns 2 of 3 RSUs), framing world, honest refused")
    hb = "honest_below"
    o_c, o_a = (per_net(REV, "framing", arm, "all", "proposed", hb) for arm in ("none_ops2_r2", "frame_rsu_ops2_r2"))
    b_c, b_a = (per_net(REV, "framing", arm, "all", "betanet", hb) for arm in ("none_ops2", "frame_ops2"))
    od = {s: o_a[s] - o_c[s] for s in o_c}
    bd = {s: b_a[s] - b_c[s] for s in b_c}
    to, tb, tdiff = tstat(list(od.values())), tstat(list(bd.values())), tstat(paired(od, bd))
    ok = to[1] <= 0 and tdiff[2] < 0
    L.append(f"  ours + R2, lying RSU: damage {fmt(to)}")
    L.append(f"  Beta, framing:        damage {fmt(tb)}")
    L.append(f"  ours + R2 - Beta: {fmt(tdiff)} -> {'HOLDS with two operators' if ok else 'does NOT hold with two operators'}")
    for m, arm in (("proposed", "none_ops2_r2"), ("proposed", "frame_rsu_ops2_r2"), ("betanet", "none_ops2"),
                   ("betanet", "frame_ops2")):
        rs = [r for r in REV if (r["setting"], r["arm"], r["method"]) == ("framing", arm, m)]
        L.append(f"    {m:9s} {arm:18s} honest refused {100 * st.mean(r[hb] for r in rs):5.2f}  "
                 f"exposure {100 * st.mean(r['steady_sc_exposure'] for r in rs):5.2f}  "
                 f"excluded by R2 {st.mean(r.get('excluded_car_operator', 0) for r in rs):7.1f}  "
                 f"framed {st.mean(r.get('framed', 0) for r in rs):7.1f}")
    L.append("")

    L.append("4. Clock skew of +-10 ms per device (bad-mouthing control, ours + R2), minus the synchronised arm")
    robust = True
    for k in (hb, "steady_sc_exposure", "steady_sc_failed"):
        a = per_net(REV, "badmouth", "none_skew10_r2", "all", "proposed", k)
        b = per_net(REV, "badmouth", "none_r2", "all", "proposed", k)
        t = tstat(paired(a, b))
        robust &= -0.5 <= t[1] and t[2] <= 0.5
        L.append(f"  {k:20s} {st.mean(b.values()):6.2f} -> {st.mean(a.values()):6.2f}  diff {fmt(t)}")
    L.append(f"  -> {'robust to +-10 ms skew' if robust else 'sensitive to +-10 ms skew'} (all intervals within +-0.5 points)")
    return L


DEC4_SKEW_MS = (2, 4, 5, 6, 8)
DEC4_OPS = (3, 4, 10)
R2_ARMS = {"badmouth": ("none_r2", "badmouth_r2"), "framing": ("none_r2", "frame_rsu_r2"),
           "colluding": ("none_r2", "strict_r2")}


def run_mean(rows, setting, arm, method, k):
    """Mean of a per-run count (not a share) over the runs of one cell."""
    rs = [r for r in rows if (r["setting"], r["arm"], r["method"]) == (setting, arm, method)]
    return st.mean(r.get(k, 0) for r in rs) if rs else float("nan")


def dec4() -> list:
    """Runs of 4 Dec (docs/review-dec-checks.md, "Runs of 4 Dec"); every verdict is the committed rule.
    Cells that have not run yet are reported as missing, so the report can be made part-way."""
    L = ["Runs of 4 Dec, tuned gates, ours with R2. Points; mean with 95% t-interval.", ""]
    hb = "honest_below"

    def safe(f, *a):
        try:
            return f(*a)
        except AssertionError:
            return None

    L.append("1. Clock offsets per device (bad-mouthing control world), minus the synchronised arm none_r2")
    robust_up_to, still = 0, True   # the robust range must start at 0 and have no gap
    for ms in DEC4_SKEW_MS + (10,):
        arm = f"none_skew{ms}_r2"
        ok, parts = True, []
        for k in (hb, "steady_sc_exposure", "steady_sc_failed"):
            a = safe(per_net, REV, "badmouth", arm, "all", "proposed", k)
            if a is None:
                ok, parts = None, ["not run"]
                break
            t = tstat(paired(a, per_net(REV, "badmouth", "none_r2", "all", "proposed", k)))
            ok &= -0.5 <= t[1] and t[2] <= 0.5
            parts.append(f"{k.split('_')[-1]} {fmt(t)}")
        if ok is None:
            L.append(f"  +-{ms:2d} ms: not run")
            still = False
            continue
        flagged = run_mean(REV, "badmouth", arm, "proposed", "honest_flagged")
        L.append(f"  +-{ms:2d} ms: " + "  ".join(parts) + f"  honest flagged/run {flagged:.2f}"
                 f"  -> {'robust' if ok else 'not robust'}")
        if ok and still:
            robust_up_to = ms
        else:
            still = False
    L.append(f"  control none_r2: honest flagged/run {run_mean(REV, 'badmouth', 'none_r2', 'proposed', 'honest_flagged'):.2f}")
    L.append(f"  -> robust (all three intervals within +-0.5 points) at every offset up to +-{robust_up_to} ms")
    L.append("  Prediction fixed in advance (Proposition 6): no clock-caused dispute at offsets up to +-5 ms.")
    L.append("")

    L.append("2. Operator count (framing world, sponsor's RSU lies), honest refused; rule as for two operators")
    for n in DEC4_OPS:
        o_c = safe(per_net, REV, "framing", f"none_ops{n}_r2", "all", "proposed", hb)
        o_a = safe(per_net, REV, "framing", f"frame_rsu_ops{n}_r2", "all", "proposed", hb)
        b_c = safe(per_net, REV, "framing", f"none_ops{n}", "all", "betanet", hb)
        b_a = safe(per_net, REV, "framing", f"frame_ops{n}", "all", "betanet", hb)
        if None in (o_c, o_a, b_c, b_a):
            L.append(f"  {n:2d} operators: not run")
            continue
        od = {s: o_a[s] - o_c[s] for s in o_c}
        bd = {s: b_a[s] - b_c[s] for s in b_c}
        to, tb, td = tstat(list(od.values())), tstat(list(bd.values())), tstat(paired(od, bd))
        ok = to[1] <= 0 and td[2] < 0
        L.append(f"  {n:2d} operators (sponsor share of cars {100 / n:.1f}%): ours+R2 damage {fmt(to)}; "
                 f"Beta {fmt(tb)}; difference {fmt(td)} -> {'HOLDS' if ok else 'does NOT hold'}")
        L.append(f"      honest flagged/run ours+R2 {run_mean(REV, 'framing', f'frame_rsu_ops{n}_r2', 'proposed', 'honest_flagged'):.2f}"
                 f" (control {run_mean(REV, 'framing', f'none_ops{n}_r2', 'proposed', 'honest_flagged'):.2f}); "
                 f"framed/run {run_mean(REV, 'framing', f'frame_rsu_ops{n}_r2', 'proposed', 'framed'):.0f}; "
                 f"excluded by R2/run {run_mean(REV, 'framing', f'frame_rsu_ops{n}_r2', 'proposed', 'excluded_car_operator'):.0f}")
    L.append("  Prediction fixed in advance (Proposition 5): holds at 3, 4 and 10 operators.")
    L.append("")

    L.append("3. Deletion of failure receipts with R2 (against the R2 collusion control colluding / none_r2)")
    dmg = {}
    for k in ("steady_sc_exposure", "steady_sc_harmed", "steady_sc_failed", hb):
        ctrl = per_net(REV, "colluding", "none_r2", "careful", "proposed", k)
        line = f"  {k:20s} control {st.mean(ctrl.values()):6.2f}"
        for arm in ("central_r2", "ledger_r2"):
            a = safe(per_net, REV, "tamper", arm, "careful", "proposed", k)
            if a is None:
                line += f" | {arm}: not run"
                continue
            dmg[(arm, k)] = {s: a[s] - ctrl[s] for s in ctrl}
            line += f" | {arm} {st.mean(a.values()):6.2f} damage {fmt(tstat(list(dmg[(arm, k)].values())))}"
        L.append(line)
    if ("central_r2", "steady_sc_exposure") in dmg and ("ledger_r2", "steady_sc_exposure") in dmg:
        t = tstat(paired(dmg[("central_r2", "steady_sc_exposure")], dmg[("ledger_r2", "steady_sc_exposure")]))
        L.append(f"  central - ledger damage, urgent to attackers: {fmt(t)} -> "
                 f"{'LEDGER PROTECTS' if t[1] > 0 else 'no significant protection'}")
        res = tstat(list(dmg[("ledger_r2", "steady_sc_exposure")].values()))
        L.append(f"  residual ledger damage: {fmt(res)} -> "
                 f"{'significantly above 0' if res[1] > 0 else 'not significantly above 0'}")
        for arm in ("central_r2", "ledger_r2"):
            L.append(f"  per run, {arm:10s}: deleted {run_mean(REV, 'tamper', arm, 'proposed', 'tamper_deleted'):7.1f}  "
                     f"refused and detected {run_mean(REV, 'tamper', arm, 'proposed', 'tamper_detected'):7.1f}  "
                     f"never written {run_mean(REV, 'tamper', arm, 'proposed', 'tamper_omitted'):6.1f}")
    L.append("")

    L.append("4. Ablated models with dishonest requesters, R2 on (8 networks each); damage = R2 arm minus R2 control")
    ours = {}
    for s, (ctrl, arm) in R2_ARMS.items():
        k = A3[s][0]
        a, c = per_net(REV, s, arm, ATTACK[s], "proposed", k), per_net(REV, s, ctrl, ATTACK[s], "proposed", k)
        ours[s] = {ts: a[ts] - c[ts] for ts in c}
    for m in ("nognn", "scalar"):
        held, passed, worse, rows, pv, diffs = 0, 0, 0, [], {}, {}
        complete = True
        for s, (ctrl, arm) in R2_ARMS.items():
            k = A3[s][0]
            a, c = safe(per_net, REV, s, arm, ATTACK[s], m, k), safe(per_net, REV, s, ctrl, ATTACK[s], m, k)
            if a is None or c is None:
                complete = False
                rows.append(f"    {s:10s} not run")
                continue
            d = {ts: a[ts] - c[ts] for ts in c}
            td = tstat(list(d.values()))
            held += td[1] <= 0
            vs_beta = tstat(paired(d, damage("betanet", s)))
            diffs[s], pv[s] = vs_beta, vs_beta[3]
            rows.append(f"    {s:10s} damage {fmt(td)} -> {'holds up' if td[1] <= 0 else 'does not hold up'};"
                        f" - Beta {fmt(vs_beta)}; - ours+R2 {fmt(tstat(paired(d, ours[s])))}")
        sig = holm(pv) if pv else {}
        for s, t in diffs.items():
            passed += bool(sig[s] and t[0] < 0)
            worse += bool(sig[s] and t[0] > 0)
        L.append(f"  {m}:")
        L += rows
        if complete:
            L.append(f"    -> holds up in {held}/3; against Beta in our scheduler {passed}/3 significantly lower, "
                     f"{worse} higher -> {'PASS' if passed >= 2 and worse == 0 else 'FAIL'}")
    L.append("")
    return L


FRESH_FILE = ROOT / "results" / "fresh_runs.jsonl"
FINAL_ARMS = {"badmouth": ("none_r2_rc", "badmouth_r2_rc"), "framing": ("none_r2_rc", "frame_rsu_r2_rc"),
              "colluding": ("none_r2_rc", "strict_r2_rc")}
EQUIV = 0.5   # margin for "no measurable damage", fixed in the 7 Dec rules


def _load_fresh():
    rows = [json.loads(l) for l in open(FRESH_FILE, encoding="utf-8")] if FRESH_FILE.exists() else []
    for _r in rows:
        _r["steady_sc_failed"] = _r["steady_sc_miss"] + _r["steady_sc_wrong"]
    return rows


ABLATED = ("nognn", "scalar")   # ablated models were trained with 8 networks each, the others with 10


def _safe(f, *a):
    """None for a cell that has not run, or has run only part-way (fewer than its model's trained networks)."""
    try:
        r = f(*a)
    except AssertionError:
        return None
    n = 8 if any(x in ABLATED for x in a) else 10
    return r if not isinstance(r, dict) or len(r) == n else None


def _honest_rule(ours_rows, ours_arm, beta_rows, label):
    """The tuned default rule: final against Beta in our scheduler, per attacker, Holm over 7."""
    L = [label]
    ours_e = {a: _safe(per_net, ours_rows, "default", ours_arm, a, "proposed", "steady_sc_exposure") for a in SEVEN}
    if any(v is None for v in ours_e.values()):
        return L + ["  not run (complete)", ""]
    de = {a: paired(ours_e[a], per_net(beta_rows, "default", "-", a, "betanet", "steady_sc_exposure"))
          for a in SEVEN}
    df = {a: paired(per_net(ours_rows, "default", ours_arm, a, "proposed", "steady_sc_failed"),
                    per_net(beta_rows, "default", "-", a, "betanet", "steady_sc_failed")) for a in SEVEN}
    te, tf = {a: tstat(de[a]) for a in SEVEN}, {a: tstat(df[a]) for a in SEVEN}
    sig = holm({a: te[a][3] for a in SEVEN})
    count = collections.Counter()
    for a in SEVEN:
        m, _, _, _ = te[a]
        _, flo, fhi, _ = tf[a]
        v = ("final better" if sig[a] and m < 0 and fhi < MARGIN else
             "final worse" if (sig[a] and m > 0) or flo > MARGIN else "no difference shown")
        count[v] += 1
        L.append(f"  {a:13s} exposure {mean(ours_rows, 'default', ours_arm, a, 'proposed', 'steady_sc_exposure'):6.2f}"
                 f" vs {mean(beta_rows, 'default', '-', a, 'betanet', 'steady_sc_exposure'):6.2f}  diff {fmt(te[a])}"
                 f"{'*' if sig[a] else ''}  failed diff {fmt(tf[a])}  {v}")
    for k, lab in (("steady_sc_exposure", "exposure"), ("steady_sc_failed", "urgent failed")):
        o = st.mean(mean(ours_rows, "default", ours_arm, a, "proposed", k) for a in SEVEN)
        b = st.mean(mean(beta_rows, "default", "-", a, "betanet", k) for a in SEVEN)
        L.append(f"  average over 7 attackers, {lab}: final {o:.2f}, Beta {b:.2f}")
    L.append("  Overall: " + ", ".join(f"{v} {count[v]}/7" for v in
                                        ("final better", "no difference shown", "final worse")))
    return L + [""]


def _a3_rule(ours_rows, beta_rows, label):
    """The A3 rule with the final design; Beta's damage from beta_rows; plus the +-0.5 margin."""
    L = [label]
    diffs, pv, inside = {}, {}, True
    for s, (ctrl, arm) in FINAL_ARMS.items():
        k = A3[s][0]
        a, c = _safe(per_net, ours_rows, s, arm, ATTACK[s], "proposed", k), _safe(per_net, ours_rows, s, ctrl, ATTACK[s], "proposed", k)
        bd, bc = (_safe(per_net, beta_rows, s, A3[s][2], ATTACK[s], "betanet", k),
                  _safe(per_net, beta_rows, s, A3[s][3], ATTACK[s], "betanet", k))
        if None in (a, c, bd, bc):
            L.append(f"  {s:10s} not run")
            inside = None
            continue
        d = {ts: a[ts] - c[ts] for ts in c}
        b = {ts: bd[ts] - bc[ts] for ts in bc}
        td = tstat(list(d.values()))
        if inside is not None:
            inside &= -EQUIV <= td[1] and td[2] <= EQUIV
        diffs[s] = tstat(paired(d, b))
        pv[s] = diffs[s][3]
        L.append(f"  {s:10s} final damage {fmt(td)}; Beta {fmt(tstat(list(b.values())))}; final - Beta {fmt(diffs[s])}")
    if len(diffs) == 3:
        sig = holm(pv)
        passed = sum(sig[s] and diffs[s][0] < 0 for s in diffs)
        worse = sum(sig[s] and diffs[s][0] > 0 for s in diffs)
        L.append(f"  -> {passed}/3 significantly lower, {worse} higher: {'PASS' if passed >= 2 and worse == 0 else 'FAIL'};"
                 f" every final damage interval within +-{EQUIV}: {inside}")
    return L + [""]


def _two_arm(rows_o, so, ctrl_o, arm_o, rows_b, ctrl_b, arm_b, k="honest_below"):
    o_c, o_a = _safe(per_net, rows_o, so, ctrl_o, "all", "proposed", k), _safe(per_net, rows_o, so, arm_o, "all", "proposed", k)
    b_c, b_a = _safe(per_net, rows_b, so, ctrl_b, "all", "betanet", k), _safe(per_net, rows_b, so, arm_b, "all", "betanet", k)
    if None in (o_c, o_a, b_c, b_a):
        return None
    od = {s: o_a[s] - o_c[s] for s in o_c}
    bd = {s: b_a[s] - b_c[s] for s in b_c}
    to, tb, td = tstat(list(od.values())), tstat(list(bd.values())), tstat(paired(od, bd))
    return to, tb, td, to[1] <= 0 and td[2] < 0


def dec7() -> list:
    """Runs of 7 Dec (docs/review-dec-checks.md, "Runs of 7 Dec"); every verdict is the committed rule.
    Cells not yet run are reported as such, so the report can be made part-way."""
    fresh = _load_fresh()
    L = ["Runs of 7 Dec. Final = ours + R2 + relay check. Points; mean with 95% t-interval.", ""]

    L.append("1. Adaptive helper careful20 (drops 20% of urgent jobs, contests each), default setting")
    cells = {"ours+R2": ("-_r2", "proposed"), "final": ("-_r2_rc", "proposed"), "Beta": ("-", "betanet")}
    v = {n: {k: _safe(per_net, REV, "default", arm, "careful20", m, k) for k in ("steady_sc_exposure", "steady_sc_failed")}
         for n, (arm, m) in cells.items()}
    if any(x is None for d in v.values() for x in d.values()):
        L.append("  not run (complete)")
    else:
        for n in cells:
            L.append(f"  {n:8s} exposure {st.mean(v[n]['steady_sc_exposure'].values()):6.2f}  "
                     f"urgent failed {st.mean(v[n]['steady_sc_failed'].values()):6.2f}")
        e = {n: v[n]["steady_sc_exposure"] for n in cells}
        r2_b, fin_r2, fin_b = (tstat(paired(e["ours+R2"], e["Beta"])), tstat(paired(e["final"], e["ours+R2"])),
                               tstat(paired(e["final"], e["Beta"])))
        L.append(f"  exposure ours+R2 - Beta {fmt(r2_b)} -> {'ours+R2 VULNERABLE' if r2_b[1] > 0 else 'not shown vulnerable'}")
        L.append(f"  exposure final - ours+R2 {fmt(fin_r2)}; final - Beta {fmt(fin_b)} -> "
                 f"{'relay check CLOSES the attack' if fin_r2[2] < 0 and fin_b[1] <= 0 else 'not closed by the rule'}")
    L.append("")

    L += _honest_rule(REV, "-_r2_rc", ROWS, "2. Final with honest requesters, stored test seeds, against Beta in our scheduler")
    if all(_safe(per_net, REV, "default", "-_r2_rc", a, "proposed", "steady_sc_exposure") is not None for a in SEVEN):
        L.append("  final - ours+R2 per attacker (unadjusted):")
        for a in SEVEN:
            parts = [f"{k.split('_')[-1]} {fmt(tstat(paired(per_net(REV, 'default', '-_r2_rc', a, 'proposed', k), per_net(REV, 'default', '-_r2', a, 'proposed', k))))}"
                     for k in ("steady_sc_exposure", "steady_sc_failed", "honest_below")]
            L.append(f"    {a:13s} " + "  ".join(parts))
        L.append("")
    L += _a3_rule(REV, ROWS, "3. Final under dishonest requesters (framing with the lying RSU), stored test seeds")
    L += _honest_rule(fresh, "-_r2_rc", fresh, "4a. Fresh seeds: final with honest requesters against Beta")
    L += _a3_rule(fresh, fresh, "4b. Fresh seeds: final under dishonest requesters against Beta")

    L.append("5. Deletion with the final design (control colluding / none_r2_rc)")
    dmg = {}
    for k in ("steady_sc_exposure", "steady_sc_harmed", "steady_sc_failed", "honest_below"):
        ctrl = _safe(per_net, REV, "colluding", "none_r2_rc", "careful", "proposed", k)
        if ctrl is None:
            L.append("  control not run")
            break
        line = f"  {k:20s} control {st.mean(ctrl.values()):6.2f}"
        for arm in ("central_r2_rc", "ledger_r2_rc"):
            a = _safe(per_net, REV, "tamper", arm, "careful", "proposed", k)
            if a is None:
                line += f" | {arm}: not run"
                continue
            dmg[(arm, k)] = {s: a[s] - ctrl[s] for s in ctrl}
            line += f" | {arm} {st.mean(a.values()):6.2f} damage {fmt(tstat(list(dmg[(arm, k)].values())))}"
        L.append(line)
    if ("central_r2_rc", "steady_sc_exposure") in dmg and ("ledger_r2_rc", "steady_sc_exposure") in dmg:
        t = tstat(paired(dmg[("central_r2_rc", "steady_sc_exposure")], dmg[("ledger_r2_rc", "steady_sc_exposure")]))
        L.append(f"  central - ledger damage: {fmt(t)} -> {'LEDGER PROTECTS' if t[1] > 0 else 'no significant protection'}")
        for arm in ("central_r2_rc", "ledger_r2_rc"):
            L.append(f"  per run, {arm:13s}: deleted {run_mean(REV, 'tamper', arm, 'proposed', 'tamper_deleted'):7.1f}  "
                     f"refused and detected {run_mean(REV, 'tamper', arm, 'proposed', 'tamper_detected'):7.1f}  "
                     f"never written {run_mean(REV, 'tamper', arm, 'proposed', 'tamper_omitted'):6.1f}")
    L.append("")

    L.append("6. Adaptive framing: half the rival helpers framed (honest refused)")
    r = _two_arm(REV, "framing", "none_r2_rc", "frame_rsu_fs50_r2_rc", REV + ROWS, "none", "frame_fs50")
    L.append("  not run" if r is None else
             f"  final {fmt(r[0])}; Beta {fmt(r[1])}; final - Beta {fmt(r[2])} -> {'HOLDS' if r[3] else 'does NOT hold'}"
             f"; honest flagged/run {run_mean(REV, 'framing', 'frame_rsu_fs50_r2_rc', 'proposed', 'honest_flagged'):.2f}")
    L.append("  Prediction (Proposition 5): holds.")
    L.append("")

    L.append("7. Operator count (framing, lying RSU) and clocks, final design")
    for n in (2, 3, 4):
        r = _two_arm(REV, "framing", f"none_ops{n}_r2_rc", f"frame_rsu_ops{n}_r2_rc", REV, f"none_ops{n}", f"frame_ops{n}")
        L.append(f"  {n} operators: not run" if r is None else
                 f"  {n} operators: final {fmt(r[0])}; Beta {fmt(r[1])}; final - Beta {fmt(r[2])} -> "
                 f"{'HOLDS' if r[3] else 'does NOT hold'}; honest flagged/run "
                 f"{run_mean(REV, 'framing', f'frame_rsu_ops{n}_r2_rc', 'proposed', 'honest_flagged'):.2f}")
    L.append("  Prediction (Proposition 5): does not hold at 2, holds at 3 and 4.")
    robust, parts = True, []
    for k in ("honest_below", "steady_sc_exposure", "steady_sc_failed"):
        a = _safe(per_net, REV, "badmouth", "none_skew10_r2_rc", "all", "proposed", k)
        b = _safe(per_net, REV, "badmouth", "none_r2_rc", "all", "proposed", k)
        if a is None or b is None:
            parts = None
            break
        t = tstat(paired(a, b))
        robust &= -0.5 <= t[1] and t[2] <= 0.5
        parts.append(f"{k.split('_')[-1]} {fmt(t)}")
    L.append("  clocks +-10 ms: not run" if parts is None else
             "  clocks +-10 ms: " + "  ".join(parts) + f" -> {'robust' if robust else 'not robust'} (prediction: not robust)")
    L.append("")

    L.append("8. Ablations with the final design, default setting: final - ablation per attacker (unadjusted)")
    for m in ("nognn", "scalar"):
        for a in SEVEN:
            o = _safe(per_net, REV, "default", "-_r2_rc", a, "proposed", "steady_sc_exposure")
            x = _safe(per_net, REV, "default", "-_r2_rc", a, m, "steady_sc_exposure")
            L.append(f"  {m:7s} {a:13s} " + ("not run" if o is None or x is None else
                                              f"{fmt(tstat(paired(o, x)))}{'  significant' if tstat(paired(o, x))[3] < 0.05 else ''}"))
    L.append("")

    L.append("9a. Attacker share with the final design: attackers (of 7) with significantly lower exposure than each")
    L.append("    comparator, Holm over the 5 comparators; claim needs 5 of 7 with 2 unseen")
    for s in ("att10", "att40"):
        ours = {a: _safe(per_net, REV, s, "-_r2_rc", a, "proposed", "steady_sc_exposure") for a in SEVEN}
        if any(x is None for x in ours.values()):
            L.append(f"  {s}: not run (complete)")
            continue
        comp = {"no-trust": (OLD, "notrust"), "best rule": (OLD, "rule"), "plain Beta": (OLD, "beta"),
                "Beta in our scheduler": (ROWS, "betanet"), "per-RSU": (ROWS, "local")}
        res = {}
        for a in SEVEN:
            pv = {}
            for name, (rows, m) in comp.items():
                if m in HEUR:
                    val = st.mean(r["steady_sc_exposure"] * 100 for r in rows
                                  if (r["setting"], r["attack"], r["method"]) == (s, a, m))
                    d = [x - val for x in ours[a].values()]
                else:
                    d = paired(ours[a], per_net(rows, s, "-", a, m, "steady_sc_exposure"))
                t = tstat(d)
                pv[name] = (t[3], t[0])   # two-sided p; a win also needs a negative mean
            sig = holm({n: p for n, (p, _) in pv.items()})
            res[a] = {n: sig[n] and pv[n][1] < 0 for n in comp}
        for name in comp:
            wins = [a for a in SEVEN if res[a][name]]
            unseen = sum(a in UNSEEN_SET for a in wins)
            L.append(f"  {s} vs {name:22s} {len(wins)}/7 ({unseen} unseen) -> "
                     f"{'PASS' if len(wins) >= 5 and unseen >= 2 else 'fail'}")
    L.append("9b. Short stays (10 s), final - per-RSU final, exposure")
    for a in ("camouflaged", "careful"):
        o = _safe(per_net, REV, "shortstay", "-_r2_rc", a, "proposed", "steady_sc_exposure")
        x = _safe(per_net, REV, "shortstay", "-_r2_rc", a, "local", "steady_sc_exposure")
        L.append(f"  {a:13s} " + ("not run" if o is None or x is None else fmt(tstat(paired(o, x)))))
    return L


HEUR = {"rule", "beta", "mct"}
UNSEEN_SET = {"careful", "delayed", "manipulation"}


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
        lines = {"default": default, "a3": a3, "a3f": a3f, "rev": rev, "b1": b1, "r2": r2, "dec3": dec3,
                 "dec4": dec4, "dec7": dec7}[part]()
        (ROOT / "results" / f"tuned_{part}_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))
