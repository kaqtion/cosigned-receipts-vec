"""Probe of fixes F1 and F2 (docs/assessment-27nov.md), validation seeds only, test-time on the saved
Stage 2 networks. The rule for a positive sign is fixed in docs/probe-f1f2.md before this runs.

  F1  the learned scheduler also routes the reserved best-effort share to the least-known helper (D-07)
  F2  ours: Beta update per dimension over the receipt evidence (trust model "receipt_beta")

Arms: ours (as is, F1, F1+F2), Beta inside our scheduler (as is, F1).
Attackers: careful (the risk case for both fixes) and camouflaged (a training-mix liar).
2 networks per method x 5 validation seeds -> 100 runs.

    python -u -m experiments.probe_f1f2            # run (resumes), then report
    python -u -m experiments.probe_f1f2 --report
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

from experiments.phase15_lust_all import EVAL_HORIZON
from experiments.step2_main import TRAIN_SEEDS, load_net, setting_cfg, simulate
from verisched.traces import LUST_TRAIN

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "probe_f1f2_runs.jsonl"
REPORT = ROOT / "results" / "probe_f1f2_report.txt"
VAL_SEEDS = (141000, 142000, 143000, 144000, 145000)
NETS = TRAIN_SEEDS[:2]
ATTACKS = ("careful", "camouflaged")
ARMS = {"proposed": ("base", "F1", "F1+F2"), "betanet": ("base", "F1")}
WORKERS = 10


def variant(cfg, arm: str):
    if "F1" in arm:
        cfg = replace(cfg, learned_probation=True)
    if "F2" in arm:
        cfg = replace(cfg, trust=replace(cfg.trust, model="receipt_beta"))
    return cfg


def job(j) -> list:
    import torch
    torch.set_num_threads(1)
    method, arm, attack, train_seed = j
    net = load_net(method, train_seed)
    rows = []
    for seed in VAL_SEEDS:
        cfg = variant(setting_cfg("default", "-", attack, method, window=LUST_TRAIN), arm)
        cfg = replace(cfg.with_seed(seed), horizon_s=EVAL_HORIZON)
        r = simulate("default", "-", attack, method, cfg, net, seed, train_seed)
        rows.append({"method": method, "arm": arm, "attack": attack, "train_seed": train_seed, "seed": seed,
                     **{k: r[k] for k in ("honest_below", "steady_sc_exposure", "steady_sc_miss",
                                          "steady_sc_wrong", "steady_best_effort_miss", "steady_efficiency_miss")
                        if k in r}})
    return rows


def all_jobs():
    return [(m, a, att, ts) for m, arms in ARMS.items() for a in arms for att in ATTACKS for ts in NETS]


def mean(rows, method, arm, attack, k):
    """Unit: one network averaged over its seeds; value: mean over networks (percent)."""
    per = []
    for ts in NETS:
        v = [r[k] for r in rows if (r["method"], r["arm"], r["attack"], r["train_seed"]) == (method, arm, attack, ts)]
        if v:
            per.append(statistics.mean(v))
    return 100 * statistics.mean(per) if per else float("nan")


def report(rows) -> None:
    for r in rows:
        r["failed"] = r["steady_sc_miss"] + r["steady_sc_wrong"]
    keys = (("honest_below", "honest refused, urgent gate"), ("steady_sc_exposure", "urgent to attackers"),
            ("failed", "urgent failed (missed+wrong)"), ("steady_sc_miss", "urgent missed"),
            ("steady_best_effort_miss", "best-effort missed"))
    lines = ["Probe F1/F2, validation seeds 141000-145000, networks " + ", ".join(map(str, NETS)),
             "Values in %, mean over networks of each network's mean over 5 seeds.", ""]
    for att in ATTACKS:
        lines.append(f"--- {att} ---")
        lines.append(f"{'':32s}" + "".join(f"{m[:8] + ' ' + a:>18s}" for m, arms in ARMS.items() for a in arms))
        for k, label in keys:
            lines.append(f"{label:32s}" + "".join(f"{mean(rows, m, a, att, k):18.2f}"
                                                  for m, arms in ARMS.items() for a in arms))
        lines.append("")

    def avg(m, a, k):
        return statistics.mean(mean(rows, m, a, att, k) for att in ATTACKS)

    def p1(m):
        d_hb = avg(m, "F1", "honest_below") - avg(m, "base", "honest_below")
        d_f = avg(m, "F1", "failed") - avg(m, "base", "failed")
        d_e = [mean(rows, m, "F1", att, "steady_sc_exposure") - mean(rows, m, "base", att, "steady_sc_exposure")
               for att in ATTACKS]
        ok = d_hb <= -10.0 and d_f < 0 and max(d_e) <= 1.0
        return ok, f"honest refused {d_hb:+.2f}, urgent failed {d_f:+.2f}, exposure change per attacker " \
                   + ", ".join(f"{x:+.2f}" for x in d_e)

    ok1, s1 = p1("proposed")
    okb, sb = p1("betanet")
    d_f2 = avg("proposed", "F1+F2", "failed") - avg("proposed", "F1", "failed")
    d_e2 = [mean(rows, "proposed", "F1+F2", att, "steady_sc_exposure") - mean(rows, "proposed", "F1", att,
            "steady_sc_exposure") for att in ATTACKS]
    ok2 = d_f2 < 0 and max(d_e2) <= 1.0
    lines += ["Rule (docs/probe-f1f2.md):",
              f"  P1 ours, F1 vs as is:           {s1}  -> {'POSITIVE' if ok1 else 'NOT POSITIVE'}",
              f"  (shown) betanet, F1 vs as is:   {sb}  -> {'positive' if okb else 'not positive'}",
              f"  P2 ours, F1+F2 vs F1:           urgent failed {d_f2:+.2f}, exposure change per attacker "
              + ", ".join(f"{x:+.2f}" for x in d_e2) + f"  -> {'POSITIVE' if ok2 else 'NOT POSITIVE'}",
              "",
              f"Decision: full run {'STARTS' if ok1 else 'DOES NOT START'}; F1 {'in' if ok1 else 'out'} for both "
              f"methods; F2 {'in' if ok1 and ok2 else 'out'} for ours."]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    json.dump({"F1": ok1, "F2": ok1 and ok2}, (ROOT / "results" / "probe_f1f2.json").open("w"))
    print("\n".join(lines))


if __name__ == "__main__":
    if "--report" not in sys.argv:
        done = set()
        if OUT.exists():
            done = {(r["method"], r["arm"], r["attack"], r["train_seed"]) for r in map(json.loads, OUT.open())}
        jobs = [j for j in all_jobs() if j not in done]
        print(f"  {len(jobs)} jobs ({len(jobs) * len(VAL_SEEDS)} runs)", flush=True)
        t0 = time.time()
        with ProcessPoolExecutor(WORKERS) as ex:
            futs = {ex.submit(job, j): j for j in jobs}
            for i, f in enumerate(as_completed(futs), 1):
                with OUT.open("a") as o:
                    for r in f.result():
                        o.write(json.dumps(r) + "\n")
                print(f"  {i}/{len(jobs)} done {futs[f]}, {(time.time() - t0) / 60:.0f} min", flush=True)
    report([json.loads(l) for l in OUT.open()])
