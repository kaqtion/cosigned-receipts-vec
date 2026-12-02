"""Pilot of the fallback for unsigned receipts under the strict co-signing rule (Step 2, after
the co-signing pilot's rule failed for the trust-threshold rule; 3 Nov 2026). Design and rule
fixed before running.

Strict rule: only an independent RSU on the spot co-signs; otherwise the receipt is unsigned.
Fallback: an unsigned receipt scores bad news only (DisputeConfig.unsigned="failures").

Same networks, traffic and seeds as pilot_step2_fixes (learning-curve pilot's 120-iteration
networks, training seeds 111000/112000/113000; held-out LuST; test seeds 86011-86041; 300 s;
steady state after 60 s). Proposed (3 networks) and the trust-threshold rule.

  default    all seven attackers in one run; remote (as built) / strict-drop / strict-failures
  colluding  careful attackers with one colluding sponsor; strict-failures
  badmouth   all seven attackers, and 10% of cars bad-mouth helpers (withhold their signature
             on 60% of deliveries, sign 50% late); strict-drop / strict-failures - the risk of
             the fallback is cars' false bad news against honest helpers

Rule: the fallback becomes the default if, for both the proposed networks and the rule,
  (1) in the default setting, strict-failures vs remote raises the share of honest helpers
      refused by the urgent gate by less than 5 points, and urgent misses and urgent jobs to
      attackers by less than 0.5 points each;
  (2) under colluding, no fake passes; and
  (3) under bad-mouthing, strict-failures vs strict-drop raises the share of honest helpers
      refused by less than 5 points and the share barred by less than 1 point.
If it passes for the proposed networks but not the rule, the proposed method uses it and the
rule's cost is reported; if it fails for the proposed networks, strict-drop stays.

Run:  python -u -m experiments.pilot_unsigned            # runs (resumes)
      python -u -m experiments.pilot_unsigned --report
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Dict, List

from experiments.phase15_lust_all import EVAL_HORIZON, EVAL_SEEDS, learned_policy, windows
from experiments.pilot_step2_fixes import NETS, ROWS, TRAIN_SEEDS, PilotSimulation, m
from experiments.step2 import colluding, world
from verisched.traces import LUST_TEST

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "pilot_unsigned.jsonl"
WORKERS = 10
ARMS = {"remote": ("remote", "drop"), "strict-drop": ("local", "drop"),
        "strict-failures": ("local", "failures")}
SETTINGS = {"default": ("remote", "strict-drop", "strict-failures"),
            "colluding": ("strict-failures",),
            "badmouth": ("strict-drop", "strict-failures")}


def plan() -> List[tuple]:
    out = []
    for setting, arms in SETTINGS.items():
        for arm in arms:
            out += [(setting, arm, "proposed", s) for s in TRAIN_SEEDS]
            out.append((setting, arm, "rule", None))
    return out


def config(setting: str, arm: str):
    attestation, unsigned = ARMS[arm]
    if setting == "colluding":
        cfg = colluding(world("careful", LUST_TEST, True), attestation)
    else:
        cfg = world("all", LUST_TEST, True)
        cfg = replace(cfg, disputes=replace(cfg.disputes, attestation=attestation))
    cfg = replace(cfg, disputes=replace(cfg.disputes, unsigned=unsigned))
    if setting == "badmouth":
        cfg = replace(cfg, vehicles=replace(cfg.vehicles, selfish_fraction=0.10, withhold_prob=0.6,
                                            false_timestamp_prob=0.5))
    return cfg


def key(job) -> str:
    return "|".join(str(x) for x in job)


def job(j) -> List[Dict]:
    import torch
    torch.set_num_threads(1)
    setting, arm, scheduler, train_seed = j
    net = None
    if scheduler in ROWS:
        from verisched.learning.model import SchedulerNet
        _, encoder, placement, *_ = ROWS[scheduler]
        net = SchedulerNet(trust_placement=placement, encoder=encoder)
        net.load_state_dict(torch.load(NETS / f"{scheduler}_{train_seed}_120.pt",
                                       weights_only=False)["state_dict"])
    rows = []
    for seed in EVAL_SEEDS:
        cfg = replace(config(setting, arm).with_seed(seed), horizon_s=EVAL_HORIZON)
        if net is not None:
            sim = PilotSimulation(cfg, policy=learned_policy(cfg, net, seed + train_seed))
        else:
            sim = PilotSimulation(cfg, policy_name="trust_threshold")
        sim.run()
        rows.append({"_key": key(j), "setting": setting, "arm": arm, "scheduler": scheduler,
                     "train_seed": train_seed, "seed": seed, **windows(sim.task_log),
                     **sim.honest_outcomes(), **sim.pilot_outcomes()})
    return rows


def run() -> None:
    OUT.parent.mkdir(exist_ok=True)
    done = {json.loads(l)["_key"] for l in OUT.open()} if OUT.exists() else set()
    todo = [j for j in plan() if key(j) not in done]
    todo.sort(key=lambda j: j[2] == "rule")
    print(f"  {len(todo)} jobs ({len(todo) * len(EVAL_SEEDS)} runs) on {WORKERS} workers", flush=True)
    started = time.time()
    with ProcessPoolExecutor(WORKERS) as ex:
        futures = {ex.submit(job, j): j for j in todo}
        for i, f in enumerate(as_completed(futures), 1):
            with OUT.open("a") as o:
                for r in f.result():
                    o.write(json.dumps(r) + "\n")
            print(f"  {i}/{len(todo)} done ({key(futures[f])}), {(time.time() - started) / 60:.0f} min",
                  flush=True)


def report() -> None:
    rows = [json.loads(l) for l in OUT.open()]
    sel = lambda **k: [r for r in rows if all(r[a] == b for a, b in k.items())]
    print("   urgent to attackers / urgent missed / urgent harmed (to an attacker, then missed or wrong)"
          " / all missed (%), honest refused / barred (%), honest evidence, unsigned (%),"
          " unsigned scored (%), fakes passed")
    verdict = {}
    for sch in ("proposed", "rule"):
        ok = True
        vals = {}
        for setting, arms in SETTINGS.items():
            for arm in arms:
                rs = sel(setting=setting, arm=arm, scheduler=sch)
                if not rs:
                    continue
                receipts = max(1.0, sum(r["receipts"] for r in rs))
                v = {"exp": m(rs, "steady_sc_exposure"), "miss": m(rs, "steady_sc_miss"),
                     "harm": m(rs, "steady_sc_harmed"), "all": m(rs, "steady_all_miss"),
                     "refused": m(rs, "honest_below"), "barred": m(rs, "honest_barred"),
                     "fakes": m(rs, "fakes_passed", 1.0)}
                vals[setting, arm] = v
                print(f"  {sch:9s} {setting:9s} {arm:15s} {v['exp']:5.2f} {v['miss']:5.2f} {v['harm']:5.2f}"
                      f" {v['all']:5.2f}   {v['refused']:5.1f} / {v['barred']:4.1f}"
                      f"   {m(rs, 'honest_evidence', 1.0):6.1f}"
                      f"   {100 * sum(r['unsigned'] for r in rs) / receipts:5.1f}"
                      f"   {100 * sum(r['unsigned_scored'] for r in rs) / receipts:5.1f}"
                      f"   {v['fakes']:5.1f}   (n={len(rs)})")
        need = [("default", "remote"), ("default", "strict-failures"), ("colluding", "strict-failures"),
                ("badmouth", "strict-drop"), ("badmouth", "strict-failures")]
        if not all(k in vals for k in need):
            print(f"  {sch}: incomplete")
            continue
        a, b = vals["default", "strict-failures"], vals["default", "remote"]
        c1 = a["refused"] - b["refused"] < 5 and a["miss"] - b["miss"] < 0.5 and a["exp"] - b["exp"] < 0.5
        c2 = vals["colluding", "strict-failures"]["fakes"] == 0
        f, d = vals["badmouth", "strict-failures"], vals["badmouth", "strict-drop"]
        c3 = f["refused"] - d["refused"] < 5 and f["barred"] - d["barred"] < 1
        verdict[sch] = c1 and c2 and c3
        print(f"  {sch}: (1) default vs as built: exposure {a['exp'] - b['exp']:+.2f}, miss "
              f"{a['miss'] - b['miss']:+.2f}, refused {a['refused'] - b['refused']:+.1f} -> {c1}; "
              f"(2) no fakes -> {c2}; (3) bad-mouthing vs strict-drop: refused "
              f"{f['refused'] - d['refused']:+.1f}, barred {f['barred'] - d['barred']:+.1f} -> {c3}")
    if len(verdict) == 2:
        if all(verdict.values()):
            print("  RULE: the fallback becomes the default")
        elif verdict["proposed"]:
            print("  RULE: the proposed method uses the fallback; report the rule's cost")
        else:
            print("  RULE: strict-drop stays")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    report() if ap.parse_args().report else run()
