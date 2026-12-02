"""Stay-time pilot (Step 2, agreed with the supervisor before running, 1 Nov 2026).

Question: does shared, verified trust matter more when helpers stay a shorter time in an area?
The learned scheduler without trust has no memory of helpers (it sees only current claims), so
shorter stays should not hurt it; they may hurt ours, which has less evidence per helper.

Design (fixed before any run):
  stays      mean helper dwell per RSU area 40 s, 20 s (current default) and 10 s, set through
             churn_rate 0.025 / 0.05 / 0.1. On leaving an area a helper re-enters another one under
             the same identity with probability move_probability (0.5), so shorter stays also mean
             more moves between RSUs.
  attackers  camouflaged; careful; "rejoin" = obvious liars that whitewash (rejoin under a fresh
             identity once their record is worse than a stranger's, D-42), as in phase 15. Chosen
             after a 300 s check (seed 86011, proposed arm): rejoins per run were obvious 724,
             subtle 20, camouflaged 16, careful 0 - camouflaged attackers are rarely burned, so a
             camouflaged rejoin arm would barely differ from the camouflaged one.
  arms       proposed  - GAT+MAPPO with trust features and the gate, shared trust (phase 14 nets "8")
             notrust   - GAT+MAPPO with no trust and no gate (phase 14 nets "6b")
             local     - the proposed networks with per-RSU (agent-local) trust instead of shared
  networks   existing, training seeds 93000/94000/95000, no retraining: camouflage-trained for the
             camouflaged and careful attackers (as in phase 15), obvious-trained for "rejoin"
  traffic    held-out LuST 08:00-08:30, test seeds 86011/86017/86027/86029/86041, 300 s runs,
             steady state (after the first 60 s) unless stated.

Pre-registered rule for making this the main figure:
  gap = (urgent jobs sent to attackers, notrust) - (same, proposed), steady state, percentage points.
  Main figure only if, for at least 2 of the 3 attackers, BOTH
    (1) the gap grows as stays shorten: gap(40 s) < gap(20 s) < gap(10 s), and
    (2) the gap at 10 s is significant: 95% paired interval, paired by test seed (n = 5, each the
        mean over the 3 training seeds), excludes zero.
  The interval paired by training seed (n = 3) is reported next to it; with three networks it is
  wide, and the 10-seed main run is what settles significance for the paper.
  If the proposed arm degrades with shorter stays, the trust-following measure (below) and the
  local arm show whether a helper's record actually follows it between RSUs.

Trust-following measure: at every decision, among candidate helpers that have served in another
area (visits > 1) and have a trust record with evidence in at least one area's ledger, the share
whose record is visible, with evidence, in the area now choosing.

Run:  python -u -m experiments.pilot_staytime            # ~3 h on 10 workers
      python -u -m experiments.pilot_staytime --report
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Dict, List

from experiments.phase15_lust_all import (EVAL_HORIZON, EVAL_SEEDS, LEARNED, T_CRIT, learned_policy,
                                          load_or_train, lust, windows)
from experiments.phase11_final import TRAIN_SEEDS
from verisched.env import Simulation
from verisched.traces import LUST_TEST

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "pilot_staytime.jsonl"
WORKERS = 10
STAYS = {"40 s": 0.025, "20 s": 0.05, "10 s": 0.1}
ATTACKS = {"camouflaged": ("camouflaged", False), "careful": ("careful", False),
           "rejoin": ("obvious", True)}
TRAINED_FOR = {"camouflaged": "camouflaged", "careful": "camouflaged", "rejoin": "obvious"}
ARMS = {"proposed": (LEARNED[5], "shared"), "notrust": (LEARNED[3], "shared"),
        "local": (LEARNED[5], "local")}


class TrackedSimulation(Simulation):
    """Counts, at decision time, whether a moved helper's trust record is visible where it now is."""

    def __init__(self, *a, **k) -> None:
        super().__init__(*a, **k)
        self.follow_seen = 0
        self.follow_visible = 0

    def _candidate_views(self, zone, now, criticality=None, vehicle_id=None):
        views = super()._candidate_views(zone, now, criticality, vehicle_id)
        for v in views:
            node = zone.pop.active.get(v.node_id)
            if node is None or not node.has_history_elsewhere:
                continue
            # Only helpers that earned a record somewhere: one that served nowhere has nothing
            # to carry, and counting it would blame sharing for an empty history.
            if not any(_evidence(z.ledger.read_trust(v.node_id)) for z in self.zones):
                continue
            self.follow_seen += 1
            if _evidence(v.trust):
                self.follow_visible += 1
        return views


def _evidence(view) -> bool:
    return view is not None and view.evidence_count > 0


def config(attack: str, stay: str, arm: str, seed: int):
    base, whitewash = ATTACKS[attack]
    (label, enc, placement, single, gate, migration, prefix), mode = ARMS[arm]
    cfg = replace(lust(base, LUST_TEST, gate, single, migration).with_seed(seed), horizon_s=EVAL_HORIZON)
    cfg = replace(cfg, churn=replace(cfg.churn, churn_rate=STAYS[stay]),
                  attack=replace(cfg.attack, whitewash=whitewash))
    return cfg.with_trust_mode(mode)


def job(args) -> List[Dict]:
    import torch
    torch.set_num_threads(1)
    arm, stay, attack, train_seed = args
    net = load_or_train(*ARMS[arm][0], TRAINED_FOR[attack], train_seed)
    rows = []
    for seed in EVAL_SEEDS:
        cfg = config(attack, stay, arm, seed)
        sim = TrackedSimulation(cfg, policy=learned_policy(cfg, net, seed + train_seed))
        r = sim.run()
        rows.append({"arm": arm, "stay": stay, "attack": attack, "seed": seed, "train_seed": train_seed,
                     **windows(sim.task_log), "migrations": float(r.migration_count),
                     "rejoins": float(r.whitewashes), "follow_seen": sim.follow_seen,
                     "follow_visible": sim.follow_visible})
    return rows


def key(args) -> str:
    return "|".join(str(x) for x in args)


def run() -> None:
    OUT.parent.mkdir(exist_ok=True)
    done = {json.loads(l)["_key"] for l in OUT.open()} if OUT.exists() else set()
    todo = [(a, s, k, t) for a in ARMS for s in STAYS for k in ATTACKS for t in TRAIN_SEEDS]
    todo = [j for j in todo if key(j) not in done]
    print(f"  {len(todo)} jobs ({len(todo) * len(EVAL_SEEDS)} runs) on {WORKERS} workers", flush=True)
    started = time.time()
    with ProcessPoolExecutor(WORKERS) as pool:
        futures = {pool.submit(job, j): j for j in todo}
        for i, f in enumerate(as_completed(futures), 1):
            j = futures[f]
            with OUT.open("a") as out:
                for r in f.result():
                    out.write(json.dumps({"_key": key(j), **r}) + "\n")
            print(f"  {i}/{len(todo)} done ({key(j)}), {(time.time() - started) / 60:.0f} min", flush=True)


# ------------------------------------------------------------------------------- report

def interval(d: List[float]) -> str:
    n = len(d)
    m = statistics.fmean(d)
    h = T_CRIT.get(n, 2.0) * statistics.stdev(d) / math.sqrt(n)
    tag = "" if (m - h > 0 or m + h < 0) else " n.s."
    return f"{m:+6.2f} [{m - h:+6.2f}, {m + h:+6.2f}]{tag}"


def cell(rows, k, by, **match) -> Dict[int, float]:
    out: Dict[int, List[float]] = {}
    for r in rows:
        if all(r[a] == b for a, b in match.items()):
            out.setdefault(r[by], []).append(r[k])
    return {s: statistics.fmean(v) for s, v in out.items()}


def report() -> None:
    rows = [json.loads(l) for l in OUT.open()]
    k = "steady_sc_exposure"
    verdicts = {}
    for attack in ATTACKS:
        print(f"\n== {attack}: urgent jobs sent to attackers / urgent missed (steady, %)")
        gaps = {}
        for stay in STAYS:
            line = f"  {stay:5s}"
            for arm in ARMS:
                e = cell(rows, k, "seed", arm=arm, stay=stay, attack=attack)
                m = cell(rows, "steady_sc_miss", "seed", arm=arm, stay=stay, attack=attack)
                if e:
                    line += f"  {arm} {100 * statistics.fmean(e.values()):5.2f}/{100 * statistics.fmean(m.values()):5.2f}"
            print(line)
            p = cell(rows, k, "seed", arm="proposed", stay=stay, attack=attack)
            q = cell(rows, k, "seed", arm="notrust", stay=stay, attack=attack)
            if p and set(p) == set(q):
                d = [100 * (q[s] - p[s]) for s in p]
                gaps[stay] = (statistics.fmean(d), d)
                pt = cell(rows, k, "train_seed", arm="proposed", stay=stay, attack=attack)
                qt = cell(rows, k, "train_seed", arm="notrust", stay=stay, attack=attack)
                dt = [100 * (qt[s] - pt[s]) for s in pt] if pt and set(pt) == set(qt) else []
                print(f"        gap notrust - proposed: by test seed {interval(d)}"
                      + (f"   by training seed {interval(dt)}" if len(dt) > 1 else ""))
        if len(gaps) == 3:
            g = [gaps[s][0] for s in STAYS]
            grows = g[0] < g[1] < g[2]
            d10 = gaps["10 s"][1]
            m = statistics.fmean(d10)
            h = T_CRIT.get(len(d10), 2.0) * statistics.stdev(d10) / math.sqrt(len(d10))
            sig = m - h > 0
            verdicts[attack] = grows and sig
            print(f"  grows as stays shorten: {grows}; significant at 10 s: {sig}")
    print("\n== trust following the helper (share of moved helpers whose record is visible)")
    for arm in ARMS:
        for stay in STAYS:
            rs = [r for r in rows if r["arm"] == arm and r["stay"] == stay]
            seen = sum(r["follow_seen"] for r in rs)
            vis = sum(r["follow_visible"] for r in rs)
            if seen:
                print(f"  {arm:8s} {stay:5s}  {100 * vis / seen:5.1f}% of {seen} moved-helper views")
    if len(verdicts) == 3:
        ok = sum(verdicts.values())
        print(f"\n  MAIN-FIGURE RULE: {ok}/3 attackers pass (needs 2) -> {'PASS' if ok >= 2 else 'FAIL'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    report() if a.report else run()
