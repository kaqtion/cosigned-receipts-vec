"""Two short pilots asked for before the Step 2 main run (supervisor, email 5, 3 Nov 2026).
Design and decision rules fixed before running.

Networks: the learning-curve pilot's 120-iteration networks (training seeds 111000/112000/113000,
trained on the attacker mix with the co-signing rule as built). No retraining: the strict rule
changes the evidence the networks see, so the trust-threshold rule, which needs no training, is
the clean check, and the networks show the direction. Traffic: held-out LuST 08:00-08:30, test
seeds 86011/86017/86027/86029/86041, 300 s runs, steady state after 60 s.

Pilot A - co-signing (strict rule as the default)
  default    all seven attacker types in one run; attestation "remote" (as built) vs "local"
             (strict: only an independent local RSU co-signs; otherwise the receipt is unsigned
             and earns no trust); proposed (3 networks) and the trust-threshold rule
  colluding  careful attackers, one colluding sponsor whose cars fake successes; same two rules
  Measures: unsigned share of receipts, honest helpers' evidence per helper and share refused by
  the urgent gate, urgent jobs to attackers, urgent misses, fakes passed / blocked.
  Rule: strict needs no fallback for unsigned receipts if, in the default setting, for both the
  proposed networks and the rule, strict vs as built (mean over test seeds) raises
    (1) the share of honest helpers refused by the urgent gate by less than 5 points,
    (2) urgent misses by less than 0.5 points, and
    (3) urgent jobs to attackers by less than 0.5 points,
  and under colluding no fake passes with strict. Otherwise a fallback is designed and piloted.

Pilot B - the rejoin attacker (obvious liar that re-registers once burned, D-42)
  arms       base       prior 0.5, no deposits (as in the stay-time pilot)
             prior03    new identities (and every helper) start at trust 0.3
             dep-spread operator deposits on, attackers spread over all six operators
             dep-one    operator deposits on, attackers all from one operator
  Each arm for proposed and the learned scheduler without trust (3 networks each).
  Diagnostics, urgent decisions after 60 s: when an attacker was among the eligible helpers, how
  often it was chosen; and for urgent jobs that reached an attacker, its identity age, evidence
  count and trust, and whether it was lying about resources at the time.
  Rule: an arm fixes the rejoin result if proposed's urgent jobs to attackers is no higher than
  no-trust's in that arm: mean gap (proposed - notrust) <= 0, or its 95% interval paired by test
  seed (n = 5, each the mean of 3 networks) includes zero. Among arms that pass, prefer the one
  with the fewest honest helpers refused by the urgent gate.

Run:  python -u -m experiments.pilot_step2_fixes          # runs (resumes)
      python -u -m experiments.pilot_step2_fixes --report
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Dict, List

from experiments.phase15_lust_all import EVAL_HORIZON, EVAL_SEEDS, LEARNED, T_CRIT, WARMUP, \
    learned_policy, windows
from experiments.step2 import Step2Simulation, colluding, world
from verisched.enums import Criticality
from verisched.traces import LUST_TEST

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "pilot_step2_fixes.jsonl"
NETS = ROOT / "checkpoints" / "lc_pilot"
WORKERS = 10
TRAIN_SEEDS = (111000, 112000, 113000)
ROWS = {"proposed": LEARNED[5], "notrust": LEARNED[3]}


class PilotSimulation(Step2Simulation):
    """Counts receipts filed, and what happens at urgent decisions where an attacker is eligible."""

    def __init__(self, *a, **k) -> None:
        super().__init__(*a, **k)
        self.receipts = 0
        self.diag = {"att_eligible": 0, "att_chosen_when_eligible": 0, "to_attacker": 0,
                     "young": 0, "age_sum": 0.0, "evidence_sum": 0.0, "trust_sum": 0.0,
                     "with_record": 0, "lying": 0}

    def _file_receipt(self, flight, outcome, now: float) -> None:
        self.receipts += 1
        super()._file_receipt(flight, outcome, now)

    def _decide(self, zone, task, now, meta, *a, **k):
        choice, eligible = super()._decide(zone, task, now, meta, *a, **k)
        if task.criticality is not Criticality.SAFETY_CRITICAL or task.is_probe or now < WARMUP:
            return choice, eligible
        active = zone.pop.active
        bad = [c for c in eligible if c.node_id in active and active[c.node_id].is_malicious]
        chosen = getattr(choice, "node_id", None)
        d = self.diag
        if bad:
            d["att_eligible"] += 1
            d["att_chosen_when_eligible"] += any(c.node_id == chosen for c in bad)
        node = active.get(chosen) if chosen else None
        if node is not None and node.is_malicious:
            spec = self.cfg.tasks.classes[Criticality.SAFETY_CRITICAL]
            age = now - node.arrival_time
            d["to_attacker"] += 1
            d["age_sum"] += age
            d["young"] += age < 30.0
            d["lying"] += not choice.advert.truthful
            if choice.trust is not None:
                d["with_record"] += 1
                d["evidence_sum"] += choice.trust.evidence_count
                d["trust_sum"] += choice.trust.weighted(spec.trust_weights)
        return choice, eligible

    def pilot_outcomes(self) -> dict:
        honest = [n for n, bad in self._was_malicious.items() if not bad and not n.startswith("rsu")]
        counts = []
        for nid in honest:
            best = 0
            for ledger in self.ledgers:
                if not ledger.enabled:
                    continue
                for store in getattr(ledger, "by_operator", {"": ledger}).values():
                    view = store.read_own_trust(nid)
                    if view is not None:
                        best = max(best, view.evidence_count)
            counts.append(best)
        return {"receipts": float(self.receipts),
                "honest_evidence": statistics.fmean(counts) if counts else 0.0,
                "rejoins": float(self.metrics.whitewashes),
                "refused_registrations": float(sum(l.stats.refused_registrations for l in self.ledgers)),
                **{f"diag_{k}": float(v) for k, v in self.diag.items()}}


# ------------------------------------------------------------------------------- design

def plan() -> List[tuple]:
    """(pilot, setting, arm, scheduler, train_seed); each runs on the 5 test seeds."""
    out = []
    for setting in ("default", "colluding"):
        for arm in ("remote", "local"):
            out += [("cosign", setting, arm, "proposed", s) for s in TRAIN_SEEDS]
            out.append(("cosign", setting, arm, "rule", None))
    for arm in ("base", "prior03", "dep-spread", "dep-one"):
        out += [("rejoin", "rejoin", arm, sch, s) for sch in ROWS for s in TRAIN_SEEDS]
    return out


def config(pilot: str, setting: str, arm: str, scheduler: str):
    gate = scheduler != "notrust"
    if pilot == "cosign":
        cfg = world("careful" if setting == "colluding" else "all", LUST_TEST, gate)
        if setting == "colluding":
            return colluding(cfg, arm)
        return replace(cfg, disputes=replace(cfg.disputes, attestation=arm))
    cfg = world("obvious", LUST_TEST, gate)
    cfg = replace(cfg, attack=replace(cfg.attack, whitewash=True))
    if arm == "prior03":
        cfg = replace(cfg, trust=replace(cfg.trust, prior=0.3))
    if arm.startswith("dep"):
        cfg = replace(cfg, operators=replace(cfg.operators, enabled=True),
                      attack=replace(cfg.attack, attacker_operators=1 if arm == "dep-one" else 0))
    return cfg


def key(job) -> str:
    return "|".join(str(x) for x in job)


def job(j) -> List[Dict]:
    import torch
    torch.set_num_threads(1)
    pilot, setting, arm, scheduler, train_seed = j
    net = None
    if scheduler in ROWS:
        from verisched.learning.model import SchedulerNet
        _, encoder, placement, *_ = ROWS[scheduler]
        net = SchedulerNet(trust_placement=placement, encoder=encoder)
        net.load_state_dict(torch.load(NETS / f"{scheduler}_{train_seed}_120.pt",
                                       weights_only=False)["state_dict"])
    rows = []
    for seed in EVAL_SEEDS:
        cfg = replace(config(pilot, setting, arm, scheduler).with_seed(seed), horizon_s=EVAL_HORIZON)
        if net is not None:
            sim = PilotSimulation(cfg, policy=learned_policy(cfg, net, seed + train_seed))
        else:
            sim = PilotSimulation(cfg, policy_name="trust_threshold")
        sim.run()
        rows.append({"_key": key(j), "pilot": pilot, "setting": setting, "arm": arm,
                     "scheduler": scheduler, "train_seed": train_seed, "seed": seed,
                     **windows(sim.task_log), **sim.honest_outcomes(), **sim.pilot_outcomes()})
    return rows


def run() -> None:
    OUT.parent.mkdir(exist_ok=True)
    done = {json.loads(l)["_key"] for l in OUT.open()} if OUT.exists() else set()
    todo = [j for j in plan() if key(j) not in done]
    todo.sort(key=lambda j: j[3] == "rule")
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


# ------------------------------------------------------------------------------- report

def _rows(**match) -> List[Dict]:
    rows = [json.loads(l) for l in OUT.open()]
    return [r for r in rows if all(r[k] == v for k, v in match.items())]


def per_seed(rows, field) -> Dict[int, float]:
    """Mean over training seeds, per test seed."""
    out: Dict[int, List[float]] = {}
    for r in rows:
        out.setdefault(r["seed"], []).append(r[field])
    return {s: statistics.fmean(v) for s, v in out.items()}


def m(rows, field, scale=100.0) -> float:
    return scale * statistics.fmean(r[field] for r in rows) if rows else float("nan")


def gap(a: Dict[int, float], b: Dict[int, float]):
    d = [100.0 * (a[s] - b[s]) for s in sorted(a) if s in b]
    mu = statistics.fmean(d)
    half = T_CRIT[len(d)] * statistics.stdev(d) / len(d) ** 0.5 if len(d) in T_CRIT else float("nan")
    return mu, mu - half, mu + half


def report() -> None:
    print("== Pilot A, co-signing: as built (remote) vs strict (local)")
    print("   urgent to attackers / urgent missed / all missed (%), honest refused by gate (%),"
          " honest evidence per helper, unsigned share of receipts (%), fakes passed / blocked")
    passes = True
    for setting in ("default", "colluding"):
        print(f"  {setting}")
        for sch in ("proposed", "rule"):
            base = None
            for arm in ("remote", "local"):
                rs = _rows(pilot="cosign", setting=setting, arm=arm, scheduler=sch)
                if not rs:
                    continue
                unsigned = sum(r["unsigned"] for r in rs) / max(1.0, sum(r["receipts"] for r in rs))
                vals = (m(rs, "steady_sc_exposure"), m(rs, "steady_sc_miss"), m(rs, "steady_all_miss"),
                        m(rs, "honest_below"))
                print(f"    {sch:9s} {arm:7s} {vals[0]:5.2f} {vals[1]:5.2f} {vals[2]:5.2f}   "
                      f"{vals[3]:5.1f}   {m(rs, 'honest_evidence', 1.0):6.1f}   {100 * unsigned:5.1f}   "
                      f"{m(rs, 'fakes_passed', 1.0):6.1f} / {m(rs, 'fakes_blocked', 1.0):6.1f}   (n={len(rs)})")
                if arm == "remote":
                    base = vals
                elif base is not None:
                    d = [v - b for v, b in zip(vals, base)]
                    if setting == "default":
                        ok = d[3] < 5.0 and d[1] < 0.5 and d[0] < 0.5
                        passes &= ok
                        print(f"      strict - as built: exposure {d[0]:+.2f}, urgent miss {d[1]:+.2f}, "
                              f"honest refused {d[3]:+.1f} -> {'ok' if ok else 'FAILS'}")
                    else:
                        fakes = m(rs, "fakes_passed", 1.0)
                        passes &= fakes == 0
                        print(f"      fakes passed with strict: {fakes:.1f} -> {'ok' if fakes == 0 else 'FAILS'}")
    print(f"  RULE A: {'strict as default, no fallback needed' if passes else 'a fallback for unsigned receipts is needed'}")

    print("\n== Pilot B, rejoin attacker")
    print("   urgent to attackers / urgent missed (%), honest refused (%), rejoins, refused registrations")
    best = None
    for arm in ("base", "prior03", "dep-spread", "dep-one"):
        print(f"  {arm}")
        for sch in ROWS:
            rs = _rows(pilot="rejoin", arm=arm, scheduler=sch)
            if not rs:
                continue
            print(f"    {sch:9s} {m(rs, 'steady_sc_exposure'):5.2f} {m(rs, 'steady_sc_miss'):5.2f}   "
                  f"{m(rs, 'honest_below'):5.1f}   {m(rs, 'rejoins', 1.0):6.0f}   "
                  f"{m(rs, 'refused_registrations', 1.0):6.0f}   (n={len(rs)})")
        p = _rows(pilot="rejoin", arm=arm, scheduler="proposed")
        n = _rows(pilot="rejoin", arm=arm, scheduler="notrust")
        if p and n:
            mu, lo, hi = gap(per_seed(p, "steady_sc_exposure"), per_seed(n, "steady_sc_exposure"))
            ok = mu <= 0 or lo <= 0
            print(f"    proposed - notrust: {mu:+.2f} [{lo:+.2f}, {hi:+.2f}] -> {'passes' if ok else 'fails'}")
            if ok and (best is None or m(p, "honest_below") < best[1]):
                best = (arm, m(p, "honest_below"))
    print(f"  RULE B: {('use ' + best[0]) if best else 'no arm fixes the rejoin result'}")

    print("\n== Why trust lets the rejoining liar through (urgent decisions after 60 s, summed)")
    for arm in ("base", "prior03", "dep-spread", "dep-one"):
        for sch in ROWS:
            rs = _rows(pilot="rejoin", arm=arm, scheduler=sch)
            if not rs:
                continue
            s = {k: sum(r[f"diag_{k}"] for r in rs) for k in
                 ("att_eligible", "att_chosen_when_eligible", "to_attacker", "young", "age_sum",
                  "evidence_sum", "trust_sum", "with_record", "lying")}
            to = max(1.0, s["to_attacker"])
            rec = max(1.0, s["with_record"])
            print(f"  {arm:10s} {sch:9s} attacker eligible in {s['att_eligible']:7.0f} decisions, "
                  f"chosen {100 * s['att_chosen_when_eligible'] / max(1.0, s['att_eligible']):5.1f}%; "
                  f"jobs to attackers {s['to_attacker']:5.0f}: identity age {s['age_sum'] / to:5.1f} s "
                  f"({100 * s['young'] / to:3.0f}% < 30 s), lying {100 * s['lying'] / to:3.0f}%, "
                  f"with record {100 * s['with_record'] / to:3.0f}% (evidence {s['evidence_sum'] / rec:4.1f}, "
                  f"trust {s['trust_sum'] / rec:.2f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    report() if ap.parse_args().report else run()
