"""Was Beta-ranked's 91% urgent failure caused by load piling onto the top-ranked helpers?
(supervisor, email 8, point 1).

Fixed before running (11 Nov 2026):

  setup    exactly the run that gave 91.03%: experiments/check_beta.py Part B. Training window
           07:30-08:00, the training mix, seeds 141000-145000 (none a test seed), 300 s, margin 0.20.
           Arms: beta-ranked (survivors ranked by reputation) and beta-claim (ranked by their claim,
           the Beta baseline we kept), so every number has a reference.
  recorded for every urgent decision (the last one, if the job was moved): the chosen helper; its own promise against
           the deadline; the work the RSUs know they have already given it (the digital twin's
           outstanding work, observed, not claimed) and the completion time that implies; how many
           candidates there were and how many could have met the deadline by the twin's estimate.
           For every urgent job that finished: outcome, helper, attacker or not.
  measures (a) concentration: share of urgent jobs taken by the 3 most-used helpers, and helpers
               used; (b) load at the choice: the chosen helper's outstanding work and twin-estimated
               completion over the deadline; (c) of failed urgent jobs, the share whose helper was
               already past the deadline by the twin's estimate when chosen, and the outcome mix
               (late / dropped / orphaned / wrong).
  reading  "Load piling" is supported if, against beta-claim, beta-ranked shows all three: more
           concentration, more outstanding work at the choice, and most of its failed urgent jobs
           (over half) going to a helper already past the deadline by the twin's estimate. If
           (c) holds without (a) and (b), the cause is picking slow or far helpers, not piling. If
           orphaned dominates, the cause is picking helpers that are about to leave. Reported as
           found.

Run:  python -u -m experiments.check_beta_load
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from experiments.phase15_lust_all import EVAL_HORIZON, WARMUP, windows
from experiments.step2 import Step2Simulation, beta
from experiments.step2_main import design, world
from verisched.traces import LUST_TRAIN

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "check_beta_load.jsonl"
SEEDS = (141000, 142000, 143000, 144000, 145000)
ARMS = {"beta-ranked": "trust_ranked", "beta-claim": "trust_threshold"}
MARGIN = 0.20
WORKERS = 2          # Stage 2 holds the other ten cores


class LoadSim(Step2Simulation):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.decisions = {}
        self.finished = []
        for zone in self.zones:
            zone.policy.select = self._wrap(zone.policy)

    def _wrap(self, policy):
        inner = policy.select

        def twin_eta(c, task):
            return c.twin.completion_s(task, c.link, c.advert) if c.twin is not None else None

        def select(task, candidates, now, context=None):
            chosen = inner(task, candidates, now, context)
            if chosen is not None and task.criticality.value == "safety_critical":
                eta = twin_eta(chosen, task)
                etas = [twin_eta(c, task) for c in candidates]
                self.decisions[task.task_id] = dict(
                    chosen=chosen.node_id, deadline=task.deadline_s,
                    promise=chosen.estimated_completion_s(task),
                    outstanding=chosen.twin.outstanding_mcycles if chosen.twin else None,
                    twin_eta=eta, n=len(candidates),
                    could_meet=sum(1 for e in etas if e is not None and e <= task.deadline_s))
            return chosen
        return select

    def _finish_task(self, flight, outcome, response_s):
        task = flight.task
        if task.criticality.value == "safety_critical" and task.created_at >= WARMUP:
            meta = self._meta.get(task.task_id)
            d = self.decisions.get(task.task_id)
            self.finished.append(dict(outcome=outcome.value, node=flight.node_id, local=flight.local,
                                      malicious=bool(meta and meta.malicious_seen), **(d or {})))
        super()._finish_task(flight, outcome, response_s)


def job(j) -> dict:
    arm, seed = j
    cfg = beta(design(world("mix", LUST_TRAIN, True)))
    cfg = replace(cfg, rule_margin=MARGIN, horizon_s=EVAL_HORIZON).with_seed(seed)
    sim = LoadSim(cfg, policy_name=ARMS[arm])
    sim.run()
    w = windows(sim.task_log)
    off = [f for f in sim.finished if not f["local"] and f.get("chosen") == f["node"] and f.get("deadline")]
    failed = [f for f in off if f["outcome"] != "completed"]
    use = Counter(f["node"] for f in off)
    top3 = sum(n for _, n in use.most_common(3)) / max(1, len(off))
    past = [f for f in failed if f["twin_eta"] is not None and f["twin_eta"] > f["deadline"]]
    return {"arm": arm, "seed": seed, "failed": w["steady_sc_miss"] + w["steady_sc_wrong"],
            "urgent_offloaded": len(off), "helpers_used": len(use), "top3_share": top3,
            "outstanding_mean": statistics.fmean(f["outstanding"] for f in off if f["outstanding"] is not None),
            "eta_over_deadline_median": statistics.median(f["twin_eta"] / f["deadline"] for f in off
                                                          if f["twin_eta"] is not None),
            "chosen_past_deadline": sum(1 for f in off if f["twin_eta"] is not None
                                        and f["twin_eta"] > f["deadline"]) / max(1, len(off)),
            "could_meet_mean": statistics.fmean(f["could_meet"] for f in off),
            "failed_n": len(failed),
            "failed_past_deadline": len(past) / max(1, len(failed)),
            "failed_on_attacker": sum(f["malicious"] for f in failed) / max(1, len(failed)),
            "failed_outcomes": dict(Counter(f["outcome"] for f in failed))}


def report(rows) -> None:
    print("== Beta-ranked vs Beta-claim, training window, mix, margin 0.20 (mean of 5 seeds)")
    keys = (("failed", "urgent failed (%)", 100), ("top3_share", "urgent jobs to the 3 most-used helpers (%)", 100),
            ("helpers_used", "helpers used", 1), ("outstanding_mean", "chosen helper's outstanding work (Mcycles)", 1),
            ("eta_over_deadline_median", "chosen helper's twin completion / deadline (median)", 1),
            ("chosen_past_deadline", "chosen already past the deadline by the twin (%)", 100),
            ("could_meet_mean", "candidates that could meet the deadline (mean)", 1),
            ("failed_past_deadline", "failed jobs whose helper was already past it (%)", 100),
            ("failed_on_attacker", "failed jobs that went to an attacker (%)", 100))
    print(f"  {'':52s} {'ranked':>10s} {'claim':>10s}")
    for k, label, scale in keys:
        v = [scale * statistics.fmean(r[k] for r in rows if r["arm"] == a) for a in ARMS]
        print(f"  {label:52s} {v[0]:10.2f} {v[1]:10.2f}")
    for a in ARMS:
        c = Counter()
        for r in rows:
            if r["arm"] == a:
                c.update(r["failed_outcomes"])
        tot = sum(c.values())
        print(f"  {a} failed outcomes: " + ", ".join(f"{o} {100 * n / tot:.1f}%" for o, n in c.most_common()))


if __name__ == "__main__":
    import sys
    if "--report" not in sys.argv:
        jobs = [(a, s) for a in ARMS for s in SEEDS]
        with ProcessPoolExecutor(WORKERS) as ex, OUT.open("w") as o:
            for r in ex.map(job, jobs):
                o.write(json.dumps(r) + "\n")
                print(f"  {r['arm']} {r['seed']} failed {100 * r['failed']:.2f}%", flush=True)
    report([json.loads(l) for l in OUT.open()])
