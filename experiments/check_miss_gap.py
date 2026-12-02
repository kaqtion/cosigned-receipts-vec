"""Why ours misses more urgent deadlines than Beta in our scheduler (supervisor, 19 Nov reply, Section 6).

Fixed before running (22 Nov 2026). A test-only rerun of Stage 2's default setting for ours and
betanet: the same saved networks, the same test seeds and the same code path as
experiments/step2_main.eval_job, with logging added and nothing else changed. Every rerun is first
checked against the stored Stage 2 row (urgent misses and urgent sent to attackers must match
exactly); a run that does not reproduce is reported, not used.

Measured for every job created in steady state, for each deadline class:
  response time      mean and p95 over delivered jobs (ms)
  on the car         share run on the car, split into "nothing passed the gate" and "the agent chose the car"
  offloaded          share sent to a helper
  past the deadline  of the offloaded decisions, the share where the chosen helper's completion time by the
                     RSUs' own estimate (digital twin: outstanding work, not the helper's claim) was already
                     later than the time left to the deadline
  eligible helpers   mean number of helpers that passed the gate at the decision
  missed, failed     missed; missed or wrong
Descriptive only: no pass/fail. The last decision counts when a job was moved.

Run:  python -u -m experiments.check_miss_gap            # runs (resumes), then reports
      python -u -m experiments.check_miss_gap --report
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

from experiments.phase15_lust_all import CORRUPTED, EVAL_HORIZON, MISSED, WARMUP, windows
from experiments.step2 import SEVEN, Step2Simulation
from experiments.step2_main import (EVAL_SEEDS, TRAIN_SEEDS, learned_policy, load_net, setting_cfg)
from verisched.enums import Criticality
from verisched.policy import CandidateView

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "miss_check.jsonl"
STAGE2 = ROOT / "results" / "step2_stage2.jsonl"
METHODS = ("proposed", "betanet")
WORKERS = 10


class LoggedSim(Step2Simulation):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.decisions = {}
        self.rows = []

    def _decide(self, zone, task, now, meta, *a, **k):
        choice, eligible = super()._decide(zone, task, now, meta, *a, **k)
        d = {"eligible": len(eligible), "offloaded": isinstance(choice, CandidateView),
             "nothing_eligible": not eligible, "past": None}
        if d["offloaded"] and choice.twin is not None:
            d["past"] = choice.twin.completion_s(task, choice.link, choice.advert) > task.deadline_at - now
        self.decisions[task.task_id] = d
        return choice, eligible

    def _finish_task(self, flight, outcome, response_s):
        task = flight.task
        if task.created_at >= WARMUP:
            d = self.decisions.get(task.task_id, {})
            self.rows.append((task.criticality.value, outcome.value, flight.local, response_s,
                              d.get("eligible"), d.get("nothing_eligible"), d.get("past")))
        super()._finish_task(flight, outcome, response_s)


def summarise(rows) -> dict:
    out = {}
    for c in Criticality:
        rs = [r for r in rows if r[0] == c.value]
        n = max(1, len(rs))
        times = sorted(r[3] for r in rs if r[3] is not None)
        off = [r for r in rs if not r[2]]
        past = [r[6] for r in off if r[6] is not None]
        elig = [r[4] for r in rs if r[4] is not None]
        k = c.value
        out.update({
            f"{k}_jobs": len(rs),
            f"{k}_miss": sum(r[1] in MISSED for r in rs) / n,
            f"{k}_failed": sum(r[1] in MISSED or r[1] == CORRUPTED for r in rs) / n,
            f"{k}_mean_ms": 1000 * statistics.fmean(times) if times else 0.0,
            f"{k}_p95_ms": 1000 * times[int(0.95 * (len(times) - 1))] if times else 0.0,
            f"{k}_on_car": sum(bool(r[2]) for r in rs) / n,
            f"{k}_on_car_gate": sum(bool(r[2]) and bool(r[5]) for r in rs) / n,
            f"{k}_on_car_chosen": sum(bool(r[2]) and r[5] is False for r in rs) / n,
            f"{k}_offloaded": len(off) / n,
            f"{k}_past_deadline": sum(past) / len(past) if past else 0.0,
            f"{k}_eligible": statistics.fmean(elig) if elig else 0.0,
        })
    return out


def job(j) -> list:
    import torch
    torch.set_num_threads(1)
    method, attack, train_seed = j
    net = load_net(method, train_seed)
    out = []
    for seed in EVAL_SEEDS:
        cfg = replace(setting_cfg("default", "-", attack, method).with_seed(seed), horizon_s=EVAL_HORIZON)
        sim = LoggedSim(cfg, policy=learned_policy(cfg, net, seed + train_seed))
        sim.run()
        w = windows(sim.task_log)
        out.append({"method": method, "attack": attack, "train_seed": train_seed, "seed": seed,
                    "check_sc_miss": w["steady_sc_miss"], "check_sc_exposure": w["steady_sc_exposure"],
                    **summarise(sim.rows)})
    return out


def stored() -> dict:
    s = {}
    for line in STAGE2.open(encoding="utf-8"):
        r = json.loads(line)
        if r["setting"] == "default" and r["method"] in METHODS:
            s[(r["method"], r["attack"], r["train_seed"], r["seed"])] = r
    return s


def report(rows) -> None:
    ref = stored()
    bad = [r for r in rows if abs(r["check_sc_miss"] - ref[(r["method"], r["attack"], r["train_seed"], r["seed"])]["steady_sc_miss"]) > 1e-12
           or abs(r["check_sc_exposure"] - ref[(r["method"], r["attack"], r["train_seed"], r["seed"])]["steady_sc_exposure"]) > 1e-12]
    print(f"runs {len(rows)}; reproduce the stored Stage 2 rows exactly: {len(rows) - len(bad)}, do not: {len(bad)}")
    rows = [r for r in rows if r not in bad]

    def mean(method, attack, k):
        v = [r[k] for r in rows if r["method"] == method and (attack is None or r["attack"] == attack)]
        return statistics.fmean(v) if v else float("nan")

    cols = (("miss", "missed %", 100), ("failed", "missed+wrong %", 100), ("mean_ms", "mean ms", 1),
            ("p95_ms", "p95 ms", 1), ("on_car", "on car %", 100), ("on_car_gate", " car: none passed %", 100),
            ("on_car_chosen", " car: chosen %", 100), ("offloaded", "offloaded %", 100),
            ("past_deadline", "helper past deadline %", 100), ("eligible", "helpers passing gate", 1))
    for c in Criticality:
        print(f"\n=== {c.value}: ours / Beta in our scheduler (mean over attackers, then per attacker) ===")
        print(f"{'':16s}" + "".join(f"{lab:>24s}" for _, lab, _ in cols))
        for a in (None,) + SEVEN:
            cells = "".join(f"{s * mean('proposed', a, f'{c.value}_{k}'):11.2f}/{s * mean('betanet', a, f'{c.value}_{k}'):<12.2f}"
                            for k, _, s in cols)
            print(f"{(a or 'ALL'):16s}{cells}")


if __name__ == "__main__":
    if "--report" not in sys.argv:
        done = set()
        if OUT.exists():
            done = {(r["method"], r["attack"], r["train_seed"]) for r in map(json.loads, OUT.open())}
        jobs = [(m, a, s) for a in SEVEN for s in TRAIN_SEEDS[:10] for m in METHODS if (m, a, s) not in done]
        print(f"  {len(jobs)} jobs ({len(jobs) * len(EVAL_SEEDS)} runs)", flush=True)
        t0 = time.time()
        with ProcessPoolExecutor(WORKERS) as ex:
            futs = {ex.submit(job, j): j for j in jobs}
            for i, f in enumerate(as_completed(futs), 1):
                with OUT.open("a") as o:
                    for r in f.result():
                        o.write(json.dumps(r) + "\n")
                print(f"  {i}/{len(jobs)} done ({futs[f]}), {(time.time() - t0) / 60:.0f} min", flush=True)
    report([json.loads(l) for l in OUT.open()])
