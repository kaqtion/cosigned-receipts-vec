"""Phase 14: cold start against steady state (D-46).

Every run starts with every helper a stranger, so for its first seconds nobody is trusted and urgent
work falls back on the car. In a 45 s run that start-up dominates the averages; a five-minute check
showed urgent misses falling from 25.8% to 2.8% (rule) and 7.4% to 2.1% (AI) as runs got longer.
This re-runs the final evaluation (D-45) on 300 s runs and reports two windows separately:

  cold start    jobs created in the first 60 s
  steady state  jobs created from 60 s on

Same design as phase 11: GAT+MAPPO with and without trust, three training seeds per attacker,
trained on LuST 07:30-08:00 in 45 s episodes as before; evaluated on held-out 08:00-08:30 traffic
against the trust-threshold rule; camouflage-trained networks also face the careful attacker. The
trained networks are saved to checkpoints/phase14/ so evaluation can be repeated without retraining.

Run:  python -u -m experiments.phase14_steady            # train and evaluate, ~4-5 hours
      python -u -m experiments.phase14_steady --report   # report from saved results
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Dict, List

from experiments.phase11_final import ATTACKS, LEARNED, TRAIN_SEEDS, world
from verisched.enums import Criticality, Outcome
from verisched.env import Simulation
from verisched.traces import LUST_TEST, LUST_TRAIN

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "phase14_steady.jsonl"
MODELS = ROOT / "checkpoints" / "phase14"
EVAL_SEEDS = (86011, 86017, 86027, 86029, 86041)
EVAL_HORIZON = 300.0
WARMUP = 60.0
ITERATIONS = 60
WORKERS = 6
T_CRIT = {3: 4.303, 5: 2.776}
SC = Criticality.SAFETY_CRITICAL.value
MISSED = {Outcome.LATE.value, Outcome.DROPPED.value, Outcome.ORPHANED.value}


def windows(log: List[tuple]) -> Dict[str, Dict[str, float]]:
    """Urgent-job and all-job rates for the cold-start and steady-state windows."""
    out = {}
    for name, keep in (("cold", lambda t: t < WARMUP), ("steady", lambda t: t >= WARMUP)):
        jobs = [r for r in log if keep(r[0])]
        urgent = [r for r in jobs if r[1] == SC]
        n, a = max(1, len(urgent)), max(1, len(jobs))
        out[name] = {
            "sc_exposure": sum(r[3] for r in urgent) / n,
            "sc_miss": sum(r[2] in MISSED for r in urgent) / n,
            "sc_on_car": sum(r[4] for r in urgent) / n,
            "all_miss": sum(r[2] in MISSED for r in jobs) / a,
            "sc_jobs": len(urgent),
        }
    return out


def evaluate(sim: Simulation, row: str, attack: str, seed: int, train_seed) -> Dict:
    sim.run()
    return {"row": row, "attack": attack, "seed": seed, "train_seed": train_seed,
            **{f"{w}_{k}": v for w, d in windows(sim.task_log).items() for k, v in d.items()}}


def rule_job(job) -> Dict:
    attack, seed = job
    cfg = world(attack, True, LUST_TEST).with_seed(seed)
    cfg = replace(cfg, horizon_s=EVAL_HORIZON)
    return evaluate(Simulation(cfg, policy_name="trust_threshold"), "3b trust-threshold", attack, seed, None)


def learned_job(job) -> List[Dict]:
    import torch
    torch.set_num_threads(1)
    from verisched.learning.model import SchedulerNet
    from verisched.learning.policy import LearnedPolicy
    from verisched.learning.train import PPOConfig, train
    label, placement, gate, attack, train_seed = job
    path = MODELS / f"{label.split()[0]}_{attack}_{train_seed}.pt"
    net = SchedulerNet(trust_placement=placement)
    if path.exists():
        net.load_state_dict(torch.load(path, weights_only=False)["state_dict"])
    else:
        net = train(world(attack, True, LUST_TRAIN, gate),
                    PPOConfig(iterations=ITERATIONS, episode_seed_base=train_seed),
                    net=net, log=lambda *a, **k: None)
        MODELS.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": net.state_dict(), "attack": attack, "trust_placement": placement,
                    "trust_gate": gate, "world": "LuST"}, path)
    rows = []
    for evaluated in [attack] + (["careful"] if attack == "camouflaged" else []):
        for seed in EVAL_SEEDS:
            cfg = world(evaluated, True, LUST_TEST, gate).with_seed(seed)
            cfg = replace(cfg, horizon_s=EVAL_HORIZON)
            policy = LearnedPolicy(cfg, net=net, train=False, stochastic=True)
            rows.append(evaluate(Simulation(cfg, policy=policy), label, evaluated, seed, train_seed))
    return rows


def by_seed(rows, row, attack, key) -> Dict[int, float]:
    out: Dict[int, List[float]] = {}
    for r in rows:
        if r["row"] == row and r["attack"] == attack:
            out.setdefault(r["seed"], []).append(r[key])
    return {s: statistics.fmean(v) for s, v in out.items()}


def paired(a: Dict[int, float], b: Dict[int, float]) -> str:
    d = [b[s] - a[s] for s in sorted(a) if s in b]
    m = statistics.fmean(d)
    h = T_CRIT.get(len(d), 2.776) * statistics.stdev(d) / len(d) ** 0.5
    tag = "" if (m - h) * (m + h) > 0 else " n.s."
    return f"{m * 100:+6.2f} [{(m - h) * 100:+6.2f}, {(m + h) * 100:+6.2f}]{tag}"


def report(rows: List[Dict]) -> None:
    rule, ai, blind = "3b trust-threshold", "8 GAT+MAPPO", "6b no trust anywhere"
    keys = (("sc_exposure", "urgent to attackers"), ("sc_miss", "urgent missed"),
            ("sc_on_car", "urgent on car"), ("all_miss", "all missed"))
    print(f"\n  held-out LuST traffic, {EVAL_HORIZON:.0f} s runs, {len(EVAL_SEEDS)} seeds; cold start = "
          f"jobs created before {WARMUP:.0f} s, steady state = after\n")
    for window in ("cold", "steady"):
        print(f"  ===== {'COLD START' if window == 'cold' else 'STEADY STATE'} =====")
        for a in ("obvious", "subtle", "camouflaged", "careful"):
            print(f"  {a}")
            for row in (rule, ai, blind):
                print(f"    {row:<24}" + "".join(
                    f"  {n} {statistics.fmean(by_seed(rows, row, a, f'{window}_{k}').values()):6.2%}"
                    for k, n in keys))
            for k, n in keys[:2]:
                key = f"{window}_{k}"
                print(f"    AI - rule      {n:<20}{paired(by_seed(rows, rule, a, key), by_seed(rows, ai, a, key))}")
                print(f"    no trust - AI  {n:<20}{paired(by_seed(rows, ai, a, key), by_seed(rows, blind, a, key))}")


def save(rows: List[Dict]) -> None:
    RESULTS.parent.mkdir(exist_ok=True)
    with RESULTS.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.report:
        report([json.loads(line) for line in RESULTS.open()])
        return 0
    jobs = [(label, placement, gate, a, ts) for label, placement, gate in LEARNED
            for a in ("obvious", "subtle", "camouflaged") for ts in TRAIN_SEEDS]
    rows: List[Dict] = []
    started = time.time()
    with ProcessPoolExecutor(WORKERS) as pool:
        rule_futures = [pool.submit(rule_job, (a, s)) for a in ATTACKS for s in EVAL_SEEDS]
        futures = [pool.submit(learned_job, j) for j in jobs]
        for f in as_completed(rule_futures):
            rows.append(f.result())
        save(rows)
        print(f"  rule runs done, {(time.time() - started) / 60:.0f} min", flush=True)
        for i, f in enumerate(as_completed(futures), 1):
            rows += f.result()
            save(rows)
            print(f"  {i}/{len(jobs)} policies done, {(time.time() - started) / 60:.0f} min", flush=True)
    report(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
