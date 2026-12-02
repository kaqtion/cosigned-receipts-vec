"""Phase 15: everything on real traffic (D-48).

Phases 7 and 9 (the brief's eight baselines, D-34, and the ledger-speed sweep, D-38) were measured
on the ring road with 45 s runs, and phases 12-13 (whitewashing, the twin and pipelines) on LuST but
with 45 s runs that the cold start dominates. This re-runs all four with the final design of
phase 14 (D-46): trained on LuST 07:30-08:00, tested on held-out 08:00-08:30 traffic, 300 s runs,
five test seeds, new default defences, every job logged so each run splits into the first minute
and steady state.

  baselines  every row of D-34 against four attackers (obvious, subtle, camouflaged, careful).
             Learned rows: three training seeds each against obvious, subtle and camouflaged;
             camouflage-trained networks also face the careful attacker. Rows 8 and 6b reuse the
             phase 14 networks. Row 4 is one agent for the whole corridor: one 1,200 m zone with
             the same 60 parked helpers and 6 edge servers, so it faces the same traffic.
  ledger     the trust-threshold rule and GAT+MAPPO (phase 14 networks) at four ledger speeds,
             with the new default defences otherwise.
  whitewash  phase 12's arms, 300 s.
  twin       phase 13's arms (rule against twin rule, with and without pipelines), 300 s.

Learned evaluation runs seed torch per run, so they reproduce exactly. Finished jobs are appended to
results/phase15_<stage>.jsonl as they complete and skipped on a re-run, so the run can resume.

Run:  python -u -m experiments.phase15_lust_all                  # all stages, ~7-8 hours
      python -u -m experiments.phase15_lust_all --stage ledger   # one stage
      python -u -m experiments.phase15_lust_all --report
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
from typing import Dict, List, Optional

from experiments.phase11_final import ATTACKS, TRAIN_SEEDS, world
from verisched.config import SimConfig
from verisched.enums import Criticality, Outcome
from verisched.env import Simulation
from verisched.traces import LUST_TEST, LUST_TRAIN

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
MODELS = ROOT / "checkpoints" / "phase15"
PHASE14_MODELS = ROOT / "checkpoints" / "phase14"
EVAL_SEEDS = (86011, 86017, 86027, 86029, 86041)
EVAL_HORIZON = 300.0
WARMUP = 60.0
ITERATIONS = 60
WORKERS = 10
T_CRIT = {3: 4.303, 5: 2.776}
SC = Criticality.SAFETY_CRITICAL.value
MISSED = {Outcome.LATE.value, Outcome.DROPPED.value, Outcome.ORPHANED.value}
CORRUPTED = Outcome.CORRUPTED.value
TRAINED_AGAINST = ("obvious", "subtle", "camouflaged")

HEURISTICS = (
    ("1 round robin", "round_robin"),
    ("2 minimum completion time", "mct"),
    ("3 mobility-aware", "mobility_aware"),
    ("3b trust-threshold", "trust_threshold"),
)
# label, encoder, trust placement, single zone, trust gate, migration, phase 14 model prefix
LEARNED = (
    ("4 single-agent PPO", "gat", "feature", True, True, True, None),
    ("5 MAPPO without GNN", "mlp", "feature", False, True, True, None),
    ("6a no trust in network", "gat", "none", False, True, True, None),
    ("6b no trust anywhere", "gat", "none", False, False, True, "6b"),
    ("7 scalar trust", "gat", "scalar", False, True, True, None),
    ("8 proposed (GAT+MAPPO)", "gat", "feature", False, True, True, "8"),
    ("8m proposed without migration", "gat", "feature", False, True, False, None),
)
LEDGER = (("5.01 s", 2.0, 1.0), ("2.51 s", 1.0, 0.5), ("1.26 s", 0.5, 0.25), ("0.61 s", 0.25, 0.1))
WHITEWASH = (
    ("no whitewashing", False, False, False),
    ("whitewashing, attackers spread", True, False, False),
    ("whitewashing, attackers spread + deposits", True, False, True),
    ("whitewashing, one bad operator", True, True, False),
    ("whitewashing, one bad operator + deposits", True, True, True),
)


# ------------------------------------------------------------------------------- measurement

def windows(log: List[tuple]) -> Dict[str, float]:
    """Urgent-job and all-job measures for the first minute and for steady state."""
    out: Dict[str, float] = {}
    for name, keep in (("cold", lambda t: t < WARMUP), ("steady", lambda t: t >= WARMUP)):
        jobs = [r for r in log if keep(r[0])]
        urgent = [r for r in jobs if r[1] == SC]
        n, a = max(1, len(urgent)), max(1, len(jobs))
        times = sorted(r[5] for r in urgent if r[5] is not None)
        out.update({
            f"{name}_sc_exposure": sum(r[3] for r in urgent) / n,
            # Sent to an attacker that cheats this car; differs only for operator-selective ones.
            f"{name}_sc_targeted": sum(r[7] for r in urgent if len(r) > 7) / n,
            f"{name}_sc_miss": sum(r[2] in MISSED for r in urgent) / n,
            # Harm that reached the car: an urgent job that went to an attacker and was then
            # missed (dropped, late, lost) or came back wrong.
            f"{name}_sc_harmed": sum(r[3] and (r[2] in MISSED or r[2] == CORRUPTED) for r in urgent) / n,
            f"{name}_sc_wrong": sum(r[2] == CORRUPTED for r in urgent) / n,
            f"{name}_sc_on_car": sum(r[4] for r in urgent) / n,
            f"{name}_all_miss": sum(r[2] in MISSED for r in jobs) / a,
            f"{name}_sc_mean_ms": 1000.0 * statistics.fmean(times) if times else 0.0,
            f"{name}_sc_p95_ms": 1000.0 * times[int(0.95 * (len(times) - 1))] if times else 0.0,
            f"{name}_energy_mj": 1000.0 * statistics.fmean(r[6] for r in jobs) if jobs else 0.0,
            f"{name}_sc_jobs": len(urgent),
        })
    return out


def lust(attack: str, window, gate: bool = True, single_zone: bool = False,
         migration: bool = True) -> SimConfig:
    cfg = world(attack, True, window, gate)
    if single_zone:
        # One agent for the whole corridor, with the three zones' helpers and edge servers.
        cfg = replace(cfg, zones=replace(cfg.zones, n_zones=1, zone_length_m=3 * cfg.zones.zone_length_m),
                      churn=replace(cfg.churn, target_population=3 * cfg.churn.target_population,
                                    n_static_nodes=3 * cfg.churn.n_static_nodes))
    if not migration:
        cfg = replace(cfg, migration=replace(cfg.migration, enabled=False, transfer_enabled=False))
    return cfg


def run_sim(sim: Simulation):
    """Run, and return the windowed measures with the run's result."""
    r = sim.run()
    out = windows(sim.task_log)
    out["migrations"] = float(r.migration_count)
    return out, r


def learned_policy(cfg: SimConfig, net, seed: int):
    import torch
    from verisched.learning.policy import LearnedPolicy
    torch.manual_seed(seed)
    return LearnedPolicy(cfg, net=net, train=False, stochastic=True)


def load_or_train(label: str, encoder: str, placement: str, single: bool, gate: bool,
                  migration: bool, prefix: Optional[str], attack: str, train_seed: int):
    import torch
    from verisched.learning.model import SchedulerNet
    from verisched.learning.train import PPOConfig, train
    net = SchedulerNet(trust_placement=placement, encoder=encoder)
    path = (PHASE14_MODELS / f"{prefix}_{attack}_{train_seed}.pt" if prefix
            else MODELS / f"{label.split()[0]}_{attack}_{train_seed}.pt")
    if path.exists():
        net.load_state_dict(torch.load(path, weights_only=False)["state_dict"])
        return net
    net = train(lust(attack, LUST_TRAIN, gate, single, migration),
                PPOConfig(iterations=ITERATIONS, episode_seed_base=train_seed),
                net=net, log=lambda *a, **k: None)
    MODELS.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "attack": attack, "encoder": encoder,
                "trust_placement": placement, "single_zone": single, "trust_gate": gate,
                "migration": migration, "world": "LuST"}, path)
    return net


# ------------------------------------------------------------------------------- jobs

def notrust_job(job) -> List[Dict]:
    """A heuristic with no ledger, no trust and no eligibility gate: every helper's claim taken at face value."""
    label, name, attack, seed = job
    cfg = replace(lust(attack, LUST_TEST).with_seed(seed), horizon_s=EVAL_HORIZON).no_trust()
    return [{"stage": "notrust", "row": label, "attack": attack, "seed": seed, "train_seed": None,
             **run_sim(Simulation(cfg, policy_name=name))[0]}]


def heuristic_job(job) -> List[Dict]:
    label, name, attack, seed = job
    cfg = replace(lust(attack, LUST_TEST).with_seed(seed), horizon_s=EVAL_HORIZON)
    return [{"stage": "baselines", "row": label, "attack": attack, "seed": seed, "train_seed": None,
             **run_sim(Simulation(cfg, policy_name=name))[0]}]


def learned_job(job) -> List[Dict]:
    import torch
    torch.set_num_threads(1)
    (label, encoder, placement, single, gate, migration, prefix), attack, train_seed = job
    net = load_or_train(label, encoder, placement, single, gate, migration, prefix, attack, train_seed)
    rows = []
    for evaluated in [attack] + (["careful"] if attack == "camouflaged" else []):
        for seed in EVAL_SEEDS:
            cfg = replace(lust(evaluated, LUST_TEST, gate, single, migration).with_seed(seed),
                          horizon_s=EVAL_HORIZON)
            rows.append({"stage": "baselines", "row": label, "attack": evaluated, "seed": seed,
                         "train_seed": train_seed,
                         **run_sim(Simulation(cfg, policy=learned_policy(cfg, net, seed + train_seed)))[0]})
    return rows


def ledger_job(job) -> List[Dict]:
    import torch
    torch.set_num_threads(1)
    (lag, block, cache), policy, attack, train_seed = job
    trained = "camouflaged" if attack == "careful" else attack
    rows = []
    for seed in EVAL_SEEDS:
        cfg = replace(lust(attack, LUST_TEST).with_seed(seed), horizon_s=EVAL_HORIZON)
        cfg = cfg.with_ledger_timing(block, cache)
        if policy == "rule":
            sim = Simulation(cfg, policy_name="trust_threshold")
        else:
            net = load_or_train(*LEARNED[5], trained, train_seed)
            sim = Simulation(cfg, policy=learned_policy(cfg, net, seed + train_seed))
        rows.append({"stage": "ledger", "lag": lag, "row": policy, "attack": attack, "seed": seed,
                     "train_seed": train_seed, **run_sim(sim)[0]})
    return rows


def whitewash_job(job) -> List[Dict]:
    name, whitewash, concentrated, deposits, seed = job
    cfg = replace(lust("obvious", LUST_TEST).with_seed(seed), horizon_s=EVAL_HORIZON)
    cfg = replace(cfg, attack=replace(cfg.attack, whitewash=whitewash,
                                      attacker_operators=1 if concentrated else 0),
                  operators=replace(cfg.operators, enabled=deposits))
    sim = Simulation(cfg, policy_name="trust_threshold")
    row, r = run_sim(sim)
    refused = sim.ledgers[0].stats.refused_registrations
    return [{"stage": "whitewash", "row": name, "seed": seed, **row, "rejoins": float(r.whitewashes),
             "honest_refused": float(r.honest_refused),
             "attackers_refused": float(refused - r.honest_refused)}]


def twin_job(job) -> List[Dict]:
    policy, attack, dag, seed = job
    cfg = replace(lust(attack, LUST_TEST).with_seed(seed), horizon_s=EVAL_HORIZON)
    cfg = replace(cfg, dag=replace(cfg.dag, enabled=dag))
    row, r = run_sim(Simulation(cfg, policy_name=policy))
    return [{"stage": "twin", "row": policy, "attack": attack, "dag": dag, "seed": seed, **row,
             "dag_on_time": r.dag_on_time / max(1, r.dag_jobs),
             "dag_failed": r.dag_failed / max(1, r.dag_jobs)}]


# ------------------------------------------------------------------------------- scheduling

STAGES = ("baselines", "ledger", "whitewash", "twin", "notrust")


def results_path(stage: str) -> Path:
    return RESULTS / f"phase15_{stage}.jsonl"


def job_key(stage: str, job) -> str:
    if stage == "baselines" and isinstance(job[0], tuple):
        return f"{job[0][0]}|{job[1]}|{job[2]}"
    if stage == "ledger":
        return f"{job[0][0]}|{job[1]}|{job[2]}|{job[3]}"
    return "|".join(str(x) for x in job)


def jobs_for(stage: str) -> List[tuple]:
    if stage == "baselines":
        # Networks still to train first: they take longest, so the pool drains evenly.
        learned = [(row, a, ts) for row in LEARNED for a in TRAINED_AGAINST for ts in TRAIN_SEEDS]
        learned.sort(key=lambda j: j[0][6] is not None)
        rules = [(label, name, a, s) for label, name in HEURISTICS for a in ATTACKS for s in EVAL_SEEDS]
        return learned + rules
    if stage == "ledger":
        return ([(lag, "rule", a, None) for lag in LEDGER for a in ATTACKS]
                + [(lag, "ai", a, ts) for lag in LEDGER for a in ATTACKS for ts in TRAIN_SEEDS])
    if stage == "notrust":
        return [(label, name, a, s) for label, name in HEURISTICS[:3] for a in ATTACKS for s in EVAL_SEEDS]
    if stage == "whitewash":
        return [(*arm, s) for arm in WHITEWASH for s in EVAL_SEEDS]
    return [(p, a, d, s) for p in ("trust_threshold", "twin_threshold") for a in ATTACKS
            for d in (False, True) for s in EVAL_SEEDS]


def dispatch(stage: str, job) -> List[Dict]:
    if stage == "baselines":
        return learned_job(job) if isinstance(job[0], tuple) else heuristic_job(job)
    return {"ledger": ledger_job, "whitewash": whitewash_job, "twin": twin_job, "notrust": notrust_job}[stage](job)


def run_dispatch(arg) -> tuple:
    stage, job = arg
    return stage, job_key(stage, job), dispatch(stage, job)


def run_stages(stages) -> None:
    RESULTS.mkdir(exist_ok=True)
    todo = []
    for stage in stages:
        path = results_path(stage)
        done = set()
        if path.exists():
            done = {json.loads(line)["_key"] for line in path.open() if line.strip()}
        todo += [(stage, j) for j in jobs_for(stage) if job_key(stage, j) not in done]
    print(f"  {len(todo)} jobs to run on {WORKERS} workers", flush=True)
    started = time.time()
    with ProcessPoolExecutor(WORKERS) as pool:
        futures = [pool.submit(run_dispatch, arg) for arg in todo]
        for i, f in enumerate(as_completed(futures), 1):
            stage, key, rows = f.result()
            with results_path(stage).open("a") as out:
                for r in rows:
                    out.write(json.dumps({"_key": key, **r}) + "\n")
            print(f"  {i}/{len(todo)} done ({stage} {key}), {(time.time() - started) / 60:.0f} min", flush=True)


# ------------------------------------------------------------------------------- report

def load(stage: str) -> List[Dict]:
    path = results_path(stage)
    return [json.loads(line) for line in path.open() if line.strip()] if path.exists() else []


def by_seed(rows, key, **match) -> Dict[int, float]:
    """Mean over training seeds, keyed by test seed, so rows pair on the same world."""
    out: Dict[int, List[float]] = {}
    for r in rows:
        if all(r.get(k) == v for k, v in match.items()):
            out.setdefault(r["seed"], []).append(r[key])
    return {s: statistics.fmean(v) for s, v in out.items()}


def paired(a: Dict[int, float], b: Dict[int, float], scale: float = 100.0) -> str:
    seeds = sorted(set(a) & set(b))
    if len(seeds) < 2:
        return "n/a"
    d = [b[s] - a[s] for s in seeds]
    m = statistics.fmean(d)
    h = T_CRIT.get(len(d), 2.776) * statistics.stdev(d) / len(d) ** 0.5
    tag = "" if (m - h) * (m + h) > 0 else " n.s."
    return f"{m * scale:+.2f} [{(m - h) * scale:+.2f}, {(m + h) * scale:+.2f}]{tag}"


def mean(d: Dict[int, float]) -> float:
    return statistics.fmean(d.values()) if d else float("nan")


def report() -> None:
    keys = (("sc_exposure", "to attackers %", 100.0), ("sc_miss", "urgent missed %", 100.0),
            ("all_miss", "all missed %", 100.0), ("sc_p95_ms", "urgent p95 ms", 1.0),
            ("energy_mj", "car mJ/job", 1.0))
    rows = load("baselines")
    ref = LEARNED[5][0]
    labels = [h[0] for h in HEURISTICS] + [l[0] for l in LEARNED]
    for window in ("steady", "cold"):
        print(f"\n  ===== BASELINES, {window.upper()}; d = row minus proposed, paired =====")
        for a in ATTACKS:
            print(f"  {a}")
            for label in labels:
                line = f"    {label:<30}"
                for k, n, sc in keys:
                    line += f"  {n} {mean(by_seed(rows, f'{window}_{k}', row=label, attack=a)) * sc:7.2f}"
                if label != ref:
                    for k, n, sc in keys[:2]:
                        line += f"  d {n}: " + paired(by_seed(rows, f"{window}_{k}", row=ref, attack=a),
                                                      by_seed(rows, f"{window}_{k}", row=label, attack=a), sc)
                print(line)
    rows = load("ledger")
    if rows:
        print("\n  ===== LEDGER SPEED (steady state; first-minute misses in brackets) =====")
        for a in ATTACKS:
            print(f"  {a}")
            for policy in ("rule", "ai"):
                cells = []
                for lag, _, _ in LEDGER:
                    e = mean(by_seed(rows, "steady_sc_exposure", lag=lag, row=policy, attack=a))
                    m = mean(by_seed(rows, "steady_sc_miss", lag=lag, row=policy, attack=a))
                    c = mean(by_seed(rows, "cold_sc_miss", lag=lag, row=policy, attack=a))
                    cells.append(f"{lag}: exp {e:6.2%} miss {m:6.2%} ({c:6.2%})")
                print(f"    {policy:<5} " + " | ".join(cells))
                for k in ("steady_sc_exposure", "steady_sc_miss", "cold_sc_miss"):
                    print(f"          1.26 s minus 5.01 s, {k}: " + paired(
                        by_seed(rows, k, lag="5.01 s", row=policy, attack=a),
                        by_seed(rows, k, lag="1.26 s", row=policy, attack=a)))
    rows = load("notrust")
    if rows:
        print("\n  ===== HEURISTICS WITH NO TRUST AND NO GATE (steady state; first minute in brackets) =====")
        for label, _ in HEURISTICS[:3]:
            cells = []
            for a in ATTACKS:
                e = mean(by_seed(rows, "steady_sc_exposure", row=label, attack=a))
                m = mean(by_seed(rows, "steady_sc_miss", row=label, attack=a))
                c = mean(by_seed(rows, "cold_sc_exposure", row=label, attack=a))
                cells.append(f"{a}: to attackers {e:6.2%} ({c:6.2%}) missed {m:6.2%}")
            print(f"    {label:<28} " + " | ".join(cells))
    rows = load("whitewash")
    if rows:
        print("\n  ===== WHITEWASHING, 300 s, trust-threshold =====")
        for name, *_ in WHITEWASH:
            rs = [r for r in rows if r["row"] == name]
            if not rs:
                continue
            f = lambda k: statistics.fmean(r[k] for r in rs)
            print(f"    {name:<44} steady exp {f('steady_sc_exposure'):6.2%}  steady miss {f('steady_sc_miss'):6.2%}"
                  f"  first-minute miss {f('cold_sc_miss'):6.2%}  rejoins {f('rejoins'):6.1f}"
                  f"  honest refused {f('honest_refused'):5.1f}  attackers refused {f('attackers_refused'):5.1f}")
    rows = load("twin")
    if rows:
        print("\n  ===== TWIN RULE minus TRUST RULE, 300 s, steady state =====")
        for dag in (False, True):
            print(f"  {'with 30% pipelined efficiency jobs' if dag else 'ordinary jobs'}")
            for a in ATTACKS:
                line = f"    {a:<12}"
                for k in ("steady_sc_exposure", "steady_sc_miss", "steady_all_miss"):
                    line += f"  {k[7:]}: " + paired(by_seed(rows, k, row="trust_threshold", attack=a, dag=dag),
                                                    by_seed(rows, k, row="twin_threshold", attack=a, dag=dag))
                if dag:
                    for k in ("dag_on_time", "dag_failed"):
                        rule = mean(by_seed(rows, k, row="trust_threshold", attack=a, dag=dag))
                        twin = mean(by_seed(rows, k, row="twin_threshold", attack=a, dag=dag))
                        line += f"  {k} {rule:.1%} -> {twin:.1%}"
                print(line)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=STAGES, action="append")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if not args.report:
        run_stages(args.stage or STAGES)
    report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
