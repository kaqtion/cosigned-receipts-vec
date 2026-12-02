"""Phase 11: the final evaluation, on real traffic (D-40).

Everything here runs on the LuST stretch replayed from SUMO (D-39): learned policies train on
07:30-08:00 traffic, and every number is measured on 08:00-08:30 traffic with seeds never used
before. Four attackers:

  obvious      the default liar at full dishonesty (1.0)
  subtle       the default liar at dishonesty 0.3
  camouflaged  reports its true hardware and lies only about its queue, so its claims look like
               an honest node's (D-37's open question: does trust matter when the lie has no
               shape?)
  careful      no resource lie at all; drops urgent work and files false completion claims
               (D-36's open hole)

Stage A (``--stage rules``, minutes): the trust-threshold rule under the current defaults and
under ``SimConfig.hardened()`` - faster ledger plus the urgent dispute detector. Decides the
default for stage B.

Stage B (``--stage learned``, about two hours): GAT+MAPPO (row 8) and the same network with no
trust anywhere (row 6b), three training seeds each, per attacker, against the rule. Row 6b
against row 8 under the camouflaged liar is the test D-37 asked for.

Run:  python -u -m experiments.phase11_final --stage rules
      python -u -m experiments.phase11_final --stage learned [--hardened]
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

from verisched.config import SimConfig
from verisched.enums import Criticality
from verisched.env import Simulation
from verisched.traces import LUST_TEST, LUST_TRACE, LUST_TRAIN

RULE_SEEDS = (81001, 81011, 81013, 81019, 81031, 81037, 81041)
EVAL_SEEDS = (82001, 82009, 82013, 82021, 82031)
TRAIN_SEEDS = (93000, 94000, 95000)
ITERATIONS = 60
HORIZON_S = 45.0
WORKERS = 6
T_CRIT = {3: 4.303, 5: 2.776, 7: 2.447}
RESULTS = Path(__file__).resolve().parent.parent / "results"
SC = Criticality.SAFETY_CRITICAL

ATTACKS = {
    "obvious": dict(lies_about_resources=True, queue_lie_fraction=0.0, capability_lie_aggression=0.9),
    "subtle": dict(lies_about_resources=True, queue_lie_fraction=0.7, capability_lie_aggression=0.27),
    "camouflaged": dict(lies_about_resources=True, camouflage=True, queue_lie_fraction=0.0),
    "careful": dict(lies_about_resources=False),
}

# label, trust placement, trust gate
LEARNED = (("8 GAT+MAPPO", "feature", True), ("6b no trust anywhere", "none", False))


def world(attack: str, hardened: bool, window, trust_gate: bool = True) -> SimConfig:
    cfg = replace(SimConfig(), horizon_s=HORIZON_S, trust_floor_enabled=trust_gate)
    cfg = replace(cfg, attack=replace(cfg.attack, **ATTACKS[attack]))
    cfg = cfg.with_trace(LUST_TRACE, window)
    return cfg.hardened() if hardened else cfg.pre_d40()


def metrics(sim: Simulation) -> Dict[str, float]:
    r = sim.run()
    sc = r.per_class[SC]
    reg = sim.ledgers[0].dispute_registry
    return {
        "sc_exposure": r.safety_critical_exposure,
        "sc_miss": sc.deadline_miss_rate,
        "sc_on_car": sc.local_fallback_rate,
        "all_miss": (sum(m.late + m.dropped + m.orphaned for m in r.per_class.values())
                     / max(1, sum(m.settled for m in r.per_class.values()))),
        "energy_mj": r.mean_vehicle_energy_j * 1000.0,
        "honest_flagged": float(sum(1 for n, rec in reg.urgent.items()
                                    if rec.flagged and not sim._was_malicious.get(n))),
    }


def rule_job(job) -> Dict:
    attack, hardened, seed = job
    cfg = world(attack, hardened, LUST_TEST).with_seed(seed)
    return {"row": "3b trust-threshold", "attack": attack, "hardened": hardened, "seed": seed,
            "train_seed": None, **metrics(Simulation(cfg, policy_name="trust_threshold"))}


def learned_job(job) -> List[Dict]:
    import torch
    torch.set_num_threads(1)
    from verisched.learning.model import SchedulerNet
    from verisched.learning.policy import LearnedPolicy
    from verisched.learning.train import PPOConfig, train
    label, placement, gate, attack, hardened, train_seed = job
    net = train(world(attack, hardened, LUST_TRAIN, gate),
                PPOConfig(iterations=ITERATIONS, episode_seed_base=train_seed),
                net=SchedulerNet(trust_placement=placement), log=lambda *a, **k: None)
    rows = []
    # Networks trained against the camouflaged liar are also tested on the careful attacker:
    # both drop urgent work and contest it, and neither lies about hardware.
    for evaluated in [attack] + (["careful"] if attack == "camouflaged" else []):
        for seed in EVAL_SEEDS:
            cfg = world(evaluated, hardened, LUST_TEST, gate).with_seed(seed)
            policy = LearnedPolicy(cfg, net=net, train=False, stochastic=True)
            rows.append({"row": label, "attack": evaluated, "hardened": hardened, "seed": seed,
                         "train_seed": train_seed, **metrics(Simulation(cfg, policy=policy))})
    return rows


def by_seed(rows, row, attack, hardened, key) -> Dict[int, float]:
    out: Dict[int, List[float]] = {}
    for r in rows:
        if (r["row"], r["attack"], r["hardened"]) == (row, attack, hardened):
            out.setdefault(r["seed"], []).append(r[key])
    return {s: statistics.fmean(v) for s, v in out.items()}


def paired(a: Dict[int, float], b: Dict[int, float]) -> str:
    d = [b[s] - a[s] for s in sorted(a)]
    m = statistics.fmean(d)
    h = T_CRIT.get(len(d), 2.447) * statistics.stdev(d) / len(d) ** 0.5
    tag = "" if (m - h) * (m + h) > 0 else " n.s."
    return f"{m * 100:+6.2f} [{(m - h) * 100:+6.2f}, {(m + h) * 100:+6.2f}]{tag}"


KEYS = (("sc_exposure", "urgent to attackers"), ("sc_miss", "urgent missed"),
        ("sc_on_car", "urgent on car"), ("all_miss", "all missed"))


def stage_rules() -> None:
    jobs = [(a, h, s) for a in ATTACKS for h in (False, True) for s in RULE_SEEDS]
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(rule_job, jobs))
    save(rows, "phase11_rules")
    print(f"\n  trust-threshold on held-out LuST traffic, {len(RULE_SEEDS)} seeds, "
          f"{HORIZON_S:.0f} s. Hardened = 0.5 s blocks + urgent detector.\n")
    print(f"  {'attacker':<13}{'setting':<10}" + "".join(f"{n:>22}" for _, n in KEYS)
          + f"{'honest flagged':>16}")
    for a in ATTACKS:
        for h in (False, True):
            ms = [statistics.fmean(by_seed(rows, "3b trust-threshold", a, h, k).values())
                  for k, _ in KEYS]
            hf = statistics.fmean(by_seed(rows, "3b trust-threshold", a, h, "honest_flagged").values())
            print(f"  {a if not h else '':<13}{'hardened' if h else 'current':<10}"
                  + "".join(f"{m:>22.2%}" for m in ms) + f"{hf:>16.1f}")
        print(f"  {'':<13}{'change':<10}" + "".join(
            f"{paired(by_seed(rows, '3b trust-threshold', a, False, k), by_seed(rows, '3b trust-threshold', a, True, k)):>22}"
            for k, _ in KEYS[:2]))


def stage_learned(hardened: bool) -> None:
    jobs = [(label, placement, gate, a, hardened, ts) for label, placement, gate in LEARNED
            for a in ("obvious", "subtle", "camouflaged") for ts in TRAIN_SEEDS]
    rule_jobs = [(a, hardened, s) for a in ATTACKS for s in EVAL_SEEDS]
    rows: List[Dict] = []
    started = time.time()
    with ProcessPoolExecutor(WORKERS) as pool:
        rows += list(pool.map(rule_job, rule_jobs))
        futures = [pool.submit(learned_job, j) for j in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            rows += f.result()
            save(rows, "phase11_learned")
            print(f"  {i}/{len(jobs)} policies done, {(time.time() - started) / 60:.0f} min", flush=True)
    report(rows, hardened)


def report(rows: List[Dict], hardened: bool) -> None:
    rule, ai, blind = "3b trust-threshold", "8 GAT+MAPPO", "6b no trust anywhere"
    print(f"\n  held-out LuST traffic, {len(EVAL_SEEDS)} seeds; learned rows averaged over "
          f"{len(TRAIN_SEEDS)} training seeds; setting: {'hardened' if hardened else 'current'}\n")
    for a in ("obvious", "subtle", "camouflaged", "careful"):
        print(f"  {a}")
        for row in (rule, ai, blind):
            print(f"    {row:<24}" + "".join(
                f"  {n} {statistics.fmean(by_seed(rows, row, a, hardened, k).values()):6.2%}"
                for k, n in KEYS))
        for k, n in KEYS[:2]:
            print(f"    AI - rule      {n:<20}{paired(by_seed(rows, rule, a, hardened, k), by_seed(rows, ai, a, hardened, k))}")
            print(f"    no trust - AI  {n:<20}{paired(by_seed(rows, ai, a, hardened, k), by_seed(rows, blind, a, hardened, k))}")


def save(rows: List[Dict], name: str) -> None:
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / f"{name}.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["rules", "learned", "report"], required=True)
    parser.add_argument("--hardened", action="store_true")
    args = parser.parse_args()
    if args.stage == "rules":
        stage_rules()
    elif args.stage == "learned":
        stage_learned(args.hardened)
    else:
        rows = [json.loads(line) for line in (RESULTS / "phase11_learned.jsonl").open()]
        report(rows, args.hardened)
    return 0


if __name__ == "__main__":
    sys.exit(main())
