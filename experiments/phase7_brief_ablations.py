"""Phase 7: the brief's eight baselines, re-run on the brief-complete system (D-34).

Phase 4 ran the eight baselines on the pre-D-30 world, where vehicles had no position, the
critic saw one zone, nothing was ever rescheduled and the reward had no energy, load or
migration terms. Those gaps are closed now, so the table the brief asks for has to be re-run on
the system it describes - and at the full lie (dishonesty 1.0) as well as the mild one, since
phase 4 only ever reported 0.3.

One row beyond the brief: the proposed system with migration and transfer switched off. D-31
measured migration as harmful at its first tuning and neutral-to-mixed after, on a heuristic
policy with three seeds. This row is what decides whether it earns its place under the learner.

  1  Round Robin                          heuristic
  2  Minimum Completion Time              heuristic
  3  Mobility-aware                       heuristic
  3b Trust-threshold                      heuristic, the strongest non-learned defence
  4  Standard PPO (single agent, 1 zone)  learned; no neighbours, so no transfer
  5  MAPPO without GNN                    learned; MLP encoder, same inputs, no attention
  6a GNN-MAPPO, no trust in the network   learned; eligibility floor still applies
  6b GNN-MAPPO, no trust anywhere         learned; no floor either
  7  GNN-MAPPO, scalar trust              learned; four dimensions collapsed to one
  8  GNN-MAPPO, multidimensional trust    the proposed system
  8m 8 without migration or transfer      learned; D-31's open question

Every row is evaluated on seeds never used in development. Learned rows are trained on three
seeds; the table reports the mean and the spread across them. Differences against row 8 are
paired on evaluation seed, with intervals - an interval spanning zero is "not distinguishable",
never a trend (D-24).

Run:  python -u -m experiments.phase7_brief_ablations            # both dishonesty levels, hours
      python -u -m experiments.phase7_brief_ablations --smoke    # one iteration, one seed
      python -u -m experiments.phase7_brief_ablations --levels 1.0 --rows 8 8m --iterations 30
                                                                  # the medium check, ~40 min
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

import verisched.learning  # noqa: F401  - raises a clear message if torch is absent
import torch

from verisched.config import SimConfig
from verisched.enums import Criticality
from verisched.env import Simulation
from verisched.learning.model import SchedulerNet
from verisched.learning.policy import LearnedPolicy
from verisched.learning.train import PPOConfig, train

DISHONESTY = (1.0, 0.3)
TRAIN_SEEDS = (90000, 91000, 92000)
EVAL_SEEDS = (5101, 5113, 5119, 5147, 5153)
ITERATIONS = 60
HORIZON_S = 45.0
MAX_WORKERS = 6
T_CRIT = {3: 4.303, 5: 2.776}
RESULTS = Path(__file__).resolve().parent.parent / "results"

HEURISTICS = (
    ("1 round robin", "round_robin"),
    ("2 minimum completion time", "mct"),
    ("3 mobility-aware", "mobility_aware"),
    ("3b trust-threshold", "trust_threshold"),
)

# label, encoder, trust placement, zones, trust gate, migration
LEARNED = (
    ("4 single-agent PPO (1 zone)", "gat", "feature", 1, True, True),
    ("5 MAPPO without GNN", "mlp", "feature", 3, True, True),
    ("6a no trust in network", "gat", "none", 3, True, True),
    ("6b no trust anywhere", "gat", "none", 3, False, True),
    ("7 GNN-MAPPO, scalar trust", "gat", "scalar", 3, True, True),
    ("8 GNN-MAPPO, multidim trust", "gat", "feature", 3, True, True),
    ("8m 8 without migration", "gat", "feature", 3, True, False),
)


def base(dishonesty: float, zones: int = 3, trust_gate: bool = True,
         migration: bool = True) -> SimConfig:
    cfg = replace(SimConfig().pre_d40(), horizon_s=HORIZON_S)
    cfg = replace(cfg, attack=replace(
        cfg.attack,
        lies_about_resources=dishonesty > 0.0,
        queue_lie_fraction=1.0 - dishonesty,
        capability_lie_aggression=0.9 * dishonesty,
    ), trust_floor_enabled=trust_gate)
    if not migration:
        cfg = replace(cfg, migration=replace(cfg.migration, enabled=False,
                                             transfer_enabled=False))
    return cfg.with_zones(n_zones=zones, move_probability=0.5, trust_mode="shared")


def _metrics(result) -> Dict[str, float]:
    sc = result.per_class[Criticality.SAFETY_CRITICAL]
    return {
        "sc_exposure": result.safety_critical_exposure,
        "sc_miss": sc.deadline_miss_rate,
        "sc_p95_ms": sc.p95_response_s * 1000.0,
        "sc_onboard": sc.local_fallback_rate,
        "all_miss": (sum(m.late + m.dropped + m.orphaned for m in result.per_class.values())
                     / max(1, sum(m.settled for m in result.per_class.values()))),
        "energy_mj": result.mean_vehicle_energy_j * 1000.0,
        "migrations": float(result.migration_count),
        "transfers": float(result.transfers),
    }


def evaluate_heuristic(job) -> List[Dict]:
    label, name, dishonesty, seeds = job
    cfg = base(dishonesty)
    return [{"row": label, "dishonesty": dishonesty, "train_seed": None, "eval_seed": s,
             **_metrics(Simulation(cfg.with_seed(s), policy_name=name).run())} for s in seeds]


def train_and_evaluate(job) -> List[Dict]:
    torch.set_num_threads(1)
    label, encoder, placement, zones, gate, migration, dishonesty, seed, iterations, seeds = job
    cfg = base(dishonesty, zones, gate, migration)
    net = train(cfg, PPOConfig(iterations=iterations, episode_seed_base=seed),
                net=SchedulerNet(trust_placement=placement, encoder=encoder),
                log=lambda *a, **k: None)
    rows = []
    for eval_seed in seeds:
        run_cfg = cfg.with_seed(eval_seed)
        policy = LearnedPolicy(run_cfg, net=net, train=False, stochastic=True)
        rows.append({"row": label, "dishonesty": dishonesty, "train_seed": seed,
                     "eval_seed": eval_seed, **_metrics(Simulation(run_cfg, policy=policy).run())})
    return rows


def per_eval_seed(rows: List[Dict], label: str, key: str) -> Dict[int, float]:
    """Average over training seeds, keyed by evaluation seed, so rows pair on the world."""
    by: Dict[int, List[float]] = {}
    for r in rows:
        if r["row"] == label:
            by.setdefault(r["eval_seed"], []).append(r[key])
    return {s: statistics.fmean(v) for s, v in by.items()}


def report(rows: List[Dict], dishonesty: float) -> None:
    labels = [h[0] for h in HEURISTICS] + [l[0] for l in LEARNED]
    present = [l for l in labels if any(r["row"] == l for r in rows)]
    cols = [("sc_exposure", "SC exposure", ".2%"), ("sc_miss", "SC miss", ".1%"),
            ("sc_p95_ms", "SC p95 ms", ".1f"), ("all_miss", "all miss", ".1%"),
            ("energy_mj", "vehicle mJ", ".1f"), ("migrations", "migrations", ".0f")]
    print()
    print("=" * 118)
    print(f"  The brief's baselines, brief-complete system, dishonesty {dishonesty:.1f}, "
          f"{len(EVAL_SEEDS)} held-out evaluation seeds")
    print("=" * 118)
    print(f"  {'row':<32}" + "".join(f"{n:>13}" for _, n, _ in cols) + f"{'+/- train':>12}")
    for label in present:
        mine = [r for r in rows if r["row"] == label]
        cells = "".join(f"{statistics.fmean(r[k] for r in mine):>13{f}}" for k, _, f in cols)
        by_train: Dict[int, List[float]] = {}
        for r in mine:
            if r["train_seed"] is not None:
                by_train.setdefault(r["train_seed"], []).append(r["sc_exposure"])
        spread = (statistics.pstdev([statistics.fmean(v) for v in by_train.values()])
                  if len(by_train) > 1 else 0.0)
        print(f"  {label:<32}{cells}{spread:>12.4f}")

    ref = "8 GNN-MAPPO, multidim trust"
    if ref not in present:
        return
    print()
    print(f"  Against row 8, paired on evaluation seed:")
    for label in present:
        if label == ref:
            continue
        for key, name, fmt in cols[:2]:
            a, b = per_eval_seed(rows, ref, key), per_eval_seed(rows, label, key)
            seeds = sorted(set(a) & set(b))
            d = [b[s] - a[s] for s in seeds]
            if len(d) < 2:
                continue
            mean = statistics.fmean(d)
            half = T_CRIT.get(len(d), 2.776) * statistics.stdev(d) / len(d) ** 0.5
            sig = (mean - half) * (mean + half) > 0
            print(f"    {label:<32}{name:<13}{mean:+{fmt}}  [{mean - half:+{fmt}}, "
                  f"{mean + half:+{fmt}}]{'' if sig else '  (includes 0)'}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--levels", type=float, nargs="+", default=None,
                        help="dishonesty levels to run (default: 1.0 and 0.3)")
    parser.add_argument("--rows", nargs="+", default=None,
                        help="learned rows to train, by their leading id, e.g. 8 8m 5")
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--tag", default="", help="suffix for the results files")
    args = parser.parse_args()
    iterations = 1 if args.smoke else (args.iterations or ITERATIONS)
    train_seeds = TRAIN_SEEDS[:1] if args.smoke else TRAIN_SEEDS
    eval_seeds = EVAL_SEEDS[:1] if args.smoke else EVAL_SEEDS
    levels = DISHONESTY[:1] if args.smoke else tuple(args.levels or DISHONESTY)
    learned = LEARNED if not args.rows else tuple(
        spec for spec in LEARNED if spec[0].split()[0] in args.rows)

    RESULTS.mkdir(exist_ok=True)
    name = "phase7_smoke" if args.smoke else "phase7_brief_ablations" + (
        f"_{args.tag}" if args.tag else "")
    out = RESULTS / f"{name}.jsonl"
    out.write_text("")
    start = time.time()
    for dishonesty in levels:
        rows: List[Dict] = []
        for h in HEURISTICS:
            rows += evaluate_heuristic((*h, dishonesty, eval_seeds))
        jobs = [(*spec, dishonesty, seed, iterations, eval_seeds)
                for spec in learned for seed in train_seeds]
        print(f"[{time.time() - start:7.0f}s] dishonesty {dishonesty}: heuristics done, "
              f"training {len(jobs)} policies ({iterations} iterations each)", flush=True)
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
            futures = {pool.submit(train_and_evaluate, j): j for j in jobs}
            for done, fut in enumerate(as_completed(futures), start=1):
                result = fut.result()
                rows += result
                job = futures[fut]
                mean_exp = statistics.fmean(r["sc_exposure"] for r in result)
                mean_miss = statistics.fmean(r["sc_miss"] for r in result)
                print(f"[{time.time() - start:7.0f}s]   {done:2d}/{len(jobs)}  {job[0]:<30} "
                      f"seed {job[7]}  exposure {mean_exp:.2%}  miss {mean_miss:.1%}", flush=True)
        with out.open("a") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        report(rows, dishonesty)
        sys.stdout.flush()
    print(f"\nfinished in {(time.time() - start) / 60:.0f} min; rows in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
