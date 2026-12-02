"""Phase 2e: the learned policy across dishonesty regimes, with training-seed spread.

Two gaps in the phase 2d result, both named there rather than discovered later:

  * it was a **single training run**, so 8.6% miss could be a lucky seed;
  * it was measured only at **d = 1.0**, the full-lie regime, when D-17 names the mild-lie
    regime (d ~ 0.2-0.4) as the place the hard trust floor is net-harmful and therefore the
    place a learned policy has something to win.

So: three training seeds per dishonesty level, each evaluated on the same held-out evaluation
seeds, reported as mean and spread across *training* seeds. Training runs are independent, so
they are parallelised; each worker is pinned to one torch thread to avoid oversubscription.

Evaluation samples from the policy rather than taking its argmax. That is not a convenience:
the policy learns to spread load by randomising, and greedy evaluation of the same weights
turns 8.6% misses into 58.5% (phase 2d). Reporting an argmax number for a policy trained to be
stochastic measures a different policy.

Run:  python -u -m experiments.phase2e_regimes
"""

from __future__ import annotations

import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Dict, List

import verisched.learning  # noqa: F401  - raises a clear message if torch is absent
import torch

from verisched.config import SimConfig
from verisched.enums import Criticality
from verisched.env import Simulation
from verisched.learning.policy import LearnedPolicy
from verisched.learning.train import PPOConfig, train
from verisched.report import format_table, write_csv

DISHONESTY = (0.2, 0.3, 0.4, 1.0)
TRAIN_SEEDS = (90000, 91000, 92000)
EVAL_SEEDS = (4101, 4111, 4127, 4133, 4139, 4153, 4157)
BASELINES = ("round_robin", "mct", "trust_threshold")
ITERATIONS = 40
RESULTS = Path(__file__).resolve().parent.parent / "results"


def config_for(dishonesty: float) -> SimConfig:
    cfg = replace(SimConfig(), horizon_s=45.0)
    return replace(cfg, attack=replace(
        cfg.attack,
        lies_about_resources=dishonesty > 0.0,
        queue_lie_fraction=1.0 - dishonesty,
        capability_lie_aggression=0.9 * dishonesty,
    ))


def _metrics(result) -> Dict[str, float]:
    sc = result.per_class[Criticality.SAFETY_CRITICAL]
    return {
        "sc_exposure": result.safety_critical_exposure,
        "sc_miss": sc.deadline_miss_rate,
        "sc_p95_ms": sc.p95_response_s * 1000.0,
        "sc_local": sc.local_fallback_rate,
        "reward": result.total_reward,
    }


def evaluate_baseline(cfg: SimConfig, policy_name: str) -> Dict[str, float]:
    rows = [_metrics(Simulation(cfg.with_seed(s), policy_name=policy_name).run())
            for s in EVAL_SEEDS]
    return {k: statistics.fmean(r[k] for r in rows) for k in rows[0]}


def train_and_evaluate(args) -> Dict[str, float]:
    """One training run, then evaluation on the held-out seeds. Runs in its own process."""
    torch.set_num_threads(1)
    dishonesty, train_seed = args
    cfg = config_for(dishonesty)
    net = train(cfg, PPOConfig(iterations=ITERATIONS, episode_seed_base=train_seed),
                log=lambda *a, **k: None)
    rows = []
    for seed in EVAL_SEEDS:
        run_cfg = cfg.with_seed(seed)
        policy = LearnedPolicy(run_cfg, net=net, train=False, stochastic=True)
        rows.append(_metrics(Simulation(run_cfg, policy=policy).run()))
    out = {k: statistics.fmean(r[k] for r in rows) for k in rows[0]}
    out["dishonesty"] = dishonesty
    out["train_seed"] = train_seed
    return out


def main() -> int:
    jobs = [(d, s) for d in DISHONESTY for s in TRAIN_SEEDS]
    print(f"training {len(jobs)} policies ({len(DISHONESTY)} regimes x {len(TRAIN_SEEDS)} seeds, "
          f"{ITERATIONS} iterations each), in parallel...")
    with ProcessPoolExecutor() as pool:
        learned = list(pool.map(train_and_evaluate, jobs))

    rows: List[Dict] = []
    for dishonesty in DISHONESTY:
        cfg = config_for(dishonesty)
        for name in BASELINES:
            rows.append({"dishonesty": dishonesty, "policy": name, "spread": "",
                         **evaluate_baseline(cfg, name)})
        runs = [r for r in learned if r["dishonesty"] == dishonesty]
        merged = {k: statistics.fmean(r[k] for r in runs)
                  for k in ("sc_exposure", "sc_miss", "sc_p95_ms", "sc_local", "reward")}
        spread = statistics.pstdev([r["sc_miss"] for r in runs])
        rows.append({"dishonesty": dishonesty, "policy": "gat_mappo", "spread": f"{spread:.3f}",
                     **merged})

    print()
    print("=" * 112)
    print(f"Learned policy vs baselines across dishonesty regimes")
    print(f"{len(TRAIN_SEEDS)} training seeds per regime, {len(EVAL_SEEDS)} held-out eval seeds, "
          f"stochastic evaluation")
    print("=" * 112)
    print(format_table(rows, [
        ("dishonesty", "d", ".1f"),
        ("policy", "policy", ""),
        ("sc_exposure", "SC exposure", ".2%"),
        ("sc_miss", "SC miss", ".1%"),
        ("spread", "sd(miss) over train seeds", ""),
        ("sc_p95_ms", "SC p95 ms", ".1f"),
        ("sc_local", "SC on-board", ".1%"),
        ("reward", "reward", ".0f"),
    ]))

    print()
    print("Per-training-seed detail for the learned policy:")
    print(format_table(sorted(learned, key=lambda r: (r["dishonesty"], r["train_seed"])), [
        ("dishonesty", "d", ".1f"),
        ("train_seed", "train seed", ".0f"),
        ("sc_exposure", "SC exposure", ".2%"),
        ("sc_miss", "SC miss", ".1%"),
        ("sc_p95_ms", "SC p95 ms", ".1f"),
    ]))

    print()
    print("D-17 asks for miss rate and tail latency at comparable exposure, in the mild-lie")
    print("regime especially. Compare the learned row against trust_threshold at each d, and")
    print("read the training-seed spread before believing any single number.")
    write_csv(rows, RESULTS / "phase2e_regimes.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
