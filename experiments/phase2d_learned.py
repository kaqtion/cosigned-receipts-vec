"""Phase 2b/2d: GAT + MAPPO against the heuristic baselines.

Architecture is deliberately plain: a multi-head graph-attention layer over the candidate set,
a pointer head that scores candidate embeddings against a task query, a centralised critic, and
PPO. Trust enters as ordinary node features here - the *attention-gate* placement (contribution
#2) is the next variant, and this is the control it has to beat.

Evaluated per D-17: exposure is not the headline, because a static trust floor already drives it
near zero and a learned policy that merely matches that is a null result. What matters is
deadline miss rate and tail latency **at comparable exposure**, and the mild-lie regime where
the hard floor is measurably net-harmful.

Run:  python -u -m experiments.phase2d_learned --train
"""

from __future__ import annotations

import argparse
import statistics
import sys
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
from verisched.report import format_table, write_csv

EVAL_SEEDS = (4101, 4111, 4127, 4133, 4139, 4153, 4157)
BASELINES = ("round_robin", "mct", "trust_threshold")
RESULTS = Path(__file__).resolve().parent.parent / "results"
CHECKPOINT = Path(__file__).resolve().parent.parent / "checkpoints" / "gat_mappo.pt"


def base_config(dishonesty: float = 1.0) -> SimConfig:
    cfg = replace(SimConfig(), horizon_s=45.0)
    return replace(cfg, attack=replace(
        cfg.attack,
        lies_about_resources=dishonesty > 0.0,
        queue_lie_fraction=1.0 - dishonesty,
        capability_lie_aggression=0.9 * dishonesty,
    ))


def evaluate(cfg: SimConfig, policy_name: str, net=None,
             stochastic: bool = True) -> Dict[str, float]:
    rows = []
    for seed in EVAL_SEEDS:
        run_cfg = cfg.with_seed(seed)
        if net is not None:
            policy = LearnedPolicy(run_cfg, net=net, train=False, stochastic=stochastic)
            result = Simulation(run_cfg, policy=policy).run()
        else:
            result = Simulation(run_cfg, policy_name=policy_name).run()
        sc = result.per_class[Criticality.SAFETY_CRITICAL]
        rows.append({
            "sc_exposure": result.safety_critical_exposure,
            "sc_miss": sc.deadline_miss_rate,
            "sc_p95_ms": sc.p95_response_s * 1000.0,
            "sc_local": sc.local_fallback_rate,
            "reward": result.total_reward,
        })
    out = {k: statistics.fmean(r[k] for r in rows) for k in rows[0]}
    out["sd_exposure"] = statistics.pstdev([r["sc_exposure"] for r in rows])
    out["sd_miss"] = statistics.pstdev([r["sc_miss"] for r in rows])
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--iterations", type=int, default=60)
    parser.add_argument("--dishonesty", type=float, default=1.0)
    args = parser.parse_args()

    cfg = base_config(args.dishonesty)

    if args.train:
        net = train(cfg, PPOConfig(iterations=args.iterations))
        CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
        # The regime travels with the weights. A policy trained against a ten-fold lie is not
        # a policy for a mild one, and evaluating one at the other's dishonesty is an
        # out-of-distribution test that reads like a fair comparison - which is exactly the
        # trap `demo.py --trained` fell into.
        torch.save({"state_dict": net.state_dict(), "dishonesty": args.dishonesty},
                   CHECKPOINT)
        print(f"saved {CHECKPOINT}  (trained at dishonesty {args.dishonesty:.1f})")
    else:
        net = SchedulerNet()
        if CHECKPOINT.exists():
            net.load_state_dict(load_checkpoint(CHECKPOINT, net)[0].state_dict())

    rows = []
    for name in BASELINES:
        rows.append({"policy": name, **evaluate(cfg, name)})
    rows.append({"policy": "gat_mappo", **evaluate(cfg, "gat_mappo", net=net)})
    rows.append({"policy": "gat_mappo (greedy)",
                 **evaluate(cfg, "gat_mappo", net=net, stochastic=False)})

    print()
    print("=" * 108)
    print(f"Evaluation on held-out seeds, dishonesty {args.dishonesty:.1f}, "
          f"{len(EVAL_SEEDS)} seeds")
    print("=" * 108)
    print(format_table(rows, [
        ("policy", "policy", ""),
        ("sc_exposure", "SC exposure", ".2%"),
        ("sd_exposure", "+/-", ".4f"),
        ("sc_miss", "SC miss", ".1%"),
        ("sd_miss", "+/-", ".4f"),
        ("sc_p95_ms", "SC p95 ms", ".1f"),
        ("sc_local", "SC on-board", ".1%"),
        ("reward", "reward", ".0f"),
    ]))
    print()
    print("Read per D-17: a learned policy that matches trust-threshold's exposure at the same")
    print("miss rate is a null result. The claim it has to support is better miss rate and tail")
    print("latency at comparable exposure.")
    write_csv(rows, RESULTS / "phase2d_learned.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
