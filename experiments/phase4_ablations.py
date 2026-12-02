"""Phase 4: the eight baselines the brief asks for, in one table.

The supervisor's brief lists eight comparisons and says they "demonstrate whether each advanced
component contributes meaningfully". This runs all of them.

  1 Round Robin                          reads nothing; exposure = the malicious population share
  2 Minimum Completion Time              the latency-optimising choice, exploitable by construction
  3 Mobility-aware heuristic             MCT plus a contact-time filter
  4 Standard PPO (single agent)          one agent, one zone
  5 MAPPO without GNN                    same width, no attention across candidates
  6 GNN-MAPPO without blockchain trust   attested block removed entirely
  7 GNN-MAPPO with scalar trust          four dimensions collapsed to one reputation number
  8 GNN-MAPPO with multidimensional trust   the proposed system

Row 4 trains and evaluates on a **one-zone** world, so it is not directly comparable to the
three-zone rows and is printed separately. Worth knowing why the distinction is thin here: our
MAPPO shares one set of parameters across zones, so it already differs from single-agent PPO
only in that observations are per-zone. The row is reported because the brief asks for it, not
because a large gap is expected.

Run:  python -u -m experiments.phase4_ablations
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
from verisched.learning.model import SchedulerNet
from verisched.learning.policy import LearnedPolicy
from verisched.learning.train import PPOConfig, train
from verisched.report import format_table, write_csv

DISHONESTY = 0.3
TRAIN_SEEDS = (90000, 91000, 92000)
EVAL_SEEDS = (4101, 4111, 4127, 4133, 4139)
ITERATIONS = 60
MAX_WORKERS = 6
"""Capped deliberately. Each worker loads its own torch runtime, and running one per core
put enough memory pressure on the machine that the whole run died silently partway through.
Slower and finishes beats faster and vanishes."""
RESULTS = Path(__file__).resolve().parent.parent / "results"

HEURISTICS = (
    ("1 round robin", "round_robin"),
    ("2 minimum completion time", "mct"),
    ("3 mobility-aware", "mobility_aware"),
    ("3b trust-threshold", "trust_threshold"),
)

# label, encoder, trust placement, zones, trust gate on
#
# Two different "without trust" rows, because they answer different questions. 6a hides trust
# from the network but keeps the eligibility floor, so the ledger is still filtering candidates.
# 6b removes trust everywhere, which is what "GNN-MAPPO without blockchain trust" has to mean
# if the row is to say anything about the ledger.
LEARNED = (
    ("4 single-agent PPO (1 zone)", "gat", "feature", 1, True),
    ("5 MAPPO without GNN", "mlp", "feature", 3, True),
    ("6a no trust in network", "gat", "none", 3, True),
    ("6b no trust anywhere", "gat", "none", 3, False),
    ("7 GNN-MAPPO, scalar trust", "gat", "scalar", 3, True),
    ("8 GNN-MAPPO, multidim trust", "gat", "feature", 3, True),
)


def base(zones: int = 3, trust_gate: bool = True) -> SimConfig:
    cfg = replace(SimConfig(), horizon_s=45.0)
    cfg = replace(cfg, attack=replace(
        cfg.attack,
        lies_about_resources=DISHONESTY > 0.0,
        queue_lie_fraction=1.0 - DISHONESTY,
        capability_lie_aggression=0.9 * DISHONESTY,
    ))
    cfg = replace(cfg, trust_floor_enabled=trust_gate)
    return cfg.with_zones(n_zones=zones, move_probability=0.5, trust_mode="shared")


def _metrics(result) -> Dict[str, float]:
    sc = result.per_class[Criticality.SAFETY_CRITICAL]
    return {"sc_exposure": result.safety_critical_exposure,
            "sc_miss": sc.deadline_miss_rate,
            "sc_p95_ms": sc.p95_response_s * 1000.0,
            "sc_local": sc.local_fallback_rate}


def evaluate_heuristic(args) -> Dict:
    label, name = args
    cfg = base()
    rows = [_metrics(Simulation(cfg.with_seed(s), policy_name=name).run()) for s in EVAL_SEEDS]
    out = {k: statistics.fmean(r[k] for r in rows) for k in rows[0]}
    return {"policy": label, "sd_exposure": statistics.pstdev([r["sc_exposure"] for r in rows]),
            **out}


def train_and_evaluate(args) -> Dict:
    torch.set_num_threads(1)
    label, encoder, placement, zones, trust_gate, seed = args
    cfg = base(zones, trust_gate)
    net = train(cfg, PPOConfig(iterations=ITERATIONS, episode_seed_base=seed),
                net=SchedulerNet(trust_placement=placement, encoder=encoder),
                log=lambda *a, **k: None)
    rows = []
    for eval_seed in EVAL_SEEDS:
        run_cfg = cfg.with_seed(eval_seed)
        policy = LearnedPolicy(run_cfg, net=net, train=False, stochastic=True)
        rows.append(_metrics(Simulation(run_cfg, policy=policy).run()))
    out = {k: statistics.fmean(r[k] for r in rows) for k in rows[0]}
    out["policy"] = label
    out["train_seed"] = seed
    return out


def main() -> int:
    jobs = [(label, enc, place, zones, gate, seed)
            for label, enc, place, zones, gate in LEARNED for seed in TRAIN_SEEDS]
    print(f"evaluating {len(HEURISTICS)} heuristics and training {len(jobs)} policies "
          f"({len(LEARNED)} variants x {len(TRAIN_SEEDS)} seeds, {ITERATIONS} iterations)...")

    learned_runs = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        for done, row in enumerate(pool.imap_unordered(train_and_evaluate, jobs)
                                   if hasattr(pool, "imap_unordered")
                                   else pool.map(train_and_evaluate, jobs), start=1):
            learned_runs.append(row)
            print(f"  [{done}/{len(jobs)}] {row['policy']} seed {row['train_seed']} "
                  f"-> exposure {row['sc_exposure']:.2%} miss {row['sc_miss']:.1%}", flush=True)
    heuristic_rows = [evaluate_heuristic(h) for h in HEURISTICS]

    rows: List[Dict] = list(heuristic_rows)
    for label, _, _, _, _ in LEARNED:
        picked = [r for r in learned_runs if r["policy"] == label]
        rows.append({
            "policy": label,
            "sc_exposure": statistics.fmean(r["sc_exposure"] for r in picked),
            "sd_exposure": statistics.pstdev([r["sc_exposure"] for r in picked]),
            "sc_miss": statistics.fmean(r["sc_miss"] for r in picked),
            "sc_p95_ms": statistics.fmean(r["sc_p95_ms"] for r in picked),
            "sc_local": statistics.fmean(r["sc_local"] for r in picked),
        })

    print()
    print("=" * 104)
    print(f"The brief's eight baselines. Dishonesty d={DISHONESTY} (mild lie), "
          f"{len(EVAL_SEEDS)} held-out evaluation seeds.")
    print("Learned rows are averaged over " f"{len(TRAIN_SEEDS)} training seeds.")
    print("=" * 104)
    print(format_table(rows, [
        ("policy", "baseline", ""),
        ("sc_exposure", "SC exposure", ".2%"),
        ("sd_exposure", "+/-", ".4f"),
        ("sc_miss", "SC miss", ".1%"),
        ("sc_p95_ms", "SC p95 ms", ".1f"),
        ("sc_local", "SC on-board", ".1%"),
    ]))

    proposed = next(r for r in rows if r["policy"].startswith("8"))
    print()
    print("Against the proposed system (row 8):")
    for row in rows:
        if row is proposed:
            continue
        de = row["sc_exposure"] - proposed["sc_exposure"]
        dm = row["sc_miss"] - proposed["sc_miss"]
        print(f"  {row['policy']:<30} exposure {de:+.2%}   miss {dm:+.1%}")
    print()
    print("A component earns its place only if removing it makes things worse. Read rows 5-7")
    print("against row 8: those are the GNN, the ledger-derived trust, and the dimensionality.")
    print()
    print("Every row above shares the same eligibility gate except 6b (D-06), so rows 1-3 are")
    print("NOT the ungated 'reads nothing' floor - their exposure is already filtered by the")
    print("trust floor. 6b is the only row with no ledger-derived trust anywhere.")

    write_csv(rows, RESULTS / "phase4_ablations.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
