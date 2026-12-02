"""Phase 3: does *where* trust enters the network matter? (contribution #2)

Three placements, identical information and near-identical capacity:

  feature  trust in the node feature vector, standard GAT attention    (the control)
  gate     trust removed from the features, routed through a learned phi into the attention
           logit instead: e_ij = LeakyReLU(a_src.Wh_i + a_dst.Wh_j + phi(T_j, U_j))
  both     trust in both - a capacity reference, not a placement claim

The claim is not that the gate helps in-distribution. It is that conditioning attention on
provenance produces a policy that discounts unverified claims **structurally** rather than
memorising the attackers it trained against. So the experiment that decides it is
generalisation: every variant trains at one dishonesty level and is then evaluated on attack
conditions it has never seen, including an attacker that targets every criticality class rather
than only safety-critical.

If the gate only wins in-distribution, it has learned this attacker. If it holds its advantage
out-of-distribution, the structural reading is supported. If neither wins anywhere,
contribution #2 does not exist and D-10 says to drop it.

Run:  python -u -m experiments.phase3_attention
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
from verisched.learning.model import PLACEMENTS, SchedulerNet
from verisched.learning.policy import LearnedPolicy
from verisched.learning.train import PPOConfig, train
from verisched.report import format_table, paired_ci, write_csv

TRAIN_DISHONESTY = 0.3
TRAIN_SEEDS = (90000, 91000, 92000, 93000, 94000, 95000, 96000, 97000)
EVAL_SEEDS = (4101, 4111, 4127, 4133, 4139)
ITERATIONS = 60
RESULTS = Path(__file__).resolve().parent.parent / "results"


def with_dishonesty(cfg: SimConfig, d: float) -> SimConfig:
    return replace(cfg, attack=replace(
        cfg.attack,
        lies_about_resources=d > 0.0,
        queue_lie_fraction=1.0 - d,
        capability_lie_aggression=0.9 * d,
    ))


def base() -> SimConfig:
    return replace(SimConfig(), horizon_s=45.0)


def conditions() -> Dict[str, SimConfig]:
    """One in-distribution condition and four the policy never trains on."""
    b = base()
    broad = with_dishonesty(b, TRAIN_DISHONESTY)
    broad = replace(broad, attack=replace(broad.attack, targets=tuple(Criticality)))
    onoff = with_dishonesty(b, TRAIN_DISHONESTY)
    onoff = replace(onoff, attack=replace(onoff.attack, on_off=True))
    return {
        "in-dist d=0.3": with_dishonesty(b, TRAIN_DISHONESTY),
        "held-out d=0.1": with_dishonesty(b, 0.1),
        "held-out d=0.7": with_dishonesty(b, 0.7),
        "held-out broad-target": broad,
        "held-out on-off": onoff,
    }


def _metrics(result) -> Dict[str, float]:
    sc = result.per_class[Criticality.SAFETY_CRITICAL]
    return {"sc_exposure": result.safety_critical_exposure,
            "sc_miss": sc.deadline_miss_rate,
            "sc_p95_ms": sc.p95_response_s * 1000.0}


def train_one(args) -> Dict:
    """Train one placement on one seed, then evaluate it on every condition."""
    torch.set_num_threads(1)
    placement, seed = args
    cfg = with_dishonesty(base(), TRAIN_DISHONESTY)
    net = train(cfg, PPOConfig(iterations=ITERATIONS, episode_seed_base=seed),
                net=SchedulerNet(trust_placement=placement), log=lambda *a, **k: None)
    out = {"placement": placement, "train_seed": seed, "per_condition": {}}
    for label, condition in conditions().items():
        rows = []
        for eval_seed in EVAL_SEEDS:
            run_cfg = condition.with_seed(eval_seed)
            policy = LearnedPolicy(run_cfg, net=net, train=False, stochastic=True)
            rows.append(_metrics(Simulation(run_cfg, policy=policy).run()))
        out["per_condition"][label] = {
            k: statistics.fmean(r[k] for r in rows) for k in rows[0]
        }
        out["per_condition"][label]["_seeds"] = [r["sc_exposure"] for r in rows]
    return out


def main() -> int:
    jobs = [(p, s) for p in PLACEMENTS for s in TRAIN_SEEDS]
    print(f"training {len(jobs)} policies ({len(PLACEMENTS)} placements x {len(TRAIN_SEEDS)} "
          f"seeds, {ITERATIONS} iterations), trained at d={TRAIN_DISHONESTY} only...")
    with ProcessPoolExecutor() as pool:
        runs = list(pool.map(train_one, jobs))

    rows: List[Dict] = []
    for label in conditions():
        for placement in PLACEMENTS:
            picked = [r["per_condition"][label] for r in runs if r["placement"] == placement]
            rows.append({
                "condition": label, "placement": placement,
                "sc_exposure": statistics.fmean(p["sc_exposure"] for p in picked),
                "sc_miss": statistics.fmean(p["sc_miss"] for p in picked),
                "sc_p95_ms": statistics.fmean(p["sc_p95_ms"] for p in picked),
                "sd_exposure": statistics.pstdev([p["sc_exposure"] for p in picked]),
            })

    print()
    print("=" * 104)
    print(f"Trust placement ablation. Trained at d={TRAIN_DISHONESTY}; every other row is a "
          f"condition never trained on.")
    print("=" * 104)
    print(format_table(rows, [
        ("condition", "condition", ""),
        ("placement", "placement", ""),
        ("sc_exposure", "SC exposure", ".2%"),
        ("sd_exposure", "sd over train seeds", ".4f"),
        ("sc_miss", "SC miss", ".1%"),
        ("sc_p95_ms", "SC p95 ms", ".1f"),
    ]))

    print()
    print(f"Paired comparison, gate minus feature, over the {len(TRAIN_SEEDS)} training seeds:")
    for label in conditions():
        gate = [r["per_condition"][label]["sc_exposure"] for r in runs if r["placement"] == "gate"]
        feat = [r["per_condition"][label]["sc_exposure"] for r in runs if r["placement"] == "feature"]
        ci = paired_ci(feat, gate)   # positive => gate has LOWER exposure
        miss_gate = [r["per_condition"][label]["sc_miss"] for r in runs if r["placement"] == "gate"]
        miss_feat = [r["per_condition"][label]["sc_miss"] for r in runs if r["placement"] == "feature"]
        miss_ci = paired_ci(miss_feat, miss_gate)
        verdict = "significant" if ci["significant"] else "not distinguishable"
        print(f"  {label:<24} exposure {ci['mean']:+.2%} [{ci['lo']:+.2%}, {ci['hi']:+.2%}] "
              f"{verdict:<20} miss {miss_ci['mean']:+.1%}")
    print()
    print(f"{len(TRAIN_SEEDS)} seeds. A positive exposure number means the gate is better; a")
    print("negative miss number means the gate is WORSE on deadlines. Do not count signs (D-24).")


    write_csv(rows, RESULTS / "phase3_attention.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
