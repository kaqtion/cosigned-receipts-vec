"""Check that training with the PPO update on the GPU learns like training on the CPU (Step 2).
Same world, seed and starting weights; 15 iterations each; prints both learning curves. The
two are not expected to match exactly - GPU arithmetic and the padding to fewer shapes change the
last bits, and sampled decisions then drift apart - only to learn the same way.

Rule, fixed before the 3-seed run: the GPU is used for training if, averaged over iterations 16-25
and 3 seeds, urgent jobs to attackers and urgent misses each differ from CPU training by less than
0.5 points (the learning-curve pilot's tolerance). One seed each was not enough to tell: the GPU
run learned more slowly, but runs diverge after the first update anyway.

Run (each in its own environment):  python -u -m experiments.check_gpu_training cpu|cuda [seed] [iterations]
      python -m experiments.check_gpu_training --report
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import torch

from experiments.phase15_lust_all import LEARNED
from experiments.step2_main import EPISODE_S, base_world
from verisched.learning.model import SchedulerNet
from verisched.learning.train import PPOConfig, train
from verisched.traces import LUST_TRAIN

ITERATIONS = 15
SEEDS = (121000, 122000, 123000)


def main() -> None:
    device = sys.argv[1]
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 121000
    iterations = int(sys.argv[3]) if len(sys.argv) > 3 else ITERATIONS
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    _, encoder, placement, *_ = LEARNED[5]
    net = SchedulerNet(trust_placement=placement, encoder=encoder)
    cfg = replace(base_world("mix", "proposed", LUST_TRAIN), horizon_s=EPISODE_S)
    rows = []
    train(cfg, PPOConfig(iterations=iterations, episode_seed_base=seed, device=device), net=net,
          log=lambda *a: None, on_iteration=lambda i, n, row: (rows.append(row), print(
              f"  {device} {seed} it {i:2d}  reward {row['reward']:6.3f}  urgent to attackers "
              f"{100 * row['sc_exposure']:5.2f}%  urgent missed {100 * row['sc_miss']:5.2f}%", flush=True)))
    out = Path("results") / f"check_gpu_training_{device}_{seed}_{iterations}.json"
    out.write_text(json.dumps(rows))


def report() -> None:
    import statistics as st
    means = {}
    for device in ("cpu", "cuda"):
        for k in ("sc_exposure", "sc_miss"):
            per_seed = []
            for seed in SEEDS:
                rows = json.loads((Path("results") / f"check_gpu_training_{device}_{seed}_25.json").read_text())
                per_seed.append(st.fmean(100 * r[k] for r in rows if 16 <= r["iteration"] + 1 <= 25))
            means[device, k] = per_seed
            print(f"  {device:4s} {k:12s} iterations 16-25: " + "  ".join(f"{v:5.2f}" for v in per_seed)
                  + f"   mean {st.fmean(per_seed):5.2f}")
    ok = all(abs(st.fmean(means["cuda", k]) - st.fmean(means["cpu", k])) < 0.5
             for k in ("sc_exposure", "sc_miss"))
    print(f"  RULE: {'use the GPU for training' if ok else 'train on the CPU'}")


if __name__ == "__main__":
    report() if sys.argv[1:] == ["--report"] else main()
