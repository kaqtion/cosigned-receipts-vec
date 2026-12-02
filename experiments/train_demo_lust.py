"""Train the demo model on real traffic (D-40): GAT+MAPPO, LuST 07:30-08:00, obvious lies,
current defaults, 60 iterations. Saves checkpoints/gat_mappo_lust.pt, which the presentation demo
uses. About 45 minutes on one core.

Run:  python -u -m experiments.train_demo_lust
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import torch

from verisched.config import SimConfig
from verisched.learning.model import SchedulerNet
from verisched.learning.train import PPOConfig, train
from verisched.traces import LUST_TRACE, LUST_TRAIN

OUT = Path(__file__).resolve().parent.parent / "checkpoints" / "gat_mappo_lust.pt"


def main() -> int:
    torch.set_num_threads(1)
    cfg = replace(SimConfig(), horizon_s=45.0).with_trace(LUST_TRACE, LUST_TRAIN)
    net = train(cfg, PPOConfig(iterations=60, episode_seed_base=96000), net=SchedulerNet())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "dishonesty": 1.0, "world": "LuST"}, OUT)
    print(f"saved {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
