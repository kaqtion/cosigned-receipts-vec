"""Time one training iteration, split into the episode (simulation and decisions) and the PPO
update (Step 2, supervisor's compute question: would a GPU help training?). One process, one
torch thread, as in the training workers.

Run:  python -u -m experiments.time_one_iteration [cuda]
"""

from __future__ import annotations

import time
from dataclasses import replace

import torch

from experiments.phase15_lust_all import LEARNED
from experiments.step2_main import EPISODE_S, base_world
from verisched.env import Simulation
from verisched.learning.model import SchedulerNet
from verisched.learning.policy import LearnedPolicy
from verisched.learning.train import PPOConfig, ppo_update
from verisched.traces import LUST_TRAIN


def main() -> None:
    import sys
    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    torch.set_num_threads(1)
    _, encoder, placement, *_ = LEARNED[5]
    net = SchedulerNet(trust_placement=placement, encoder=encoder)
    net.load_state_dict(torch.load("checkpoints/lc_pilot/proposed_111000_120.pt",
                                   weights_only=False)["state_dict"])
    ppo = PPOConfig(device=device)
    learner = net.to(device)
    optimiser = torch.optim.Adam(learner.parameters(), lr=ppo.lr)
    cfg = replace(base_world("mix", "proposed", LUST_TRAIN), horizon_s=EPISODE_S).with_seed(121000)
    t0 = time.perf_counter()
    import copy
    policy = LearnedPolicy(cfg, net=copy.deepcopy(net).to("cpu"), train=True)
    Simulation(cfg, policy=policy).run()
    batch = policy.drain()
    t1 = time.perf_counter()
    ppo_update(learner, optimiser, batch, ppo)
    if device != "cpu":
        torch.cuda.synchronize()
    t2 = time.perf_counter()
    print(f"  device {device}")
    print(f"  one iteration, {EPISODE_S:.0f} s episode, {len(batch):,} decisions: {t2 - t0:.0f} s")
    print(f"    episode     {t1 - t0:6.1f} s ({(t1 - t0) / (t2 - t0):.0%})")
    print(f"    PPO update  {t2 - t1:6.1f} s ({(t2 - t1) / (t2 - t0):.0%}), {ppo.epochs_per_batch} epochs")


if __name__ == "__main__":
    main()
