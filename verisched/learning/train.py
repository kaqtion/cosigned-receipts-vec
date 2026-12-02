"""PPO training loop for the scheduling policy.

Transitions are bucketed by (candidate count, vehicle count) so that decisions with the same
graph shape batch together. That is a performance detail, not a modelling one: the network
never sees either count as a feature, and the same weights serve every bucket.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from verisched.config import SimConfig
from verisched.env import Simulation
from verisched.learning.policy import LearnedPolicy, Transition
from verisched.learning.model import SchedulerNet


@dataclass
class PPOConfig:
    iterations: int = 40
    epochs_per_batch: int = 4
    minibatch: int = 256
    clip: float = 0.2
    lr: float = 3e-4
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    episode_seed_base: int = 90000
    device: str = "cpu"
    """Where the PPO update runs (Step 2). Episodes always run on the CPU, where single small
    decisions are fast; with "cuda" a GPU copy of the network does the update and its weights are
    copied back after each one. Not bit-identical to CPU training (GPU arithmetic differs in the
    last bits), so every network of one comparison must be trained on the same device."""


_PAD_TO = 1
"""Round candidate counts up to a multiple of this and pad, with a mask, so fewer distinct
shapes means fewer, larger minibatches. Padding cannot change the policy - masked candidates
get exactly zero probability and on-board/transfer are re-indexed after the padding, which a
test holds to 1e-5.

Off (1) by default because on CPU it measured *slower*: rounding to 8 cut ~40 shapes to a
handful but raised a 45 s episode's update from 16 s to 22 s, since the attention cost grows
with the padded width. Set it to 8 on a GPU, where batch count dominates."""


def _padded_width(n: int, pad_to: int = 0) -> int:
    pad_to = pad_to or _PAD_TO
    return max(1, -(-n // pad_to) * pad_to)


def _bucket(batch: Sequence[Transition], pad_to: int = 0) -> Dict[tuple, List[Transition]]:
    """Group by (padded candidates, vehicles) so each minibatch stacks rectangular."""
    buckets: Dict[tuple, List[Transition]] = defaultdict(list)
    for t in batch:
        n, m = t.shape_key
        buckets[(_padded_width(n, pad_to), m)].append(t)
    return buckets


def _stack(chunk: Sequence[Transition], width: int) -> tuple:
    """Stack a bucket, padding the candidate axis to ``width``. Returns (inputs, actions)."""
    nodes, edges, masks, actions = [], [], [], []
    for t in chunk:
        x = t.inputs
        n = x["nodes"].shape[0]
        pad = width - n
        nodes.append(F.pad(x["nodes"], (0, 0, 0, pad)))
        edges.append(F.pad(x["edges"], (0, 0, 0, pad)))
        mask = torch.zeros(width, dtype=torch.bool)
        mask[:n] = True
        masks.append(mask)
        # on-board, transfer and keep were n, n+1, n+2; after padding, width onwards
        actions.append(t.action if t.action < n else width + (t.action - n))
    inputs = {
        "nodes": torch.stack(nodes),
        "edges": torch.stack(edges),
        "node_mask": torch.stack(masks),
        "task": torch.stack([t.inputs["task"] for t in chunk]),
        "vehicles": torch.stack([t.inputs["vehicles"] for t in chunk]),
        "global_state": torch.stack([t.inputs["global_state"] for t in chunk]),
        "transfer_ok": torch.stack([t.inputs["transfer_ok"] for t in chunk]),
        "rsus": torch.stack([t.inputs["rsus"] for t in chunk]),
        "rsu_mask": torch.stack([t.inputs["rsu_mask"] for t in chunk]),
        "keep_ok": torch.stack([t.inputs["keep_ok"] for t in chunk]),
    }
    return inputs, torch.tensor(actions, dtype=torch.long)


def ppo_update(net: SchedulerNet, optimiser, batch: List[Transition],
               cfg: PPOConfig) -> Dict[str, float]:
    rewards = torch.tensor([t.reward for t in batch], dtype=torch.float32)
    values = torch.tensor([t.value for t in batch], dtype=torch.float32)
    # One-step episodes: the advantage is the realised reward against the critic's estimate.
    advantages = rewards - values
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    for t, adv in zip(batch, advantages.tolist()):
        t.advantage = adv  # type: ignore[attr-defined]

    stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "n": 0}
    device = next(net.parameters()).device
    # On a GPU the number of minibatches dominates, so pad to fewer shapes (see _PAD_TO).
    buckets = _bucket(batch, 8 if device.type == "cuda" else 0)
    for _ in range(cfg.epochs_per_batch):
        for (width, _), group in buckets.items():
            for start in range(0, len(group), cfg.minibatch):
                chunk = group[start:start + cfg.minibatch]
                inputs, actions = _stack(chunk, width)
                if device.type != "cpu":
                    inputs = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}
                    actions = actions.to(device)
                old_logp = torch.tensor([t.log_prob for t in chunk], dtype=torch.float32, device=device)
                adv = torch.tensor([t.advantage for t in chunk], dtype=torch.float32, device=device)
                target = torch.tensor([t.reward for t in chunk], dtype=torch.float32, device=device)

                logits, value = net(**inputs)
                dist = torch.distributions.Categorical(logits=logits)
                logp = dist.log_prob(actions)
                ratio = torch.exp(logp - old_logp)
                clipped = torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip)
                policy_loss = -torch.min(ratio * adv, clipped * adv).mean()
                value_loss = F.mse_loss(value, target)
                entropy = dist.entropy().mean()

                loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy
                optimiser.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
                optimiser.step()

                stats["policy_loss"] += float(policy_loss.item()) * len(chunk)
                stats["value_loss"] += float(value_loss.item()) * len(chunk)
                stats["entropy"] += float(entropy.item()) * len(chunk)
                stats["n"] += len(chunk)
    n = max(stats.pop("n"), 1)
    return {k: v / n for k, v in stats.items()}


def train(sim_cfg: SimConfig, ppo: Optional[PPOConfig] = None,
          net: Optional[SchedulerNet] = None, log=print, on_iteration=None) -> SchedulerNet:
    """``on_iteration(iteration, net, row)``, if given, is called after each update with that
    iteration's training-episode measures - the learning curve (Step 2)."""
    ppo = ppo or PPOConfig()
    net = net or SchedulerNet()
    learner = net
    if ppo.device != "cpu":
        import copy
        learner = copy.deepcopy(net).to(ppo.device)
    optimiser = torch.optim.Adam(learner.parameters(), lr=ppo.lr)

    for iteration in range(ppo.iterations):
        # A fresh seed per iteration: the policy must not learn one population's quirks.
        cfg = sim_cfg.with_seed(ppo.episode_seed_base + iteration)
        policy = LearnedPolicy(cfg, net=net, train=True)
        result = Simulation(cfg, policy=policy).run()
        batch = policy.drain()
        if not batch:
            log(f"iter {iteration:3d}  no transitions")
            continue
        stats = ppo_update(learner, optimiser, batch, ppo)
        if learner is not net:
            net.load_state_dict({k: v.to("cpu") for k, v in learner.state_dict().items()})
        mean_reward = statistics.fmean(t.reward for t in batch)
        if on_iteration is not None:
            on_iteration(iteration, net, {
                "iteration": iteration, "n": len(batch), "reward": mean_reward,
                "sc_exposure": result.safety_critical_exposure,
                "sc_miss": result.safety.deadline_miss_rate, **stats})
        log(f"iter {iteration:3d}  n={len(batch):5d}  reward {mean_reward:7.3f}  "
            f"SC exp {result.safety_critical_exposure:6.2%}  "
            f"SC miss {result.safety.deadline_miss_rate:6.2%}  "
            f"entropy {stats['entropy']:.3f}  vloss {stats['value_loss']:8.2f}")
    return net
