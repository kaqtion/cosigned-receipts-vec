"""The learned scheduling policy: MAPPO actor-critic with a pointer head.

One network is shared across zones - parameter sharing with decentralised execution. Each zone's
agent acts on what its own RSU can see: the candidates, the vehicles in the zone and the links
between them. Since D-31 the critic additionally sees a summary of every zone during training,
which is the centralised half of centralised-training-decentralised-execution; the actor never
reads it.

**A stated simplification.** Reward is per task and arrives when the task finally settles, so a
decision is scored by the outcome of its own task. Since D-31 a task can be decided more than
once - an initial assignment, a transfer, one or more migrations - and every decision made about
a task receives that task's realised reward. That is credit assignment by shared outcome, not a
full multi-step return, and it ignores the queue coupling between different tasks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch

from verisched import streams
from verisched.config import SimConfig
from verisched.learning.features import encode_decision
from verisched.learning.model import SchedulerNet
from verisched.policy import KEEP, TRANSFER, CandidateView, DecisionContext, SchedulingPolicy
from verisched.probation import ProbationPolicy
from verisched.streams import RngStreams
from verisched.tasks import Task


@dataclass
class Transition:
    inputs: dict
    action: int
    log_prob: float
    value: float
    reward: Optional[float] = None
    shaping: float = 0.0
    """The potential-based term for this decision (D-43); zero unless shaping is on."""

    @property
    def shape_key(self) -> tuple:
        return (self.inputs["nodes"].shape[0], self.inputs["vehicles"].shape[0])


class LearnedPolicy(SchedulingPolicy):
    name = "gat_mappo"
    wants_graph = True

    def __init__(self, cfg: SimConfig, net: Optional[SchedulerNet] = None,
                 train: bool = True, device: str = "cpu",
                 stochastic: Optional[bool] = None) -> None:
        self.cfg = cfg
        self.net = net or SchedulerNet()
        self.device = device
        self.train_mode = train
        # Sampling is kept at evaluation time by default, and that is not a detail: the policy
        # learns to spread load by randomising, so its greedy argmax sends every task to the
        # single highest-scoring node and queues it. Measured, greedy evaluation of the same
        # weights gave 58.5% safety-critical misses against 8.2% sampled.
        self.stochastic = train if stochastic is None else stochastic
        self.pending: Dict[str, List[Transition]] = {}
        self.finished: List[Transition] = []
        # F1: the evidence-loop reservation (D-07). Its own stream, so it moves no other draw.
        self.probation = ProbationPolicy(cfg)
        self.probation_rng = RngStreams(cfg.seed).stream(streams.PROBATION)

    # -- acting -------------------------------------------------------------------------

    def select(self, task: Task, candidates: Sequence[CandidateView], now: float,
               context: Optional[DecisionContext] = None):
        if not candidates:
            # With nothing eligible here the environment runs the task on board, exactly as
            # for every other policy. Transfer is offered only alongside a real choice, so the
            # learned policy cannot use it to escape the eligibility gate the heuristics face.
            # At a reschedule with nowhere else eligible, the running attempt is the only
            # option that is not the car, so it stays.
            return KEEP if context is not None and context.can_keep else None
        if self.cfg.learned_probation and not (context is not None and context.migration):
            # Not the network's choice, so no transition is recorded for it.
            explore = self.probation.reserve(task, candidates, self.probation_rng)
            if explore is not None:
                return explore
        inputs = encode_decision(task, candidates, self.cfg, context)
        with torch.no_grad():
            logits, value = self.net(**inputs)
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample() if self.stochastic else torch.argmax(logits)
            log_prob = dist.log_prob(action)

        index = int(action.item())
        if self.train_mode:
            self.pending.setdefault(task.task_id, []).append(Transition(
                inputs=inputs, action=index,
                log_prob=float(log_prob.item()), value=float(value.item()),
                shaping=self.shaping(task, candidates),
            ))
        n = len(candidates)
        if index == n:
            return None              # run it on board
        if index == n + 1:
            return TRANSFER          # hand it to the neighbouring zone's agent
        if index == n + 2:
            return KEEP              # leave the running attempt where it is
        return candidates[index]

    def shaping(self, task: Task, candidates: Sequence[CandidateView]) -> float:
        """gamma * Phi(terminal) - Phi(s) = -Phi(s), with Phi(s) the mean trust of the
        candidates. Depends on the decision's state only, never on the action taken."""
        if self.cfg.reward_shaping != "potential" or not candidates:
            return 0.0
        spec = self.cfg.tasks.classes[task.criticality]
        prior = self.cfg.trust.prior
        phi = sum(c.weighted_trust(spec.trust_weights, prior) for c in candidates) / len(candidates)
        return -self.cfg.shaping_weight * phi

    def on_outcome(self, task_id: str, reward: float) -> None:
        for transition in self.pending.pop(task_id, []):
            transition.reward = reward + transition.shaping
            self.finished.append(transition)

    def drain(self) -> List[Transition]:
        batch, self.finished = self.finished, []
        self.pending.clear()
        return batch

    def reset(self) -> None:
        self.pending.clear()
        self.finished.clear()
