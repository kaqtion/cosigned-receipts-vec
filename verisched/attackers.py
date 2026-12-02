"""Attacker behaviour, parameterised by declared knowledge level (D-08).

An attacker does two separable things: it distorts what it advertises (the falsifiable
channel), and it distorts what it delivers. Keeping those separate is what lets the evaluation
isolate the honesty dimension, since a node can lie about its state while delivering fine, or
deliver badly while advertising honestly.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from typing import Optional

from verisched.config import AttackConfig
from verisched.enums import AttackerKnowledge, Criticality
from verisched.records import ResourceCommitment
from verisched.util import lerp


@dataclass(frozen=True)
class Behaviour:
    """What the node does with one accepted task."""

    drop: bool = False
    corrupt: bool = False
    delay_factor: float = 1.0

    @property
    def is_attack(self) -> bool:
        return self.drop or self.corrupt or self.delay_factor > 1.0


NORMAL = Behaviour()


@dataclass(frozen=True)
class AttackerProfile:
    malicious: bool
    cfg: Optional[AttackConfig] = None
    hops: bool = False
    """This node relocates once its trust falls below the floor where it is (D-22)."""

    # -- the falsifiable channel ----------------------------------------------------------

    def advertise(self, honest: ResourceCommitment, now: Optional[float] = None) -> ResourceCommitment:
        """Distort the resource commitment. This is what a latency-optimising scheduler reads."""
        if not self.malicious or self.cfg is None or not self.cfg.lies_about_resources:
            return honest
        if self.cfg.on_off and now is not None and not self._on_phase(now):
            # The off phase is honest in both channels, so nothing marks the node while it waits.
            return honest
        if self.cfg.camouflage:
            # D-40: true hardware, false queue. Nothing about the claim marks it as a lie.
            return replace(honest, queue_delay_s=honest.queue_delay_s * self.cfg.queue_lie_fraction,
                           truthful=False)
        a = self.cfg.capability_lie_aggression
        return replace(
            honest,
            cpu_ghz=lerp(honest.cpu_ghz, self.cfg.plausible_cpu_ghz_max, a),
            # The queue lie is absolute by default and does not decay as the node fills up.
            # A liar whose advertisement degraded under its own load would self-limit, which
            # would be an artefact of the model rather than a property of the attack.
            queue_delay_s=honest.queue_delay_s * self.cfg.queue_lie_fraction,
            link_latency_s=lerp(honest.link_latency_s, self.cfg.plausible_latency_s_min, a),
            bandwidth_mbps=lerp(honest.bandwidth_mbps, self.cfg.plausible_bandwidth_mbps_max, a),
            # D-32: the same lie extends to the new resources - plenty of room, full battery.
            memory_free_mb=lerp(min(honest.memory_free_mb, 8192.0), 8192.0, a),
            energy_fraction=lerp(honest.energy_fraction, 1.0, a),
            truthful=False,
        )

    # -- the delivery channel -------------------------------------------------------------

    def behaviour(
        self,
        criticality: Criticality,
        now: float,
        rng: random.Random,
        self_trust: Optional[float] = None,
        floor: float = 0.0,
        targeted: bool = True,
    ) -> Behaviour:
        if not self.malicious or self.cfg is None or not targeted:
            # An operator-selective attacker serves the cars it is not after impeccably.
            return NORMAL
        cfg = self.cfg
        if criticality not in cfg.targets:
            # Selective targeting: behave impeccably on everything that is not worth attacking,
            # which is also how the node keeps its aggregate trust healthy.
            return NORMAL
        if not self._defecting(now, self_trust, floor):
            return NORMAL
        if rng.random() < cfg.drop_prob:
            return Behaviour(drop=True)
        if rng.random() < cfg.corrupt_prob:
            return Behaviour(corrupt=True)
        if cfg.delay_factor > 1.0:
            return Behaviour(delay_factor=cfg.delay_factor)
        return NORMAL

    def _on_phase(self, now: float) -> bool:
        # The second half of each period is the 'off' phase: behave, and let trust recover.
        assert self.cfg is not None
        return (now % self.cfg.duty_cycle_s) / self.cfg.duty_cycle_s < 0.5

    def _defecting(self, now: float, self_trust: Optional[float], floor: float) -> bool:
        cfg = self.cfg
        assert cfg is not None
        if cfg.on_off and not self._on_phase(now):
            return False
        if cfg.knowledge is AttackerKnowledge.K2_STATE and self_trust is not None:
            # State-aware: the ledger is public, so the node can read its own standing and stop
            # before it crosses the floor that would make it ineligible. This is the case the
            # asymmetric decay actually has to survive.
            return (self_trust - floor) > cfg.k2_floor_margin
        return True


HONEST = AttackerProfile(malicious=False)


def targets_car(cfg: Optional[AttackConfig], sponsor: str, car_operator: str, now: float,
                n_operators: int) -> bool:
    """Whether an attacker sponsored by ``sponsor`` cheats a car of ``car_operator`` now."""
    if cfg is None or cfg.cheat_operators <= 0:
        return True
    k = cfg.cheat_operators
    shift = k if 0.0 < cfg.retarget_at_s <= now else 0
    start = int(sponsor[2:]) + 1 + shift
    return int(car_operator[2:]) in {(start + i) % n_operators for i in range(k)}


def make_profile(cfg: AttackConfig, malicious: bool, hops: bool = False) -> AttackerProfile:
    return AttackerProfile(malicious=malicious, cfg=cfg if malicious else None,
                           hops=malicious and hops)
