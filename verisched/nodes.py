"""Compute nodes: what is true about them, and what they say about themselves.

The two are deliberately separate methods. ``honest_commitment`` is ground truth and is only
ever used by the environment; ``advertise`` is what reaches the scheduler and may be a lie.
No code path gives a scheduler access to the former — that separation is the project's
central formulation (contribution 1), so it is enforced by structure rather than by comment.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Optional

from verisched.attackers import AttackerProfile
from verisched.records import THRASH_FACTOR, ResourceCommitment
from verisched.tasks import Task

THROTTLE_BELOW = 0.15
"""Battery fraction below which a fog node halves its clock to stretch what is left (D-32)."""


@dataclass
class ComputeNode:
    node_id: str
    operator_id: str
    """The identity anchor (D-05). Pseudonyms are cheap; a sponsoring operator is not."""

    arrival_time: float
    departure_time: float
    cpu_ghz: float
    bandwidth_mbps: float
    distance_m: float
    profile: AttackerProfile
    static: bool = False

    zone_id: int = 0
    x_m: float = 0.0
    """Where on the ring road the node is parked (D-30). Set by the environment when the node
    joins a zone; only read when vehicles are mobile."""

    visits: int = 1
    rejoins: int = 0
    """Times this machine has re-registered under a fresh id (D-42)."""
    """How many zones this node has served in. >1 means it carries history from elsewhere,
    which is exactly what shared trust is supposed to make usable (D-20)."""

    first_seen_at: float = 0.0
    last_hop_at: float = -math.inf
    visited_zones: set = field(default_factory=set)
    """Zones this node has served in. A hopping attacker uses it to pick somewhere it has no
    local history - knowledge it plainly has, since it knows where it has been."""
    memory_mb: float = 1e9
    memory_used_mb: float = 0.0
    battery_j: float = math.inf
    battery_capacity_j: float = math.inf
    """Finite for fog nodes when node resources are on (D-32); mains-powered servers and the
    pre-D-30 world keep the infinite defaults, which make every rule below a no-op."""

    queue_free_at: float = 0.0
    inflight: int = 0
    completed: int = 0
    last_commit_at: float = -math.inf
    _last_advert: ResourceCommitment = field(default=None, repr=False)  # type: ignore[assignment]
    carried: Optional[dict] = field(default=None, repr=False)
    honest_until: float = 0.0
    """A rejoined attacker behaves honestly in both channels until then (rejoin_honest_s)."""
    """A returning helper's ledger record from a previous session (Step 2), keyed by store:
    "" for one shared ledger, an operator id under per-operator trust."""

    # -- ground truth ---------------------------------------------------------------------

    @property
    def is_malicious(self) -> bool:
        return self.profile.malicious

    @property
    def has_history_elsewhere(self) -> bool:
        return self.visits > 1

    @property
    def link_latency_s(self) -> float:
        return 0.002 + self.distance_m * 2e-5

    def queue_delay_s(self, now: float) -> float:
        return max(0.0, self.queue_free_at - now)

    @property
    def energy_fraction(self) -> float:
        if math.isinf(self.battery_capacity_j):
            return 1.0
        return max(0.0, self.battery_j / self.battery_capacity_j)

    @property
    def effective_cpu_ghz(self) -> float:
        """The clock it actually runs at. A node low on battery throttles (D-32)."""
        return self.cpu_ghz * (0.5 if self.energy_fraction < THROTTLE_BELOW else 1.0)

    @property
    def memory_free_mb(self) -> float:
        return max(0.0, self.memory_mb - self.memory_used_mb)

    def service_time_s(self, task: Task, delay_factor: float = 1.0) -> float:
        base = delay_factor * task.compute_mcycles / (self.effective_cpu_ghz * 1000.0)
        if task.memory_mb > self.memory_free_mb:
            # Does not fit: it pages, and paging is slow.
            base *= THRASH_FACTOR
        return base

    def spend_energy(self, task: Task, kappa: float) -> float:
        """E = kappa * f^2 * cycles, drawn from the battery. Returns joules spent."""
        f_hz = self.effective_cpu_ghz * 1e9
        joules = kappa * f_hz * f_hz * task.compute_mcycles * 1e6
        if not math.isinf(self.battery_j):
            self.battery_j = max(0.0, self.battery_j - joules)
        return joules

    def remaining_contact_s(self, now: float) -> float:
        if self.static:
            return math.inf
        return max(0.0, self.departure_time - now)

    def honest_commitment(self, now: float, link=None) -> ResourceCommitment:
        """The truth, for a request from a particular vehicle.

        A node answering an offload request knows who is asking, so an honest node quotes the
        link it actually has to that vehicle (D-30). Without a link it quotes its fixed RSU
        link, which is the pre-D-30 behaviour.
        """
        return ResourceCommitment(
            node_id=self.node_id,
            committed_at=now,
            cpu_ghz=self.effective_cpu_ghz,
            queue_delay_s=self.queue_delay_s(now),
            link_latency_s=self.link_latency_s if link is None else link.latency_s,
            bandwidth_mbps=self.bandwidth_mbps if link is None else link.bandwidth_mbps,
            truthful=True,
            memory_free_mb=self.memory_free_mb,
            energy_fraction=self.energy_fraction,
        )

    # -- what the scheduler sees ------------------------------------------------------------

    def advertise(self, now: float, link=None) -> ResourceCommitment:
        """The live, untrusted broadcast. Written to the ledger asynchronously as a signed
        commitment, so an inflated claim becomes evidence rather than a transient message."""
        honest = self.honest_commitment(now, link)
        advert = honest if now < self.honest_until else self.profile.advertise(honest, now)
        self._last_advert = advert
        return advert

    def predicted_contact_s(self, now: float, rng: random.Random, rel_noise: float) -> float:
        """Mobility prediction is an estimate, not an oracle. The scheduler never sees the
        true departure time — placing a 200 ms task on a node with 80 ms left is a mistake it
        has to learn to avoid under uncertainty."""
        true_remaining = self.remaining_contact_s(now)
        if math.isinf(true_remaining):
            return true_remaining
        noisy = true_remaining * (1.0 + rng.gauss(0.0, rel_noise))
        return max(0.0, noisy)

    # -- execution bookkeeping ---------------------------------------------------------------

    def enqueue(self, now: float, service_s: float) -> float:
        """Single-server FIFO. Returns the time compute finishes (before the result transfer)."""
        start = max(now, self.queue_free_at)
        self.queue_free_at = start + service_s
        self.inflight += 1
        return self.queue_free_at

    def release(self) -> None:
        self.inflight = max(0, self.inflight - 1)
