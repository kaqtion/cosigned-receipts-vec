"""Zones, and what happens when a node leaves one (D-20).

Contribution #3 is that ledger-shared trust beats agent-local trust *because nodes move between
zones*. That claim has no experiment in a single-zone system, where the two are identical by
definition — and it did not have one while departure meant deletion either, because a node that
never reappears anywhere has no history to port.

So departure becomes a **move with persistent identity**: on leaving a zone a node either exits
the simulation or re-enters a different zone under the same `node_id`, with a fresh dwell. The
primary axis is then the **re-encounter fraction** — the share of candidates a zone is choosing
between that have history somewhere else. That is the quantity the ledger is supposed to
monetise, so it is what the sweep moves, with churn rate secondary.

The fraction is *measured*, never assumed: `move_probability` sets it only in expectation, and
a node that moved after a short dwell carries little usable history regardless. Every run
reports what it actually achieved.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Optional

if TYPE_CHECKING:  # pragma: no cover
    from verisched.baselines import SchedulingPolicy
    from verisched.churn import NodePopulation
    from verisched.ledger import LedgerClient
    from verisched.nodes import ComputeNode
    from verisched.tasks import Task, TaskGenerator


@dataclass
class Zone:
    """One RSU's coverage area: its own agent, its own candidate pool, its own task stream."""

    zone_id: int
    rsu_id: str
    rsu_operator: str
    pop: "NodePopulation"
    gen: "TaskGenerator"
    policy: "SchedulingPolicy"
    ledger: "LedgerClient"
    """Under shared trust every zone holds the *same* ledger object; under agent-local trust
    each holds its own. The arm is that one substitution and nothing else."""

    probe: Optional["ProbeIssuer"] = None
    """RSU-issued challenge tasks (D-27). None when probes are disabled, which is the control
    arm - the zone then behaves exactly as it did before probes existed."""

    pending: List["Task"] = field(default_factory=list)

    @property
    def vehicle_prefix(self) -> str:
        return f"z{self.zone_id}v"


@dataclass
class ReencounterStats:
    """Achieved re-encounter, measured rather than inferred from move_probability."""

    candidate_observations: int = 0
    candidates_with_history: int = 0
    assignments: int = 0
    assignments_to_returning: int = 0
    handoffs: int = 0
    """Tasks still in flight when their node changed zone."""

    moves: int = 0
    exits: int = 0
    hops: int = 0
    """Adversarial relocations: an attacker leaving a zone where it has been burned (D-22).
    Counted apart from `moves`, which are ordinary dwell expiries."""

    @property
    def candidate_fraction(self) -> float:
        """The headline axis: share of candidates a zone sees that have served elsewhere."""
        if not self.candidate_observations:
            return 0.0
        return self.candidates_with_history / self.candidate_observations

    @property
    def assignment_fraction(self) -> float:
        return self.assignments_to_returning / self.assignments if self.assignments else 0.0

    @property
    def move_fraction(self) -> float:
        total = self.moves + self.exits
        return self.moves / total if total else 0.0


class ZoneRouter:
    """Decides whether a node leaving a zone moves on or leaves the simulation."""

    def __init__(self, zones: List[Zone], move_probability: float, rng: random.Random) -> None:
        self.zones = zones
        self.move_probability = move_probability
        self.rng = rng
        self.stats = ReencounterStats()

    def on_leave(self, origin: Zone, node: "ComputeNode", now: float) -> Optional[Zone]:
        """Returns the zone the node moves to, or None if it has left for good.

        Both draws are taken unconditionally so the draw count does not depend on
        move_probability - otherwise sweeping the axis would unpair its own comparison (D-15).
        """
        others = [z for z in self.zones if z.zone_id != origin.zone_id]
        roll = self.rng.random()
        target = self.rng.choice(others) if others else None
        if target is None or roll >= self.move_probability:
            self.stats.exits += 1
            return None
        self.stats.moves += 1
        return target


def horizon_for_reencounter(mean_dwell_s: float, visits: float = 8.0, floor_s: float = 120.0) -> float:
    """A horizon long enough for the re-encounter sweep to actually reach high values.

    A node has to complete a dwell in one zone, move, and then be chosen in another before it
    counts as a re-encounter, so a horizon of a couple of dwells measures the warm-up rather
    than the steady state and the sweep comes out flat for a reason that has nothing to do with
    the mechanism. Scaling with dwell keeps the achieved fraction comparable as churn varies.
    """
    return max(floor_s, mean_dwell_s * visits)
