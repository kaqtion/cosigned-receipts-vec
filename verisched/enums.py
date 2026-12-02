"""Domain enumerations shared across the simulator."""

from __future__ import annotations

from enum import Enum


class Criticality(str, Enum):
    """Task criticality class. Decides deadline, trust weighting and trust floor."""

    SAFETY_CRITICAL = "safety_critical"
    EFFICIENCY = "efficiency"
    BEST_EFFORT = "best_effort"


class TrustDim(str, Enum):
    """The four trust dimensions (project description, section 5)."""

    CORRECTNESS = "correctness"
    TIMELINESS = "timeliness"
    HONESTY = "honesty"
    AVAILABILITY = "availability"


class Outcome(str, Enum):
    """Ground-truth result of an assignment, observed by the environment."""

    COMPLETED = "completed"
    """Delivered inside the deadline with a correct result."""

    LATE = "late"
    """Delivered, correct, but after the deadline."""

    CORRUPTED = "corrupted"
    """Delivered on time with a wrong result. Only observable under spot-check."""

    DROPPED = "dropped"
    """Accepted and never returned."""

    ORPHANED = "orphaned"
    """The serving node left the zone before the task returned."""

    @property
    def delivered(self) -> bool:
        return self in (Outcome.COMPLETED, Outcome.LATE, Outcome.CORRUPTED)


class AttackerKnowledge(str, Enum):
    """What the attacker is assumed to know (project description, section 9).

    The level changes the experiment, so it is declared rather than implied.
    """

    K0_BLIND = "k0_blind"
    """Only its own task stream. Attacks are open-loop."""

    K1_MECHANISM = "k1_mechanism"
    """Knows the trust update rule, the per-class weights and the trust floor."""

    K2_STATE = "k2_state"
    """K1 plus its own current on-chain trust, which is public by construction."""
