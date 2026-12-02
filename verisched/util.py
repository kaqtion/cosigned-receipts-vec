"""Small numeric helpers. Standard library only, so the simulator runs with no install step."""

from __future__ import annotations

import math
import random


def clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else hi if x > hi else x


def poisson(rng: random.Random, lam: float) -> int:
    """Number of events in one interval, Knuth's method. Fine for the small lam*dt used here."""
    if lam <= 0.0:
        return 0
    if lam > 30.0:  # Knuth underflows; normal approximation is plenty at this rate
        return max(0, round(rng.gauss(lam, math.sqrt(lam))))
    target = math.exp(-lam)
    k, p = 0, 1.0
    while True:
        p *= rng.random()
        if p <= target:
            return k
        k += 1


def ratio_score(ratio: float) -> float:
    """Map a delivered/promised ratio to an outcome signal R in [0, 1].

    ratio <= 0.5 -> 1.0 (comfortably better than promised)
    ratio == 1.0 -> 0.5 (exactly as promised, which sits inside the dead band by design)
    ratio >= 1.5 -> 0.0 (clearly worse than promised)

    The dead band thresholds in TrustConfig are read against this scale, so "delivered at 98%
    of the deadline" scores 0.52 and moves nothing — which is the point of the band (D-03).
    """
    return clip(1.5 - ratio)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t
