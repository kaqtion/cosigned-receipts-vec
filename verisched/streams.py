"""Independent random streams, one per subsystem (D-15).

A single `random.Random` shared across a simulation makes every sweep unpaired. Any parameter
that changes how many draws a subsystem takes shifts the stream for everything downstream, so
two runs differing only in `probation_budget` get different node arrivals, different task
sequences and different attacker rolls. The comparison then measures the parameter plus an
unrelated reshuffle, and with three seeds the reshuffle can easily dominate. The non-monotone
column in the first probation sweep is the visible symptom.

Each subsystem draws from its own stream, derived from the run seed by a stable hash. Changing
a parameter consumed by one subsystem cannot perturb any other, so sweeps are paired by
construction and the seed still reproduces the whole run.

Streams are also kept draw-count-stable *within* a subsystem where it is cheap to do so: a
conditional that might skip a draw is written to take the draw first (see
`probation.reserve` and the vehicle-withholding roll in `env`), so that sweeping the parameter
in that condition does not shift even its own stream.
"""

from __future__ import annotations

import hashlib
import random
from typing import Dict

CHURN = "churn"
"""Node arrivals, dwell times, hardware draws, attacker assignment, operator assignment."""

TASKS = "tasks"
"""Task arrival process, criticality class, size jitter."""

MOBILITY = "mobility"
"""Contact-time prediction noise."""

ATTACKER = "attacker"
"""Per-task attacker behaviour: drop, corrupt, delay, duty cycle."""

SPOT_CHECK = "spot_check"
"""Correctness sampling."""

VEHICLES = "vehicles"
"""Per-task withholding rolls."""

VEHICLE_SELECTION = "vehicle_selection"
"""Which vehicles are selfish. Separate from VEHICLES because the draw count here scales with
the selfish fraction, and that must not shift the per-task withholding rolls."""

PROBATION = "probation"
"""Exploration reservation."""

ROUTING = "routing"
"""Whether a departing node moves on or exits, and to which zone. Separate from CHURN because
sweeping move_probability changes how many draws the router takes, and that must not reshuffle
who arrives."""

HOPS = "hops"
"""Adversarial relocation targets (D-22). Separate again: hop frequency depends on the attack
config, and letting it consume the churn stream made the node population depend on the attacker
- which is the exact failure D-15 exists to prevent, reintroduced."""

PROBES = "probes"
"""RSU-issued challenge tasks (D-27): how many are issued this tick and which stranger gets
one. Separate from PROBATION because the probe rate and the exploration reservation are swept
independently, and separate from TASKS because turning probes off must not change the vehicle
task sequence - otherwise the on/off comparison measures a different world, not a different
policy."""

VEHICLE_MOTION = "vehicle_motion"
"""Initial position, speed and heading of every vehicle (D-30). Its own stream so that
turning mobility on or off cannot shift node arrivals or the task sequence."""

NODE_PLACEMENT = "node_placement"
"""Where on the road a fog node sits, and its memory and battery (D-30, D-32). Drawn by the
environment when a node joins a zone rather than by the churn process, so the node population
is identical whether or not these physical attributes are used."""

COLLUSION = "collusion"
"""Which vehicles collude with the malicious nodes (D-33). Separate from VEHICLE_SELECTION so
that sweeping the colluding fraction cannot reshuffle which vehicles are selfish."""

TIMESTAMPS = "timestamps"
"""Whether a selfish vehicle falsifies its delivery time (D-33). Separate from VEHICLES so the
withholding rolls that D-12's experiments depend on are drawn exactly as before."""

VERIFIER = "verifier"
"""Which node verifies a spot-check (D-33). Separate from SPOT_CHECK so that changing how a
verifier is chosen cannot change which tasks are checked."""

DAG = "dag"
"""Which efficiency jobs become pipelines (D-44). Its own stream, so switching pipelines on
changes nothing else that is drawn."""

ALL_STREAMS = (
    CHURN, TASKS, MOBILITY, ATTACKER, SPOT_CHECK, VEHICLES, VEHICLE_SELECTION, PROBATION,
    ROUTING, HOPS, PROBES, VEHICLE_MOTION, NODE_PLACEMENT, COLLUSION, VERIFIER, TIMESTAMPS, DAG,
)


class RngStreams:
    """Named, independent `random.Random` instances derived from one run seed."""

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self._streams: Dict[str, random.Random] = {}

    def stream(self, name: str) -> random.Random:
        if name not in self._streams:
            digest = hashlib.sha256(f"verisched:{self.seed}:{name}".encode()).digest()
            self._streams[name] = random.Random(int.from_bytes(digest[:8], "big"))
        return self._streams[name]

    def __repr__(self) -> str:  # pragma: no cover
        return f"RngStreams(seed={self.seed}, active={sorted(self._streams)})"
