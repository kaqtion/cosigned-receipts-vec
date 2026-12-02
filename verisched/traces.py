"""Real vehicle movement replayed from a SUMO trace (D-39).

The ring road moves every vehicle at a constant speed forever. A trace replaces that with cars
recorded by SUMO driving the Luxembourg SUMO Traffic (LuST) scenario: they queue at traffic
lights, bunch up, and enter and leave the stretch of road the RSUs cover.

The trace is a CSV (gzip) with one row per car per second:

    t,id,x,speed,heading

``t`` is SUMO time in whole seconds (27000 = 07:30), ``x`` is metres along the stretch from its
western end, ``heading`` is +1 or -1. It is produced by ``experiments/sumo_trace.py``; nothing
here needs SUMO installed.

Only a share of the recorded cars take part - the connected vehicles (``penetration``). Which
ones is fixed per seed, so a run is reproducible.
"""

from __future__ import annotations

import csv
import gzip
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

DATA = Path(__file__).resolve().parent.parent / "data"
LUST_TRACE = DATA / "lust_corridor.csv.gz"
LUST2_TRACE = DATA / "lust_corridor2.csv.gz"
"""Corridor 2 (Step 2): road 31496, 1,976 m with 7 traffic lights - longer, with five zones, as the
supervisor asked; the busiest straight two-way stretch of 1.9-2.3 km after corridor 1's road
(tools/choose_corridor.py --length 1900 2300 --straight 0.8). Recorded the same way, same windows.
86 cars on the stretch on average (53-118 in the test window): about half corridor 1's per zone."""

LUST_TRAIN = (27000.0, 28800.0)
"""07:30-08:00. Learned policies train on windows drawn from here."""

LUST_TEST = (28800.0, 30600.0)
"""08:00-08:30. Held out: evaluation windows are drawn from here only."""


@dataclass(frozen=True)
class Sample:
    vehicle_id: str
    x_m: float
    speed_mps: float
    heading: int


class Trace:
    """Every recorded second of the stretch, indexed by whole second."""

    def __init__(self, rows: Dict[int, List[Sample]], length_m: float) -> None:
        self.rows = rows
        self.length_m = length_m
        self.begin = min(rows) if rows else 0
        self.end = max(rows) if rows else 0

    def at(self, second: int) -> List[Sample]:
        return self.rows.get(second, [])


_CACHE: Dict[str, Trace] = {}


def load(path: str) -> Trace:
    """Read a trace once per process; later calls share it."""
    if path not in _CACHE:
        rows: Dict[int, List[Sample]] = {}
        length = 0.0
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", newline="") as f:
            for r in csv.DictReader(f):
                s = Sample(r["id"], float(r["x"]), float(r["speed"]), int(r["heading"]))
                rows.setdefault(int(r["t"]), []).append(s)
                length = max(length, s.x_m)
        _CACHE[path] = Trace(rows, length)
    return _CACHE[path]


def window_start(window: Tuple[float, float], horizon_s: float, rng: random.Random) -> float:
    """A start time inside ``window`` that leaves room for the whole run."""
    lo, hi = window
    return rng.uniform(lo, max(lo, hi - horizon_s))


def takes_part(vehicle_id: str, seed: int, penetration: float) -> bool:
    """Whether this recorded car is a connected vehicle in this run. Stable for a given seed."""
    return random.Random(f"{seed}:{vehicle_id}").random() < penetration
