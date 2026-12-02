"""Task generation. Vehicles emit tasks as a Poisson process, split by criticality class."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Optional, Sequence

from verisched.config import SimConfig
from verisched.enums import Criticality
from verisched.util import poisson


@dataclass(frozen=True)
class Task:
    task_id: str
    vehicle_id: str
    criticality: Criticality
    created_at: float
    deadline_s: float
    compute_mcycles: float
    input_mb: float
    result_mb: float

    memory_mb: float = 0.0
    """Working memory the task needs on the node that runs it (D-32)."""

    job_id: str = ""
    """The pipeline this task is one step of (D-44); empty for an ordinary task."""
    stage: str = ""

    is_probe: bool = False
    """An RSU-issued challenge rather than a vehicle's real work (D-27).

    Nothing the executing node can read distinguishes a probe from a real task: the flag lives
    on the scheduler's copy, never in the advert, the assignment or anything handed to the node.
    That indistinguishability is the whole mechanism - a node that drops safety-critical work
    cannot duck the probe without also dropping the real work it is trying to attract.
    """

    @property
    def deadline_at(self) -> float:
        return self.created_at + self.deadline_s

    @property
    def is_safety_critical(self) -> bool:
        return self.criticality is Criticality.SAFETY_CRITICAL


class TaskGenerator:
    def __init__(self, cfg: SimConfig, rng: random.Random, vehicle_prefix: str = "v") -> None:
        self.cfg = cfg
        self.rng = rng
        self.vehicle_prefix = vehicle_prefix
        self._next_id = 0
        self._classes = list(cfg.tasks.classes.items())
        self._shares = [spec.share for _, spec in self._classes]
        self.generated = 0
        self.log: List[tuple] = []
        """(created_at, vehicle_id, criticality) in order, for stream-isolation tests."""

    def step(self, now: float, dt: float, vehicle_ids: Optional[Sequence[str]] = None) -> List[Task]:
        """Tasks from this zone's vehicles. ``vehicle_ids`` names them when they come and go
        (a replayed trace, D-39); otherwise the zone's fixed vehicles are used."""
        out: List[Task] = []
        lam = self.cfg.tasks.arrival_rate_per_vehicle * dt
        if vehicle_ids is None:
            vehicle_ids = [f"{self.vehicle_prefix}{v:03d}" for v in range(self.cfg.tasks.n_vehicles)]
        for vid in vehicle_ids:
            for _ in range(poisson(self.rng, lam)):
                out.append(self._make(vid, now))
        return out

    def _make(self, vehicle_id: str, now: float) -> Task:
        criticality, spec = self.rng.choices(self._classes, weights=self._shares, k=1)[0]
        jitter = self.rng.uniform(0.8, 1.25)
        task = Task(
            task_id=f"{self.vehicle_prefix}t{self._next_id:07d}",
            vehicle_id=vehicle_id,
            criticality=criticality,
            created_at=now,
            deadline_s=spec.deadline_s,
            compute_mcycles=spec.compute_mcycles * jitter,
            input_mb=spec.input_mb * jitter,
            result_mb=spec.result_mb,
            memory_mb=spec.memory_mb * jitter,
        )
        self._next_id += 1
        self.generated += 1
        self.log.append((now, vehicle_id, criticality.value))
        return task
