"""RSU-issued challenge tasks: the earned on-ramp out of the cold start (D-27).

The problem this solves is narrow and measured. Safety-critical trust weights correctness at
0.35, more than any other dimension, and correctness is the one dimension that cannot be
observed without paying for it - it arrives only on spot-checked tasks. Measured over a 90 s,
three-zone run, honest nodes accumulate ~17.9 pieces of evidence on timeliness, honesty and
availability and ~1.5 on correctness. The under-measured dimension sits near the prior and
holds a third of the weight, so honest nodes land at 0.585 weighted against a 0.60 floor and
only 31% of them ever clear it.

Worse, the dimension is not merely uninformative - it is inverted. An attacker that defects
only on safety-critical work delivers the other ~75% of its traffic correctly, so spot-checks
on that traffic bank it *genuine* correctness evidence: 0.607 mean against honest nodes' 0.552.
The heaviest-weighted dimension was scoring the attacker above the honest node.

A probe is a task whose answer the RSU already holds. That single property does three things:

  * **correctness becomes free to verify.** No duplicate execution on a second node, because
    there is nothing to compare against - the reference answer is what made it a probe.
  * **class-selective defection becomes observable.** The probe is shaped exactly like a real
    safety-critical task and nothing the node can read distinguishes them, so an attacker that
    drops safety-critical work drops probes at the same rate. It cannot bank correctness on
    cheap traffic while ducking the expensive kind.
  * **admission is earned rather than granted.** A newcomer is not handed critical work at the
    prior, and it is not starved either. It is given challenges, on the RSU's budget, and what
    it does with them is what lifts it over the floor.

Cost is charged honestly. Probes queue on the target node exactly like real work and consume
the same capacity; ``probe_load_fraction`` reports what share of served tasks they were. The
RSU-side cost is one stored reference answer per probe.

Targeting is round-robin over the least-probed stranger rather than the most uncertain one.
That is not a detail: picking by ``max(uncertainty)`` is what silently broke probation, because
never-scored nodes all tie at exactly 1.0 and ``max`` returns the same node every time (D-19).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from verisched.config import SimConfig
from verisched.enums import Criticality
from verisched.policy import CandidateView
from verisched.tasks import Task
from verisched.util import poisson


@dataclass
class ProbeStats:
    issued: int = 0
    passed: int = 0
    """Delivered on time with a correct result."""
    failed: int = 0
    """Dropped, late, or returned a wrong answer - all three are probe failures."""
    nodes_probed: int = 0

    @property
    def pass_rate(self) -> float:
        settled = self.passed + self.failed
        return self.passed / settled if settled else 0.0


class ProbeIssuer:
    """Issues challenge tasks for one zone.

    Holds no reference answers explicitly - a probe is verified by the same ground truth the
    simulator already uses to decide whether a node corrupted a result. In a deployment this is
    where a stored (input, expected_hash) pair would live.
    """

    def __init__(self, cfg: SimConfig, rng: random.Random, rsu_id: str, zone_id: int) -> None:
        self.cfg = cfg
        self.rng = rng
        self.rsu_id = rsu_id
        self.zone_id = zone_id
        self.issued_to: Dict[str, int] = {}
        self.stats = ProbeStats()
        self._next_id = 0

    # -- issuing -------------------------------------------------------------------------

    def step(self, now: float, dt: float,
             candidates: Sequence[CandidateView]) -> List[Tuple[Task, str]]:
        """Return (probe task, target node id) pairs to issue this tick.

        The draw is taken before the eligibility check so that the number of random numbers
        consumed does not depend on how many strangers happen to be present (D-15).
        """
        cfg = self.cfg.probes
        n = poisson(self.rng, cfg.rate_per_zone * dt) if cfg.enabled else 0
        if not n:
            return []

        out: List[Tuple[Task, str]] = []
        for _ in range(n):
            target = self._pick(candidates, exclude={node_id for _, node_id in out})
            if target is None:
                break
            out.append((self._make(now), target))
            self.issued_to[target] = self.issued_to.get(target, 0) + 1
            self.stats.issued += 1
        self.stats.nodes_probed = len(self.issued_to)
        return out

    def _pick(self, candidates: Sequence[CandidateView],
              exclude: set) -> Optional[str]:
        """The least-probed stranger, ties broken at random.

        Fairness over greed. A stranger is defined by uncertainty rather than by a clock, the
        same test probation graduation uses, so a node stops being probed for exactly the
        reason it stops being on probation.
        """
        cfg = self.cfg.probes
        pool = [
            c for c in candidates
            if c.node_id not in exclude
            and c.uncertainty > cfg.target_uncertainty
            and self.issued_to.get(c.node_id, 0) < cfg.max_per_node
        ]
        if not pool:
            return None
        fewest = min(self.issued_to.get(c.node_id, 0) for c in pool)
        tied = [c for c in pool if self.issued_to.get(c.node_id, 0) == fewest]
        return self.rng.choice(tied).node_id

    def _make(self, now: float) -> Task:
        """A probe, shaped as a safety-critical task and indistinguishable from one.

        The jitter is drawn from the probe stream using the same distribution the task
        generator uses, so a node cannot separate probes by noticing that their payload sizes
        are suspiciously round.
        """
        spec = self.cfg.tasks.classes[Criticality.SAFETY_CRITICAL]
        jitter = self.rng.uniform(0.8, 1.25)
        task = Task(
            task_id=f"z{self.zone_id}p{self._next_id:06d}",
            # The RSU is the requester. It counter-signs its own probes, which is sound because
            # the party being judged is the node, not the RSU - and attestation is still forced
            # across an operator boundary so no single operator both issues and vouches.
            vehicle_id=self.rsu_id,
            criticality=Criticality.SAFETY_CRITICAL,
            created_at=now,
            deadline_s=spec.deadline_s,
            compute_mcycles=spec.compute_mcycles * jitter,
            input_mb=spec.input_mb * jitter,
            result_mb=spec.result_mb,
            is_probe=True,
        )
        self._next_id += 1
        return task

    # -- settlement ----------------------------------------------------------------------

    def on_settled(self, passed: bool) -> None:
        if passed:
            self.stats.passed += 1
        else:
            self.stats.failed += 1
