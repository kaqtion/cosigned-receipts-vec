"""A digital twin of every node, built only from what the RSUs themselves observe (D-44).

A node's queue claim is unverifiable in the moment - but every task a node holds was handed to
it by an RSU, and the RSUs share their assignments on the ledger. So the twin knows each node's
outstanding work exactly, without asking the node. And every delivery reveals how fast the node
really worked: the work it had to get through (what was outstanding plus this task) over the
time it took, less the transfer time the RSU's own link model predicts. The twin keeps an
average of that.

``TwinView.completion_s`` is then an estimate of when a task would come back that no advert
enters, except for a node the twin has never seen deliver, whose speed falls back to the typical
speed of the nodes it has seen (never above it: a claim of being faster than everyone observed
is exactly the claim a liar makes).
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

_EWMA = 0.3


@dataclass(frozen=True)
class TwinView:
    outstanding_mcycles: float
    speed_ghz: float
    observed: bool
    """True once the node has delivered at least once; otherwise the speed is a fallback."""

    def completion_s(self, task, link, advert) -> float:
        bandwidth = link.bandwidth_mbps if link is not None else advert.bandwidth_mbps
        latency = link.latency_s if link is not None else advert.link_latency_s
        transfer = (task.input_mb + task.result_mb) * 8.0 / bandwidth + 2.0 * latency
        work = self.outstanding_mcycles + task.compute_mcycles
        return transfer + work / (self.speed_ghz * 1000.0)


class DigitalTwin:
    def __init__(self) -> None:
        self.outstanding: Dict[str, Dict[str, float]] = {}
        self.speed: Dict[str, float] = {}
        self._pending: Dict[str, Tuple[str, float, float, float]] = {}
        """task -> (node, work ahead of and including it, assigned_at, predicted transfer s)."""

    def on_assign(self, node_id: str, task_id: str, mcycles: float, now: float,
                  transfer_s: float) -> None:
        book = self.outstanding.setdefault(node_id, {})
        work = sum(book.values()) + mcycles
        book[task_id] = mcycles
        self._pending[task_id] = (node_id, work, now, transfer_s)

    def on_settle(self, task_id: str, delivered_at: Optional[float]) -> None:
        entry = self._pending.pop(task_id, None)
        if entry is None:
            return
        node_id, work, assigned_at, transfer_s = entry
        self.outstanding.get(node_id, {}).pop(task_id, None)
        if delivered_at is None:
            return
        compute_s = delivered_at - assigned_at - transfer_s
        if compute_s <= 1e-4:
            return
        sample = min(10.0, max(0.1, work / (compute_s * 1000.0)))
        old = self.speed.get(node_id)
        self.speed[node_id] = sample if old is None else (1 - _EWMA) * old + _EWMA * sample

    def view(self, node_id: str, claimed_ghz: float) -> TwinView:
        work = sum(self.outstanding.get(node_id, {}).values())
        if node_id in self.speed:
            return TwinView(work, self.speed[node_id], True)
        typical = statistics.median(self.speed.values()) if self.speed else claimed_ghz
        return TwinView(work, min(claimed_ghz, typical), False)
