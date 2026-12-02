"""Turning what a scheduler may see into tensors.

The provenance split (contribution #1) is preserved here by construction: fog-node features come
from ``CandidateView`` and nothing else, so the encoder has access to the falsifiable
advertisement and the attested trust view and to no ground truth whatsoever. ``dispute_flagged``
is deliberately **excluded** - it is detector output, not trust, and an attention gate that
learned from it would make the trust-in-attention claim untestable (D-16).

Since D-30 a decision is a graph rather than a list: the vehicles in the zone, the candidate fog
nodes, and a feature vector on every vehicle-to-node link. The vehicle and edge rows are built by
the environment (``verisched.vehicles``) because only it knows positions; this module stacks them.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence

import numpy as np
import torch

from verisched.config import SimConfig
from verisched.enums import Criticality, TrustDim
from verisched.policy import RESCHEDULE_REASONS, CandidateView, DecisionContext
from verisched.tasks import Task
from verisched.vehicles import EDGE_FEATURES, RSU_FEATURES, VEHICLE_FEATURES, edge_row

CANDIDATE_FEATURES = 15
TASK_FEATURES = 15
"""Class, size, floor, time left, whether this is a migration or may transfer, and - at a
reschedule - which trigger fired and how far the running attempt has overrun (D-35)."""
GLOBAL_FEATURES = 18
"""Own-zone summary, mean over zones, max over zones - six features each. Pooling over zones
keeps the width fixed whether there is one zone or ten (D-31)."""

# The two provenance blocks, kept adjacent so they can be sliced apart cleanly. This is what
# lets the attention-gate variant route trust somewhere other than the node features without
# either arm seeing information the other does not (contribution #2's ablation).
ADVERTISED = slice(0, 8)
"""cpu, queue delay, link latency, bandwidth, promised/deadline ratio, meets-deadline flag,
claimed free memory relative to the task's need, claimed battery. All self-reported."""

ATTESTED = slice(8, 15)
"""four trust dimensions, uncertainty, log evidence count, violation count."""

TRUST_DIMS = slice(8, 12)
"""The four trust dimensions on their own, for the scalar-trust ablation."""

UNCERTAINTY = slice(12, 13)

ADVERTISED_FEATURES = 8
ATTESTED_FEATURES = 7
SCALAR_TRUST_FEATURES = ADVERTISED_FEATURES + 2
"""Advertised block plus one aggregate reputation number and its uncertainty."""
_CRITICALITIES = list(Criticality)


def _safe_log(x: float) -> float:
    return math.log1p(max(0.0, x))


def task_features(task: Task, cfg: SimConfig, context: Optional[DecisionContext] = None,
                  now: Optional[float] = None) -> List[float]:
    one_hot = [1.0 if task.criticality is c else 0.0 for c in _CRITICALITIES]
    spec = cfg.tasks.classes[task.criticality]
    remaining = task.deadline_s if context is None else context.remaining_s
    return one_hot + [
        task.deadline_s * 10.0,
        task.compute_mcycles / 100.0,
        task.input_mb,
        cfg.feature_floor(task.criticality),
        max(0.0, min(remaining / max(task.deadline_s, 1e-6), 1.0)),
        1.0 if context is not None and context.migration else 0.0,
        1.0 if context is not None and context.can_transfer else 0.0,
    ] + [
        1.0 if context is not None and context.reason == r else 0.0 for r in RESCHEDULE_REASONS
    ] + [
        min(context.overrun, 5.0) / 5.0 if context is not None else 0.0,
    ]


def candidate_features(candidate: CandidateView, task: Task, cfg: SimConfig) -> List[float]:
    """Advertised and attested quantities for one fog node.

    The advertised block is what an attacker controls; the attested block is what it does not.
    They are adjacent in the vector rather than mixed, so an attention gate that learns to
    discount the first conditional on the second has a clean representation to do it with.
    """
    advert = candidate.advert
    promised = candidate.estimated_completion_s(task)
    trust = candidate.trust
    need = max(task.memory_mb, 1.0)

    # --- self-reported, falsifiable
    features = [
        advert.cpu_ghz / 4.0,
        min(advert.queue_delay_s, 5.0) / 5.0,
        advert.link_latency_s * 100.0,
        advert.bandwidth_mbps / 100.0,
        min(promised / max(task.deadline_s, 1e-6), 5.0) / 5.0,
        1.0 if promised <= task.deadline_s else 0.0,
        min(advert.memory_free_mb / need, 4.0) / 4.0,
        advert.energy_fraction,
    ]
    # --- ledger-attested
    if trust is None:
        features += [cfg.trust.prior] * 4 + [1.0, 0.0, 0.0]
    else:
        features += [trust.values[d] for d in TrustDim]
        features += [
            trust.uncertainty,
            _safe_log(trust.evidence_count) / 6.0,
            min(trust.violations, 3) / 3.0,
        ]
    return features


def _fallback_graph(candidates: Sequence[CandidateView], task: Task) -> tuple:
    """A one-vehicle graph built from the candidates' own links, for callers with no context.

    Used by tests and by any path that has no vehicle behind the request. With no link either,
    every edge is marked reachable so attention is not masked to nothing.
    """
    vehicles = np.zeros((1, VEHICLE_FEATURES), dtype=np.float32)
    vehicles[0, -2] = task.deadline_s * 10.0
    vehicles[0, -1] = 1.0
    edges = np.zeros((1, len(candidates), EDGE_FEATURES), dtype=np.float32)
    for j, c in enumerate(candidates):
        if c.link is not None:
            edges[0, j] = edge_row(c.link, False)
        else:
            edges[0, j, 4] = 1.0
    return vehicles, edges


def encode_decision(task: Task, candidates: Sequence[CandidateView], cfg: SimConfig,
                    context: Optional[DecisionContext] = None) -> dict:
    """Every tensor the network needs for one scheduling decision."""
    rows = [candidate_features(c, task, cfg) for c in candidates]
    if context is not None and context.vehicles is not None:
        vehicles, edges = context.vehicles, context.edges
    else:
        vehicles, edges = _fallback_graph(candidates, task)
    global_state = (context.global_state if context is not None
                    and context.global_state is not None
                    else np.zeros(GLOBAL_FEATURES, dtype=np.float32))
    if context is not None and context.rsus is not None:
        rsus, rsu_mask = context.rsus, context.rsu_mask
    else:
        rsus = np.zeros((2, RSU_FEATURES), dtype=np.float32)
        rsu_mask = np.zeros(2, dtype=bool)
    return {
        "nodes": torch.tensor(rows, dtype=torch.float32),
        "vehicles": torch.as_tensor(np.asarray(vehicles, dtype=np.float32)),
        "edges": torch.as_tensor(np.asarray(edges, dtype=np.float32)),
        "task": torch.tensor(task_features(task, cfg, context), dtype=torch.float32),
        "global_state": torch.as_tensor(np.asarray(global_state, dtype=np.float32)),
        "transfer_ok": torch.tensor(bool(context is not None and context.can_transfer)),
        "rsus": torch.as_tensor(np.asarray(rsus, dtype=np.float32)),
        "rsu_mask": torch.as_tensor(np.asarray(rsu_mask, dtype=bool)),
        "keep_ok": torch.tensor(bool(context is not None and context.can_keep)),
    }
