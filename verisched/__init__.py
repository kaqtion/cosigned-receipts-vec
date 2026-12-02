"""VeriSched-VEC: trust-aware task scheduling in churn-prone vehicular edge networks.

Phase 1 scope: parametric churn, task generation, a simulated ledger with the Fabric
interface, four-dimensional trust, and non-learning baselines. The GAT encoder and MAPPO
agents arrive in Phase 2; nothing here has a dimension that depends on the node count, so
they drop in without reshaping the environment.
"""

from verisched.config import (
    AttackConfig,
    ChurnConfig,
    LedgerConfig,
    SimConfig,
    TaskConfig,
    TrustConfig,
)
from verisched.enums import AttackerKnowledge, Criticality, Outcome, TrustDim
from verisched.env import Simulation, run_simulation
from verisched.metrics import RunResult

__all__ = [
    "AttackConfig",
    "AttackerKnowledge",
    "ChurnConfig",
    "Criticality",
    "LedgerConfig",
    "Outcome",
    "RunResult",
    "SimConfig",
    "Simulation",
    "TaskConfig",
    "TrustConfig",
    "TrustDim",
    "run_simulation",
]
