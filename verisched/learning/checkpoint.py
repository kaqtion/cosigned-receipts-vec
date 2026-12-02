"""Loading trained weights together with the regime they were trained against.

A checkpoint is not self-describing: weights trained against a ten-fold lie behave very
differently from weights trained against a mild exaggeration, and nothing in a bare
``state_dict`` says which. Evaluating one at the other's dishonesty is an out-of-distribution
test that reads like a fair comparison - `demo.py --trained --dishonesty 0.3` was doing exactly
that against a checkpoint trained at 1.0, and reported the learned policy as worse than round
robin. The weights were fine; the comparison was not.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn


class CheckpointMismatch(Exception):
    """The file was trained for a different network shape than the current code builds."""


def load_checkpoint(path: Path, net: nn.Module) -> Tuple[nn.Module, Optional[float]]:
    """Load weights into ``net``. Returns it with the training dishonesty, if recorded.

    Older checkpoints are a bare state_dict with no regime attached; those return None rather
    than a guess, so a caller can say "unknown" instead of implying a match.
    """
    blob = torch.load(path, weights_only=False)
    state, regime = (blob["state_dict"], blob.get("dishonesty")) \
        if isinstance(blob, dict) and "state_dict" in blob else (blob, None)
    try:
        net.load_state_dict(state)
    except RuntimeError as exc:
        # Weights from before an architecture change (D-30, D-35) cannot be used; say so in
        # one line instead of a wall of missing-key errors.
        raise CheckpointMismatch(
            f"{path.name} was trained for an older network shape and cannot be loaded. "
            f"Retrain it: python -m experiments.phase2d_learned --train"
        ) from exc
    return net, regime
