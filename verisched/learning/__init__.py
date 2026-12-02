"""GAT encoder + MAPPO scheduling policy (Phase 2b).

Kept in its own package so the simulator stays light: importing `verisched` does not pull
in torch, and every phase-1 experiment runs without it.
"""

try:
    import torch as _torch  # noqa: F401
except ModuleNotFoundError as exc:  # pragma: no cover
    raise ModuleNotFoundError(
        "The learned scheduler needs PyTorch, which is not in the default install. Run:"
        "  pip install -e '.[dev,learn]'  "
        "Everything else in the project runs without it."
    ) from exc
