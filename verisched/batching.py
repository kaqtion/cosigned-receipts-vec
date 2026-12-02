"""Epoch aggregation: one Merkle root per epoch instead of one write per record (D-13).

Per-task on-chain writes do not scale and the arithmetic is not close. Four writes per
offloaded task against Fabric's ~290 TPS sustained caps the *entire consortium* at roughly 70
tasks per second, which one junction can exceed on its own, and storage runs to ~2.4 GB per
zone per day. Batching several writes into one transaction is a constant-factor improvement on
a structural problem.

Aggregating instead changes the shape. Receipts, commitments and assignments are kept
off-chain by the RSU that produced them and hashed into a Merkle tree; only the root goes on
chain, once per epoch. On-chain volume becomes a function of *time* rather than of task rate,
so throughput stops depending on how busy the junction is.

**What this costs the security argument, precisely.** With per-task writes, every record is
individually ordered and endorsed, so a record either exists on chain or does not. Under
aggregation the RSU chooses what goes into the tree, which introduces one new thing it could
do: omit a record. That is why the leaves are sorted by task id — a sorted Merkle tree
supports *non-inclusion* proofs, so a vehicle or node holding a signed receipt can prove the
RSU left it out. The omission is therefore detectable and attributable, and the RSU is already
an accountable consortium peer with stake (D-05). Aggregation moves the RSU from "cannot
suppress a record" to "cannot suppress a record undetectably", which is a real weakening and
should be stated as one rather than glossed.

**Retention.** Roots are permanent and tiny. The off-chain records behind them are not kept
forever: they are retained hot for a dispute window, then archived, then dropped, and the root
still proves whatever anyone kept a copy of. Without a retention policy the off-chain store
inherits the same growth problem the ledger just shed.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

ROOT_BYTES = 96
"""One epoch root transaction: root hash, epoch id, RSU signature, leaf count."""


def _leaf_hash(key: str, payload: str) -> str:
    return hashlib.sha256(f"{key}\x00{payload}".encode()).hexdigest()


def merkle_root(leaves: Sequence[Tuple[str, str]]) -> str:
    """Root over leaves sorted by key.

    Sorting is what makes non-inclusion provable: to show a task id is absent, produce the two
    adjacent leaves that bracket where it would sort and a path to each. An unsorted tree can
    only prove inclusion, which would let an RSU drop a record and shrug.
    """
    if not leaves:
        return hashlib.sha256(b"").hexdigest()
    level = [_leaf_hash(key, payload) for key, payload in sorted(leaves, key=lambda leaf: leaf[0])]
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if i + 1 < len(level) else left
            nxt.append(hashlib.sha256((left + right).encode()).hexdigest())
        level = nxt
    return level[0]


@dataclass
class Epoch:
    index: int
    root: str
    leaf_count: int
    sealed_at: float


@dataclass
class EpochBatcher:
    """Accumulates records off-chain and seals one root per epoch."""

    epoch_s: float
    _leaves: List[Tuple[str, str]] = field(default_factory=list)
    _effects: List[Callable[[], None]] = field(default_factory=list)
    _offchain_bytes: int = 0
    _index: int = 0
    _opened_at: Optional[float] = None
    sealed: List[Epoch] = field(default_factory=list)

    def add(self, key: str, payload: str, record_bytes: int, effect: Callable[[], None], now: float) -> None:
        if self._opened_at is None:
            self._opened_at = now
        self._leaves.append((key, payload))
        self._effects.append(effect)
        self._offchain_bytes += record_bytes

    @property
    def pending_records(self) -> int:
        return len(self._leaves)

    @property
    def offchain_bytes(self) -> int:
        return self._offchain_bytes

    def due(self, now: float) -> bool:
        return self._opened_at is not None and (now - self._opened_at) >= self.epoch_s

    def seal(self, now: float) -> Tuple[Epoch, List[Callable[[], None]]]:
        """Close the epoch. Returns the root plus the effects to apply when it commits."""
        epoch = Epoch(self._index, merkle_root(self._leaves), len(self._leaves), now)
        effects = self._effects
        self.sealed.append(epoch)
        self._index += 1
        self._leaves = []
        self._effects = []
        self._opened_at = None
        return epoch, effects
