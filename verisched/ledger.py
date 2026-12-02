"""Ledger interface, plus the simulated implementation used for training (D-02).

``LedgerClient`` is the contract surface from the project description, named once so that a
real Fabric client and the simulator are interchangeable. ``SimLedger`` implements it in pure
Python with the read/write asymmetry that RewardChain measured on Fabric:

    reads   ~1000 TPS, near-zero latency   -> a memory lookup against a cached mirror
    writes  ~290 TPS, ~12 ms + block time  -> queued, batched, settled seconds later

That asymmetry is the whole reason the architecture works under a 40 ms deadline, so it is
modelled explicitly rather than assumed away. It is also an attack surface: between a node
defecting and the trust update becoming visible, the scheduler is reading stale-good trust.
``time_to_visibility`` reports that window, and the isolation-time metric includes it.

Training never touches real Fabric. Real Fabric and Caliper produce the reported overhead
numbers and one end-to-end integration demo against this same interface.
"""

from __future__ import annotations

import heapq
import itertools
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Mapping, Optional

from verisched.batching import ROOT_BYTES, EpochBatcher
from verisched.config import SimConfig
from verisched.disputes import DisputeRegistry
from verisched.enums import Criticality, TrustDim
from verisched.records import Assignment, Receipt, ResourceCommitment, ViolationRecord
from verisched.trust import TrustState, TrustView

# Rough on-chain record sizes, for the storage-growth metric.
_BYTES = {"register": 160, "commit": 128, "assign": 192, "receipt": 224, "trust": 96, "violation": 160}


@dataclass
class LedgerStats:
    writes_submitted: int = 0
    writes_committed: int = 0
    reads: int = 0
    mirror_refreshes: int = 0
    max_pending: int = 0
    storage_bytes: int = 0
    """On-chain only. Under epoch aggregation this is roots, not records."""

    offchain_bytes: int = 0
    epochs_sealed: int = 0
    records_aggregated: int = 0
    commit_delays: List[float] = field(default_factory=list)
    rejected_receipts: int = 0
    refused_registrations: int = 0
    """Nodes whose operator's deposit was exhausted (D-42)."""

    @property
    def records_per_write(self) -> float:
        if not self.writes_submitted:
            return 0.0
        return max(self.records_aggregated, self.writes_submitted) / self.writes_submitted

    @property
    def mean_commit_delay_s(self) -> float:
        return sum(self.commit_delays) / len(self.commit_delays) if self.commit_delays else 0.0

    @property
    def p95_commit_delay_s(self) -> float:
        if not self.commit_delays:
            return 0.0
        ordered = sorted(self.commit_delays)
        return ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]


class LedgerClient(ABC):
    """The smart-contract surface. Implemented by SimLedger and (later) a Fabric gateway."""

    @abstractmethod
    def register_node(self, node_id: str, operator_id: str, now: float) -> None:
        """registerNode: identity plus the sponsoring-operator anchor (D-05)."""

    @abstractmethod
    def commit_resources(self, commitment: ResourceCommitment, now: float) -> None:
        """commitResources: the node's signed advertisement, so a lie is later provable."""

    @abstractmethod
    def assign_task(self, assignment: Assignment, now: float) -> None:
        """assignTask."""

    def record_reschedule(self, record, now: float) -> None:
        """recordReschedule (D-31). No-op unless the ledger keeps records."""

    @abstractmethod
    def submit_receipt(self, receipt: Receipt, now: float) -> None:
        """submitReceipt. Rejects any receipt not co-signed by the vehicle and the RSU (D-01)."""

    @abstractmethod
    def update_trust(self, node_id: str, evidence: Mapping[TrustDim, float], observed_at: float,
                     now: float, criticality: Optional[Criticality] = None) -> None:
        """updateTrust. ``observed_at`` is when the evidence was generated, which is what the
        evidence-age decay runs on — not when the write happens to commit.

        ``criticality`` is the class of the task the evidence came from. Read by ``TrustState``
        under class segmentation (D-28), which scores each class from its own evidence.

        This docstring used to pre-register a hypothesis: segmentation divides an already-thin
        evidence stream by three, portable reputation is exactly what supplies more evidence per
        node, so if segmentation turned out to be affordable only under shared trust, that would
        be a direct argument for the ledger. It was tested as soon as segmentation existed, and
        the answer is **no** (D-29). The interaction - is sharing worth *more* when evidence is
        segmented? - has an interval spanning zero on both seed sets. A real benefit of sharing
        did show up on deadline miss under segmentation and replicated, but it is a main effect,
        not the amplification this comment predicted."""

    @abstractmethod
    def read_trust(self, node_id: str,
                   criticality: Optional[Criticality] = None) -> Optional[TrustView]:
        """The critical-path read: a memory lookup against the agent's cached mirror.

        With ``criticality`` and class segmentation on, the view is built from that class's
        evidence alone (D-28).

        Returns None for a node whose registration has not yet become visible. That is not an
        error — it is the Fog-B case from the motivating scenario, and the policy has to decide
        what to risk on a node with no record at all.
        """

    @abstractmethod
    def tick(self, now: float) -> None:
        """Advance ledger time: commit due writes, refresh the mirror on its interval."""

    @abstractmethod
    def bootstrap(self, now: float) -> None:
        """Settle everything queued so far and refresh the mirror immediately.

        Used once at t = 0. The ledger predates the simulation run, so the nodes already
        present when the run starts have visible records; making the agent wait a block for
        them would be an artefact of the simulation's start, not of the design.
        """

    @abstractmethod
    def read_dispute_flag(self, node_id: str) -> bool:
        """Detector output for this node, read separately from its trust (D-16)."""

    @abstractmethod
    def read_own_trust(self, node_id: str) -> Optional[TrustView]:
        """A node reading its own public reputation directly from a peer.

        Part of the interface because the ledger is readable by construction: a K2 attacker
        (D-08) uses exactly this, and pretending otherwise would be a strawman threat model.
        """

    @property
    @abstractmethod
    def enabled(self) -> bool:
        ...


class SimLedger(LedgerClient):
    def __init__(self, cfg: SimConfig) -> None:
        self.cfg = cfg
        self.trust_cfg = cfg.trust
        self.lcfg = cfg.ledger
        self.world: Dict[str, TrustState] = {}
        self._mirror: Dict[str, TrustView] = {}
        self._class_mirror: Dict[Criticality, Dict[str, TrustView]] = {}
        """Per-class snapshots, built at refresh time so a segmented read stays a memory
        lookup on the critical path. Four views per node instead of one is four times the
        refresh cost and no change at all to read latency, which is the side that has to
        fit inside a 40 ms deadline."""
        self._flag_mirror: set = set()
        self._pending: List[tuple] = []
        self._seq = itertools.count()
        self._next_slot = 0.0
        self._last_refresh = -1e9
        self.violations: List[ViolationRecord] = []
        self.receipts: List[Receipt] = []
        self.reschedules: List = []
        self.dispute_registry = DisputeRegistry(cfg.disputes)
        self.slashed: Dict[str, float] = {}
        """Deposit slashed per operator for its nodes' violations (D-42)."""
        self._batcher = EpochBatcher(epoch_s=self.lcfg.epoch_s)
        self.stats = LedgerStats()

    # -- write path (off the critical path) -------------------------------------------------

    def _enqueue(self, now: float, kind: str, fn: Callable[[], None], key: str = "") -> None:
        """Route a record according to the write mode (D-13).

        In epoch_root mode nothing here touches the chain: the record is held off-chain and
        hashed into the epoch's tree, and a single root transaction carries the whole epoch.
        """
        if self.lcfg.write_mode == "epoch_root":
            self._batcher.add(
                key or f"{kind}:{next(self._seq)}",
                kind,
                _BYTES.get(kind, 128),
                fn,
                now,
            )
            return
        self._chain_write(now, _BYTES.get(kind, 128), fn)

    def _chain_write(self, now: float, size_bytes: int, fn: Callable[[], None]) -> None:
        # Writes serialise at the ledger's sustained throughput, so a burst queues rather than
        # committing instantly. Under overload this is what makes trust lag reality.
        slot = max(now, self._next_slot)
        self._next_slot = slot + 1.0 / self.lcfg.max_write_tps
        commit_at = slot + self.lcfg.write_latency_s + self.lcfg.block_interval_s
        heapq.heappush(self._pending, (commit_at, next(self._seq), fn))
        self.stats.writes_submitted += 1
        self.stats.storage_bytes += size_bytes
        self.stats.commit_delays.append(commit_at - now)
        self.stats.max_pending = max(self.stats.max_pending, len(self._pending))

    def _seal_epoch(self, now: float) -> None:
        epoch, effects = self._batcher.seal(now)

        def _apply() -> None:
            for effect in effects:
                effect()

        self.stats.epochs_sealed += 1
        self.stats.records_aggregated += epoch.leaf_count
        self._chain_write(now, ROOT_BYTES, _apply)

    def operator_standing(self, operator_id: str) -> float:
        """What is left of the operator's deposit, as a fraction (D-42). 1.0 when unused."""
        ops = self.cfg.operators
        if not ops.enabled:
            return 1.0
        return max(0.0, 1.0 - self.slashed.get(operator_id, 0.0) / ops.deposit)

    def register_node(self, node_id: str, operator_id: str, now: float) -> None:
        def _apply() -> None:
            if node_id in self.world:
                return
            standing = self.operator_standing(operator_id)
            if standing <= 0.0:
                # The deposit is gone: this operator can vouch for no one.
                self.stats.refused_registrations += 1
                return
            cfg = self.trust_cfg
            if standing < 1.0:
                cfg = replace(cfg, prior=cfg.prior * standing)
            self.world[node_id] = TrustState(node_id, operator_id, cfg, now)

        self._enqueue(now, "register", _apply)

    def commit_resources(self, commitment: ResourceCommitment, now: float) -> None:
        # The claim itself needs no world-state mutation; recording it is what makes the later
        # commitment-versus-receipt comparison provable rather than hearsay.
        self._enqueue(now, "commit", lambda: None)

    def assign_task(self, assignment: Assignment, now: float) -> None:
        self._enqueue(now, "assign", lambda: None)

    def record_reschedule(self, record, now: float) -> None:
        self._enqueue(now, "reschedule", lambda: self.reschedules.append(record))

    def submit_receipt(self, receipt: Receipt, now: float) -> None:
        try:
            receipt.validate()
            if self.cfg.ledger.real_signatures:
                from verisched import crypto
                if not crypto.verify(receipt):
                    raise ValueError(f"receipt {receipt.task_id}: a listed signature is missing "
                                     "or does not match its contents")
        except Exception:
            self.stats.rejected_receipts += 1
            raise

        def _apply() -> None:
            self.receipts.append(receipt)
            self.dispute_registry.record(receipt, now)

        self._enqueue(now, "receipt", _apply)

    def resolves_for_node(self, receipt: Receipt) -> bool:
        return self.dispute_registry.resolves_in_favour_of_node(receipt)

    def carry(self, state: TrustState) -> None:
        """Install a record earned in a previous session (Step 2 carry-over). It is history, not
        a new write, so it lands at once and is visible from the next mirror refresh."""
        self.world[state.node_id] = state

    def update_trust(
        self, node_id: str, evidence: Mapping[TrustDim, float], observed_at: float, now: float,
        criticality: Optional[Criticality] = None,
    ) -> None:
        def _apply() -> None:
            state = self.world.get(node_id)
            if state is None:
                return
            for dim, r in evidence.items():
                violation = state.observe(dim, r, observed_at, criticality=criticality)
                if violation is not None:
                    self.violations.append(violation)
                    if self.cfg.operators.enabled:
                        self.slashed[state.operator_id] = (self.slashed.get(state.operator_id, 0.0)
                                                           + self.cfg.operators.slash_per_violation)

        self._enqueue(now, "trust", _apply)

    # -- read path (on the critical path) ---------------------------------------------------

    def read_trust(self, node_id: str,
                   criticality: Optional[Criticality] = None) -> Optional[TrustView]:
        self.stats.reads += 1
        if criticality is not None and self._class_mirror:
            # A node absent from the global mirror is not yet visible at all; one present
            # globally but absent from a class mirror cannot happen, since both are built in
            # the same pass. Guarding on the global mirror keeps "not yet visible" and "no
            # record in this class" as the distinct answers they are.
            if node_id not in self._mirror:
                return None
            return self._class_mirror[criticality].get(node_id)
        return self._mirror.get(node_id)

    def read_dispute_flag(self, node_id: str) -> bool:
        """Separate read, deliberately. The flag is detector output, not trust (D-16)."""
        return node_id in self._flag_mirror

    def read_own_trust(self, node_id: str) -> Optional[TrustView]:
        """A node querying a peer for its own public reputation. Not the agent's cache: this
        is fresher, which is the honest reading of a K2 attacker's capability (D-08)."""
        state = self.world.get(node_id)
        return state.read(self._last_refresh) if state else None

    # -- time -------------------------------------------------------------------------------

    def tick(self, now: float) -> None:
        if self.lcfg.write_mode == "epoch_root" and self._batcher.due(now):
            self._seal_epoch(now)
        while self._pending and self._pending[0][0] <= now:
            _, _, fn = heapq.heappop(self._pending)
            fn()
            self.stats.writes_committed += 1
        if now - self._last_refresh >= self.lcfg.cache_refresh_s:
            self._refresh(now)

    def _refresh(self, now: float) -> None:
        # Flags are re-derived per epoch rather than per receipt: cheaper, and a fair model of
        # derived state that peers agree on at block boundaries.
        self.dispute_registry.recompute(now)
        self._mirror = {nid: st.read(now) for nid, st in self.world.items()}
        self._class_mirror = (
            {k: {nid: st.read(now, k) for nid, st in self.world.items()} for k in Criticality}
            if self.cfg.trust.class_segmented else {}
        )
        # Snapshotted separately from trust, never stamped onto it (D-16).
        self._flag_mirror = {
            nid for nid in self.world if self.dispute_registry.node_flagged(nid)
        }
        self._last_refresh = now
        self.stats.mirror_refreshes += 1

    def bootstrap(self, now: float) -> None:
        if self.lcfg.write_mode == "epoch_root" and self._batcher.pending_records:
            self._seal_epoch(now)
        while self._pending:
            _, _, fn = heapq.heappop(self._pending)
            fn()
            self.stats.writes_committed += 1
        self._next_slot = now
        self._refresh(now)

    @property
    def enabled(self) -> bool:
        return True

    @property
    def time_to_visibility(self) -> float:
        """Worst-case lag between a node defecting and the scheduler being able to see it.

        Epoch aggregation adds up to one epoch to this: a record produced just after a root is
        sealed waits for the next one. That is the latency half of D-13's trade.
        """
        base = self.lcfg.write_latency_s + self.lcfg.block_interval_s + self.lcfg.cache_refresh_s
        return base + (self.lcfg.epoch_s if self.lcfg.write_mode == "epoch_root" else 0.0)


class NullLedger(LedgerClient):
    """The no-trust control: no records, no trust, no floor. Deliberately not a stub."""

    def register_node(self, node_id: str, operator_id: str, now: float) -> None: ...
    def commit_resources(self, commitment: ResourceCommitment, now: float) -> None: ...
    def assign_task(self, assignment: Assignment, now: float) -> None: ...
    def submit_receipt(self, receipt: Receipt, now: float) -> None: ...
    def update_trust(self, node_id, evidence, observed_at: float, now: float,
                     criticality=None) -> None: ...
    def read_trust(self, node_id: str, criticality=None) -> Optional[TrustView]:
        return None

    def read_dispute_flag(self, node_id: str) -> bool:
        return False

    def read_own_trust(self, node_id: str) -> Optional[TrustView]:
        return None

    def operator_standing(self, operator_id: str) -> float:
        return 1.0

    def tick(self, now: float) -> None: ...
    def bootstrap(self, now: float) -> None: ...

    def resolves_for_node(self, receipt: Receipt) -> bool:
        return False

    @property
    def enabled(self) -> bool:
        return False

    @property
    def stats(self) -> LedgerStats:  # type: ignore[override]
        return LedgerStats()


class OperatorLedgers(LedgerClient):
    """Per-operator trust (Step 2 ablation): each operator's cars build and read their own store.

    The question it answers is the supervisor's: does pooling evidence across operators help,
    or does it average away what one operator's cars saw? Every store sees every registration,
    advert and assignment; a receipt and the trust it produces go only to the store of the
    operator whose car requested the job, and a decision for a car reads only that store.

    ``requester`` is the operator of the car the simulation is currently acting for, set by the
    environment around each decision and each receipt. A read with no car behind it - the
    attacker's own whitewash and hop checks, probation bookkeeping, the RSU summary - takes the
    store that has the most evidence on the node, i.e. the operator that knows it best.
    """

    def __init__(self, cfg: SimConfig) -> None:
        self.by_operator: Dict[str, SimLedger] = {
            f"op{i:02d}": SimLedger(cfg) for i in range(cfg.churn.n_operators)}
        self.requester: Optional[str] = None

    def _all(self) -> List["SimLedger"]:
        return list(self.by_operator.values())

    def _for(self, node_id: str) -> "SimLedger":
        if self.requester is not None:
            return self.by_operator[self.requester]
        best, most = self._all()[0], -1
        for ledger in self._all():
            view = ledger.read_own_trust(node_id)
            if view is not None and view.evidence_count > most:
                best, most = ledger, view.evidence_count
        return best

    def register_node(self, node_id: str, operator_id: str, now: float) -> None:
        for ledger in self._all():
            ledger.register_node(node_id, operator_id, now)

    def commit_resources(self, commitment: ResourceCommitment, now: float) -> None:
        for ledger in self._all():
            ledger.commit_resources(commitment, now)

    def assign_task(self, assignment: Assignment, now: float) -> None:
        for ledger in self._all():
            ledger.assign_task(assignment, now)

    def record_reschedule(self, record, now: float) -> None:
        for ledger in self._all():
            ledger.record_reschedule(record, now)

    def submit_receipt(self, receipt: Receipt, now: float) -> None:
        self._for(receipt.node_id).submit_receipt(receipt, now)

    def update_trust(self, node_id, evidence, observed_at: float, now: float,
                     criticality=None) -> None:
        self._for(node_id).update_trust(node_id, evidence, observed_at, now, criticality)

    def resolves_for_node(self, receipt: Receipt) -> bool:
        return self._for(receipt.node_id).resolves_for_node(receipt)

    def read_trust(self, node_id: str, criticality=None) -> Optional[TrustView]:
        return self._for(node_id).read_trust(node_id, criticality)

    def read_dispute_flag(self, node_id: str) -> bool:
        return self._for(node_id).read_dispute_flag(node_id)

    def read_own_trust(self, node_id: str) -> Optional[TrustView]:
        return self._for(node_id).read_own_trust(node_id)

    def operator_standing(self, operator_id: str) -> float:
        return min(l.operator_standing(operator_id) for l in self._all())

    def tick(self, now: float) -> None:
        for ledger in self._all():
            ledger.tick(now)

    def bootstrap(self, now: float) -> None:
        for ledger in self._all():
            ledger.bootstrap(now)

    @property
    def dispute_registry(self):
        return self._all()[0].dispute_registry

    @property
    def violations(self) -> list:
        return [v for l in self._all() for v in l.violations]

    @property
    def enabled(self) -> bool:
        return True

    @property
    def time_to_visibility(self) -> float:
        return self._all()[0].time_to_visibility

    @property
    def stats(self) -> LedgerStats:  # type: ignore[override]
        merged = LedgerStats()
        for st in (l.stats for l in self._all()):
            for k, v in vars(st).items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    setattr(merged, k, getattr(merged, k) + v if k != "max_pending"
                            else max(getattr(merged, k), v))
                elif isinstance(v, list):
                    getattr(merged, k).extend(v)
        return merged


def make_ledger(cfg: SimConfig) -> LedgerClient:
    if not cfg.ledger.enabled:
        return NullLedger()
    if cfg.ledger.backend == "fabric":
        from verisched.fabric_ledger import FabricLedger
        return FabricLedger(cfg)
    return SimLedger(cfg)


def make_zone_ledgers(cfg: SimConfig, n_zones: int) -> List[LedgerClient]:
    """One ledger per zone, or one ledger shared by all of them (D-20).

    This single substitution *is* the contribution-#3 ablation. Nothing else differs between
    the arms: same trust update, same floor, same policies. Under ``shared`` every zone holds
    the same object, so a node arrives carrying its record; under ``local`` each zone holds a
    private store fed only by the tasks it scheduled, which is what agent-local reputation
    means when stated precisely.
    """
    if not cfg.ledger.enabled:
        return [NullLedger() for _ in range(n_zones)]
    if cfg.zones.trust_mode == "shared":
        shared = make_ledger(cfg)
        return [shared for _ in range(n_zones)]
    if cfg.ledger.backend == "fabric":
        raise NotImplementedError("the Fabric backend is one shared ledger; trust_mode='local' is not supported")
    if cfg.zones.trust_mode == "local":
        return [SimLedger(cfg) for _ in range(n_zones)]
    if cfg.zones.trust_mode == "operator":
        per_operator = OperatorLedgers(cfg)
        return [per_operator for _ in range(n_zones)]
    raise ValueError(f"unknown trust_mode {cfg.zones.trust_mode!r}; "
                     f"expected 'shared', 'local' or 'operator'")
