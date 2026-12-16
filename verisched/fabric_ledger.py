"""The ledger on a real Hyperledger Fabric network (D-47).

``FabricLedger`` implements the same ``LedgerClient`` surface as ``SimLedger``, but world state
lives in the VeriSched chaincode (fabric/chaincode) on a Fabric network, reached through
fabric/bridge because Fabric has no Python SDK. Nothing about trust is computed here: the
chaincode validates every receipt, verifies signatures, updates trust, counts disputes, flags
urgent-dispute offenders and slashes operator deposits. This class only

  * buffers each epoch's records and submits them as one transaction every ``epoch_s``,
  * refreshes the schedulers' cached mirror from the chain every ``cache_refresh_s``, and
  * paces the simulation to the wall clock, so the network's real commit and read delays
    are what the schedulers experience - nothing is modelled.

Receipts are also validated here before they are sent, exactly as ``SimLedger`` does, so the
environment sees the same exceptions; the chaincode validates them again on its own.

Not ported: class-segmented trust (off by default), agent-local trust (one ledger per zone), and
the general dispute detector's resolution in a node's favour (off by default). Each raises or is
documented where it would apply.
"""

from __future__ import annotations

import json
import math
import time
import urllib.request
import uuid
from dataclasses import asdict
from types import SimpleNamespace
from typing import Dict, List, Mapping, Optional

from verisched.config import SimConfig
from verisched.enums import Criticality, TrustDim
from verisched.ledger import LedgerClient, LedgerStats
from verisched.records import Assignment, Receipt, ResourceCommitment
from verisched.trust import TrustView


def _finite(x):
    """JSON has no infinity; the chaincode reads null as 'unbounded'."""
    if isinstance(x, float) and math.isinf(x):
        return None
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    return x


def chain_config(cfg: SimConfig) -> dict:
    """The parameters the chaincode needs, stored on chain once by InitLedger."""
    return _finite({
        "trust": asdict(cfg.trust),
        "disputes": asdict(cfg.disputes),
        "operators": asdict(cfg.operators),
        "real_signatures": cfg.ledger.real_signatures,
    })


def receipt_record(r: Receipt) -> dict:
    import base64
    return _finite({
        "type": "receipt", "key": f"receipt:{r.task_id}:{r.node_id}",
        "task_id": r.task_id, "node_id": r.node_id, "vehicle_id": r.vehicle_id,
        "attestor_rsu_id": r.attestor_rsu_id, "subject_operator": r.subject_operator,
        "attestor_operator": r.attestor_operator, "assigned_at": r.assigned_at,
        "deadline_at": r.deadline_at, "vehicle_signed_at": r.vehicle_signed_at,
        "result_hash": r.result_hash,
        "node_claim": None if r.node_claim is None else {
            "claimed_completed_at": r.node_claim.claimed_completed_at},
        "signers": sorted(r.signers), "clock_source": r.clock_source, "urgent": r.urgent,
        "timestamp_tolerance_s": r.timestamp_tolerance_s,
        "relay_check": r.relay_check,
        "signatures": [[p, base64.b64encode(s).decode()] for p, s in r.signatures],
    })


class _Flags:
    """Stands in for SimLedger.dispute_registry where the environment reads flags back."""

    def __init__(self) -> None:
        self.nodes: Dict[str, SimpleNamespace] = {}
        self.vehicles: Dict[str, SimpleNamespace] = {}
        self.urgent: Dict[str, SimpleNamespace] = {}


class FabricLedger(LedgerClient):
    def __init__(self, cfg: SimConfig) -> None:
        if cfg.trust.class_segmented:
            raise NotImplementedError("class-segmented trust is not ported to the chaincode")
        self.cfg = cfg
        self.lcfg = cfg.ledger
        self.url = cfg.ledger.fabric_url.rstrip("/")
        self.stats = LedgerStats()
        self.receipts: List[Receipt] = []
        self.reschedules: List = []
        self.dispute_registry = _Flags()
        self.chain_stats: dict = {}
        self.bridge_stats: dict = {}
        self.max_lag_s = 0.0
        """How far the simulation fell behind the wall clock; large values mean the run was not
        really paced and ledger timing was looser than the network's."""
        self.paced_ticks = 0
        self.behind_ticks = 0
        """Ticks at which the simulation was more than 0.1 s behind the wall clock."""
        self._records: List[dict] = []
        self._epoch = 0
        self._last_seal = 0.0
        self._last_refresh = -1e9
        self._registered: Dict[str, str] = {}
        self._mirror: Dict[str, TrustView] = {}
        self._flags: set = set()
        self._slashed: Dict[str, float] = {}
        self._keys_sent: set = set()
        self._wall0: Optional[float] = None
        self.run_id = f"{cfg.seed}-{uuid.uuid4().hex[:10]}"
        """This run's namespace on the chain: helper ids repeat between runs, records must not."""
        self._post("/init", {"config": {**chain_config(cfg), "run": self.run_id}})

    # -- transport ---------------------------------------------------------------------------

    def _post(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(),
                                     headers={"content-type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=300) as resp:
            out = json.loads(resp.read())
        if isinstance(out, dict) and "error" in out:
            raise RuntimeError(f"bridge {path}: {out['error']}")
        return out

    def _get(self, path: str) -> dict:
        with urllib.request.urlopen(self.url + path, timeout=60) as resp:
            return json.loads(resp.read())

    # -- writes: buffered for the epoch --------------------------------------------------------

    def register_node(self, node_id: str, operator_id: str, now: float) -> None:
        self._registered.setdefault(node_id, operator_id)
        self._records.append({"type": "register", "key": f"register:{node_id}", "node_id": node_id,
                              "operator_id": operator_id, "at": now})

    def commit_resources(self, commitment: ResourceCommitment, now: float) -> None:
        self._records.append({"type": "commit", "node_id": commitment.node_id, "at": now,
                              "cpu_ghz": commitment.cpu_ghz, "queue_s": commitment.queue_delay_s})

    def assign_task(self, assignment: Assignment, now: float) -> None:
        self._records.append({"type": "assign", "key": f"assign:{assignment.task_id}:{assignment.node_id}",
                              "task_id": assignment.task_id, "node_id": assignment.node_id, "at": now})

    def record_reschedule(self, record, now: float) -> None:
        self.reschedules.append(record)
        self._records.append({"type": "reschedule", "task_id": record.task_id,
                              "from_node": record.from_node, "reason": record.reason, "at": now})

    def submit_receipt(self, receipt: Receipt, now: float) -> None:
        try:
            receipt.validate()
            if self.lcfg.real_signatures:
                from verisched import crypto
                if not crypto.verify(receipt):
                    raise ValueError(f"receipt {receipt.task_id}: a listed signature is missing "
                                     "or does not match its contents")
        except Exception:
            self.stats.rejected_receipts += 1
            raise
        if self.lcfg.real_signatures:
            from verisched import crypto
            for party in receipt.signers:
                if party not in self._keys_sent:
                    self._keys_sent.add(party)
                    self._records.append({"type": "key", "party": party,
                                          "pubkey": crypto.public_key_b64(party)})
        self.receipts.append(receipt)
        self._records.append(receipt_record(receipt))

    def update_trust(self, node_id: str, evidence: Mapping[TrustDim, float], observed_at: float,
                     now: float, criticality: Optional[Criticality] = None) -> None:
        self._records.append({
            "type": "trust", "node_id": node_id, "observed_at": observed_at,
            "evidence": {dim.value: r for dim, r in evidence.items()},
            "criticality": None if criticality is None else criticality.value,
        })

    def resolves_for_node(self, receipt: Receipt) -> bool:
        if self.cfg.disputes.detector_enabled:
            raise NotImplementedError("resolution by the general dispute detector is not ported")
        return False

    # -- reads: the cached mirror --------------------------------------------------------------

    def read_trust(self, node_id: str,
                   criticality: Optional[Criticality] = None) -> Optional[TrustView]:
        self.stats.reads += 1
        return self._mirror.get(node_id)

    def read_dispute_flag(self, node_id: str) -> bool:
        return node_id in self._flags

    def read_own_trust(self, node_id: str) -> Optional[TrustView]:
        # A node reading its own record from a peer: here the latest mirror, refreshed four
        # times a second from the chain.
        return self._mirror.get(node_id)

    def operator_standing(self, operator_id: str) -> float:
        ops = self.cfg.operators
        if not ops.enabled:
            return 1.0
        return max(0.0, 1.0 - self._slashed.get(operator_id, 0.0) / ops.deposit)

    # -- time ----------------------------------------------------------------------------------

    def _pace(self, now: float) -> None:
        scale = self.lcfg.fabric_time_scale
        if scale <= 0:
            return
        if self._wall0 is None:
            self._wall0 = time.monotonic() - now * scale
        delay = self._wall0 + now * scale - time.monotonic()
        self.paced_ticks += 1
        if delay > 0:
            time.sleep(delay)
        else:
            self.max_lag_s = max(self.max_lag_s, -delay)
            if delay < -0.1:
                self.behind_ticks += 1

    def _seal(self, now: float) -> None:
        self._last_seal = now
        if not self._records:
            return
        records, self._records = self._records, []
        self._epoch += 1
        self._post("/records", {"run": self.run_id, "epoch": self._epoch, "now": now, "records": records})
        self.stats.writes_submitted += 1
        self.stats.epochs_sealed += 1
        self.stats.records_aggregated += len(records)

    def _refresh(self, now: float) -> None:
        out = self._post("/views", {"run": self.run_id, "ids": list(self._registered), "now": now})
        mirror = {}
        for node_id, v in out["views"].items():
            mirror[node_id] = TrustView(
                node_id=v["node_id"], operator_id=v["operator_id"],
                values={TrustDim(d): x for d, x in v["values"].items()},
                uncertainty=v["uncertainty"], evidence_count=v["evidence_count"],
                violations=v["violations"], as_of=v["as_of"],
                confidence={TrustDim(d): x for d, x in v["confidence"].items()},
                evidence_weighted=v["evidence_weighted"], prior=v["prior"],
            )
        self._mirror = mirror
        self._flags = set(out["flags"])
        self._slashed = out.get("slashed", {})
        self.chain_stats = out.get("stats", {})
        self.dispute_registry.urgent = {n: SimpleNamespace(flagged=True) for n in self._flags}
        self._last_refresh = now
        self.stats.mirror_refreshes += 1

    def tick(self, now: float) -> None:
        self._pace(now)
        if now - self._last_seal >= self.lcfg.epoch_s:
            self._seal(now)
        if now - self._last_refresh >= self.lcfg.cache_refresh_s:
            self._refresh(now)

    def bootstrap(self, now: float) -> None:
        self._seal(now)
        self._post("/flush", {})
        self._refresh(now)
        self._wall0 = None

    def close(self) -> dict:
        """Submit what is left, wait for it to commit, and collect the network's statistics."""
        self._seal(self._last_seal)
        self._post("/flush", {})
        self.bridge_stats = self._get("/stats")
        return self.bridge_stats

    @property
    def enabled(self) -> bool:
        return True

    @property
    def time_to_visibility(self) -> float:
        """The configured bound; the measured value is in ``bridge_stats`` after ``close``."""
        lc = self.lcfg
        return lc.write_latency_s + lc.block_interval_s + lc.cache_refresh_s + lc.epoch_s
