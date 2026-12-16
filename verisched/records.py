"""On-chain record types.

These are the objects the smart contracts carry: what a node promised
(``ResourceCommitment``), what an RSU assigned (``Assignment``), what the node asserts it
returned (``CompletionClaim``), and what the ledger concludes actually happened (``Receipt``).
Pure data with no dependencies, so both the trust module and the ledger can import them.

Receipt authorship is the load-bearing part. See D-01 and D-12:

  * the serving node never signs the record that scores it;
  * the requesting vehicle is the only party that observes delivery, so its counter-signature
    is what corroborates one;
  * because that makes a withheld signature powerful, the node may post its own signed
    completion claim, and a one-sided receipt is scored against nobody;
  * the attesting RSU must be independent of the serving node, which matters precisely when
    the serving node is itself an RSU-attached server.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import TYPE_CHECKING, FrozenSet, Optional

if TYPE_CHECKING:  # pragma: no cover
    from verisched.tasks import Task


THRASH_FACTOR = 3.0
"""Service-time multiplier when a task does not fit in a node's free memory (D-32)."""


class ReceiptRejected(Exception):
    """Raised by submitReceipt when a record does not satisfy the attestation rules."""


class ReceiptStatus(str, Enum):
    """How the two independent accounts of an execution line up."""

    CORROBORATED = "corroborated"
    """The requesting vehicle counter-signed delivery. Full evidence, both directions."""

    UNCONTESTED = "uncontested"
    """No vehicle signature and no competing claim from the node. Non-delivery stands, and is
    scored: a node that genuinely dropped a task has no reason to contest, and staying silent
    is how an honest failure looks."""

    DISPUTED = "disputed"
    """The node asserts it delivered; the vehicle did not counter-sign. The two accounts are
    irreconcilable from the ledger's side, so this scores *neither* party's trust. It is
    counted instead, and the counting is what catches whichever side is lying (see
    ``verisched.disputes``)."""


@dataclass(frozen=True)
class ResourceCommitment:
    """What the node advertised, signed by the node. Self-reported and falsifiable.

    This and ``CompletionClaim`` are the only records the serving node signs. Recording it is
    what turns an inflated claim from a transient message into evidence: honesty is scored by
    comparing this promise against a receipt the node did not write.
    """

    node_id: str
    committed_at: float
    cpu_ghz: float
    queue_delay_s: float
    link_latency_s: float
    bandwidth_mbps: float
    truthful: bool = True
    """Ground truth for metrics only. No scheduler and no contract may read this field."""

    memory_free_mb: float = 1e9
    """Claimed free memory (D-32). Falsifiable like everything else in this record."""

    energy_fraction: float = 1.0
    """Claimed remaining battery, 0-1 (D-32). Mains-powered servers report 1."""

    def transfer_s(self, input_mb: float, result_mb: float) -> float:
        return 2.0 * self.link_latency_s + (input_mb + result_mb) * 8.0 / self.bandwidth_mbps

    def estimated_completion_s(self, task: "Task") -> float:
        """The promise: how long this node claims the task will take, end to end."""
        compute = task.compute_mcycles / (self.cpu_ghz * 1000.0)
        if getattr(task, "memory_mb", 0.0) > self.memory_free_mb:
            # A node that has admitted it is short of memory quotes the thrashing it expects.
            compute *= THRASH_FACTOR
        return self.queue_delay_s + compute + self.transfer_s(task.input_mb, task.result_mb)

    def as_claim(self) -> "ResourceCommitment":
        """Strip the ground-truth flag. Used when handing the record to a scheduler."""
        return replace(self, truthful=True)


@dataclass(frozen=True)
class Assignment:
    """assignTask: the RSU's record of what it gave to whom, and on what claim."""

    task_id: str
    node_id: str
    vehicle_id: str
    rsu_id: str
    assigned_at: float
    deadline_at: float
    commitment: ResourceCommitment
    """The claim in force at assignment time. Honesty evidence is scored against this."""

    promised_completion_s: float
    spot_checked: bool = False


@dataclass(frozen=True)
class CompletionClaim:
    """The serving node's own signed assertion that it returned a result.

    Deliberately *not* evidence. It exists so that a node cannot be convicted of
    non-delivery purely by a counterparty's silence — it gives the node a way to contest,
    which is the whole point of the dispute path. A node that files one when it dropped the
    task is lying, but the ledger cannot tell which side lied from a single interaction, which
    is exactly why a disputed receipt scores nobody and is counted instead.
    """

    task_id: str
    node_id: str
    claimed_completed_at: float
    result_hash: str


@dataclass(frozen=True)
class Receipt:
    """submitReceipt: the ledger's record of an execution and how well attested it is."""

    task_id: str
    node_id: str
    """Subject of the receipt: the node being scored. Never a signer."""

    vehicle_id: str
    attestor_rsu_id: str
    """The RSU submitting the record. Must be independent of the subject (see validate)."""

    subject_operator: str
    attestor_operator: str
    assigned_at: float
    deadline_at: float

    vehicle_signed_at: Optional[float]
    """GPS time at which the requesting vehicle counter-signed receipt of a result.
    None means it did not counter-sign — which is a claim of non-delivery, not a fact."""

    result_hash: Optional[str]
    node_claim: Optional[CompletionClaim]
    signers: FrozenSet[str]
    clock_source: str = "gps"
    urgent: bool = False
    """Whether the task was safety-critical. Public: the class is part of the assignment."""
    signatures: tuple = ()
    """(party, Ed25519 signature) pairs when real signatures are on (D-43); empty otherwise."""
    timestamp_tolerance_s: float = float("inf")
    """How far the vehicle's delivery time may trail the node's signed claim before the two
    accounts count as contradictory (D-33). Infinite reproduces the pre-D-33 rule."""
    cross_operator: bool = True
    """Enforce that attestation crosses an operator boundary. False only for the Step 2
    ablation that switches the rule off."""
    relay_check: bool = False
    """DisputeConfig.relay_check: a delivery claim on a receipt whose RSU relayed no result (no
    result hash) and that the car did not sign is false, so the receipt is uncontested, not disputed."""

    # -- how the two accounts line up --------------------------------------------------------

    @property
    def status(self) -> ReceiptStatus:
        if self.vehicle_signed_at is not None:
            # The vehicle attests receipt. A node has no incentive to deny having delivered,
            # so a vehicle signature settles *whether* it delivered. It does not settle *when*:
            # a vehicle can sign a real delivery late to bad-mouth the node's timeliness, so a
            # vehicle time that trails the node's own signed claim beyond the tolerance is two
            # contradictory accounts, and scores nobody (D-33).
            if (self.node_claim is not None and self.vehicle_signed_at
                    - self.node_claim.claimed_completed_at > self.timestamp_tolerance_s):
                return ReceiptStatus.DISPUTED
            return ReceiptStatus.CORROBORATED
        if self.node_claim is None:
            return ReceiptStatus.UNCONTESTED
        if self.relay_check and self.result_hash is None:
            # The result would have passed through the filing RSU, which saw none: the node's claim
            # is contradicted by the one party that relayed the job, so the failure stands.
            return ReceiptStatus.UNCONTESTED
        return ReceiptStatus.DISPUTED

    @property
    def delivered(self) -> bool:
        return self.status is ReceiptStatus.CORROBORATED

    @property
    def disputed(self) -> bool:
        return self.status is ReceiptStatus.DISPUTED

    @property
    def scores_trust(self) -> bool:
        """A disputed receipt updates no trust dimension for either party (D-12)."""
        return self.status is not ReceiptStatus.DISPUTED

    @property
    def completed_at(self) -> Optional[float]:
        return self.vehicle_signed_at

    # -- contract-level validation -------------------------------------------------------------

    def validate(self) -> None:
        """The attestation rules, enforced in the contract rather than trusted to callers."""
        # Checked before the general self-signing rule so that the RSU-as-server case reports
        # what is actually wrong with it, rather than the confusing "a node may not attest to
        # its own delivery" that the subsuming rule would produce for an RSU.
        if self.attestor_rsu_id == self.node_id:
            raise ReceiptRejected(
                f"receipt for {self.task_id}: the attesting RSU is the serving node "
                f"({self.node_id}); an RSU-served task must be attested by a different peer"
            )
        if self.node_id in self.signers:
            raise ReceiptRejected(
                f"receipt for {self.task_id} carries a signature from its own subject "
                f"{self.node_id}: a node may not attest to its own delivery"
            )
        if self.attestor_rsu_id not in self.signers:
            raise ReceiptRejected(
                f"receipt for {self.task_id} is missing the attesting RSU's signature "
                f"({self.attestor_rsu_id})"
            )
        if self.vehicle_signed_at is not None and self.vehicle_id not in self.signers:
            raise ReceiptRejected(
                f"receipt for {self.task_id} records a vehicle counter-signature time but "
                f"carries no signature from {self.vehicle_id}"
            )
        # Sharing a sponsoring operator is the attestor-is-the-node problem one step removed:
        # an operator could enrol a node and then attest for it.
        if self.cross_operator and self.attestor_operator == self.subject_operator:
            raise ReceiptRejected(
                f"receipt for {self.task_id}: attestor and subject share operator "
                f"{self.subject_operator}; attestation must cross an operator boundary"
            )
        if self.clock_source != "gps":
            raise ReceiptRejected(
                f"receipt for {self.task_id} uses clock source {self.clock_source!r}; "
                f"timestamps must reference GPS time so they are comparable across zones"
            )

    # -- derived timings -----------------------------------------------------------------------

    @property
    def elapsed_s(self) -> Optional[float]:
        if self.completed_at is None:
            return None
        return self.completed_at - self.assigned_at

    @property
    def budget_s(self) -> float:
        return self.deadline_at - self.assigned_at

    @property
    def on_time(self) -> bool:
        return self.delivered and self.completed_at is not None and self.completed_at <= self.deadline_at


@dataclass(frozen=True)
class RescheduleRecord:
    """recordReschedule: a running task was moved off a node, and why (D-31).

    The brief lists "rescheduling event" among what the ledger stores. It is filed by the RSU
    that made the call and carries no verdict on its own - where the move was caused by the
    node failing (it left, or it overran its promise) the verdict travels separately as an
    ordinary receipt; where it was not (the vehicle moved, or trust fell for other reasons) the
    node is not scored for it at all.
    """

    task_id: str
    from_node: str
    rsu_id: str
    reason: str
    at: float
    to_zone: int


@dataclass(frozen=True)
class ViolationRecord:
    """recordViolation. Permanent: violations never decay (D-03), unlike trust itself."""

    node_id: str
    operator_id: str
    dimension: str
    recorded_at: float
    detail: str
