"""Real signatures on receipts (D-43).

Until D-43 a signature was a name in ``Receipt.signers``: the contract checked who was listed,
not whether they had signed. Here every party - vehicle, RSU, node - holds an Ed25519 key pair,
the parties listed on a receipt sign its exact contents, and the ledger verifies every one. A
receipt that lists a vehicle it has no signature from, or whose contents changed after signing,
is rejected.

Keys are made on first use from the operating system's randomness, not the simulation's streams,
so switching signatures on changes no simulated outcome - only what the ledger can prove.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

_KEYS: Dict[str, Ed25519PrivateKey] = {}


def _key(party: str) -> Ed25519PrivateKey:
    if party not in _KEYS:
        _KEYS[party] = Ed25519PrivateKey.generate()
    return _KEYS[party]


def public_key(party: str):
    """The party's public key, as registered on the ledger."""
    return _key(party).public_key()


def message(receipt) -> bytes:
    """The exact receipt contents every signer commits to."""
    claim = receipt.node_claim
    signed_at = receipt.vehicle_signed_at
    # Every number is fixed-point so the chaincode (fabric/chaincode/lib/core.js) rebuilds the
    # same bytes: Python's and JavaScript's float-to-string rules differ (5.0 against 5).
    return "|".join(str(x) for x in (
        receipt.task_id, receipt.node_id, receipt.vehicle_id, receipt.attestor_rsu_id,
        receipt.subject_operator, receipt.attestor_operator, f"{receipt.assigned_at:.6f}",
        f"{receipt.deadline_at:.6f}", None if signed_at is None else f"{signed_at:.6f}",
        receipt.result_hash, None if claim is None else f"{claim.claimed_completed_at:.6f}",
        receipt.urgent,
    )).encode()


def public_key_b64(party: str) -> str:
    """The party's raw 32-byte Ed25519 public key, base64, as registered on chain."""
    import base64
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
    return base64.b64encode(public_key(party).public_bytes(Encoding.Raw, PublicFormat.Raw)).decode()


def sign(receipt):
    """The receipt with a signature from every party it lists."""
    body = message(receipt)
    return replace(receipt, signatures=tuple(sorted(
        (party, _key(party).sign(body)) for party in receipt.signers)))


def verify(receipt) -> bool:
    """Every listed signer has a valid signature over the receipt as it stands."""
    sigs = dict(receipt.signatures)
    body = message(receipt)
    for party in receipt.signers:
        if party not in sigs:
            return False
        try:
            public_key(party).verify(sigs[party], body)
        except InvalidSignature:
            return False
    return True
