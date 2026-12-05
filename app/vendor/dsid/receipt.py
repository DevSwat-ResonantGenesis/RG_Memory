from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Union

from .encoding import canonical_json, sha256_hex
from .keys import KeyPair
from .statement import Statement, VerificationError, parse_statement, sign_statement

RECEIPT = "dsid/receipt"


def content_digest(data: Union[bytes, str]) -> str:
    """Receipts carry digests, never raw inputs/outputs, so a public log leaks no content."""
    if isinstance(data, str):
        data = data.encode("utf-8")
    return "sha256:" + sha256_hex(data)


def action_digest(action: Mapping[str, Any]) -> str:
    return "sha256:" + sha256_hex(canonical_json(dict(action)))


def make_action(kind: str, name: str, **extra: Any) -> Dict[str, Any]:
    action = {"kind": kind, "name": name}
    action.update({k: v for k, v in extra.items() if v is not None})
    return action


def _validate_action(action: Any) -> None:
    if not isinstance(action, Mapping):
        raise VerificationError("receipt action must be an object")
    for key in ("kind", "name"):
        if not isinstance(action.get(key), str) or not action[key]:
            raise VerificationError(f"receipt action requires non-empty string {key!r}")


class ReceiptChain:
    """Agent-side writer: each receipt commits to the previous one, so history cannot be
    rewritten without breaking every later signature link."""

    def __init__(self, keypair: KeyPair, head_seq: int = -1, head_id: Optional[str] = None):
        if (head_seq < 0) != (head_id is None):
            raise ValueError("head_seq and head_id must be given together")
        self.keypair = keypair
        self.head_seq = head_seq
        self.head_id = head_id

    def append(
        self,
        action: Mapping[str, Any],
        *,
        decision: Optional[str] = None,
        delegation: Optional[str] = None,
        iat: Optional[int] = None,
    ) -> Statement:
        _validate_action(action)
        fields: Dict[str, Any] = {"seq": self.head_seq + 1, "prev": self.head_id, "action": dict(action)}
        if decision is not None:
            fields["decision"] = decision
        if delegation is not None:
            fields["delegation"] = delegation
        receipt = sign_statement(self.keypair, RECEIPT, fields, iat=iat)
        self.head_seq, self.head_id = receipt["seq"], receipt.id
        return receipt


def parse_receipt(data: Union[Statement, Mapping[str, Any]]) -> Statement:
    receipt = parse_statement(data, RECEIPT)
    seq, prev = receipt.get("seq"), receipt.get("prev")
    if not isinstance(seq, int) or isinstance(seq, bool) or seq < 0:
        raise VerificationError("receipt 'seq' must be a non-negative integer")
    if seq == 0 and prev is not None:
        raise VerificationError("first receipt must have prev = null")
    if seq > 0 and not isinstance(prev, str):
        raise VerificationError("receipt with seq > 0 must reference prev")
    _validate_action(receipt.get("action"))
    return receipt


def verify_chain(
    receipts: Iterable[Union[Statement, Mapping[str, Any]]],
    *,
    agent: Optional[str] = None,
    after: Optional[Statement] = None,
) -> List[Statement]:
    """Verify a contiguous run of receipts. Without `after`, the run must start at seq 0."""
    verified: List[Statement] = []
    previous = after
    for raw in receipts:
        receipt = parse_receipt(raw)
        if agent is None:
            agent = receipt.iss
        if receipt.iss != agent:
            raise VerificationError("receipt chain mixes issuers")
        expected_seq = 0 if previous is None else previous["seq"] + 1
        expected_prev = None if previous is None else previous.id
        if receipt["seq"] != expected_seq or receipt["prev"] != expected_prev:
            raise VerificationError(f"chain break at seq {receipt['seq']} (expected {expected_seq})")
        if previous is not None and receipt.iat < previous.iat:
            raise VerificationError(f"receipt {receipt['seq']} is timestamped before its predecessor")
        verified.append(receipt)
        previous = receipt
    return verified
