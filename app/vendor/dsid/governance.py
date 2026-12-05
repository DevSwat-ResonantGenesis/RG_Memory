from __future__ import annotations

from typing import Any, Collection, Mapping, Optional, Union

from .keys import KeyPair, public_key_from_dsid
from .receipt import action_digest, parse_receipt
from .statement import Statement, VerificationError, now_ms, parse_statement, sign_statement

DECISION = "dsid/decision"
VERDICTS = ("allow", "deny", "escalate")


def issue_decision(
    gate: KeyPair,
    *,
    agent: str,
    action: Mapping[str, Any],
    verdict: str,
    policy: str,
    reason: str = "",
    ttl_ms: int = 60_000,
    iat: Optional[int] = None,
) -> Statement:
    """A policy gate's signed ruling on one exact action by one agent, valid for ttl_ms."""
    if verdict not in VERDICTS:
        raise ValueError(f"verdict must be one of {VERDICTS}")
    public_key_from_dsid(agent)
    issued = now_ms() if iat is None else iat
    fields = {
        "agent": agent,
        "action": action_digest(action),
        "verdict": verdict,
        "policy": policy,
        "reason": reason,
        "exp": issued + ttl_ms,
    }
    return sign_statement(gate, DECISION, fields, iat=issued)


def verify_governed_receipt(
    receipt_data: Union[Statement, Mapping[str, Any]],
    decision_data: Union[Statement, Mapping[str, Any]],
    *,
    trusted_gates: Collection[str],
) -> Statement:
    """Proves a third party can check that an action was approved before it ran:
    the receipt names the decision, and the decision names this agent and this exact action."""
    receipt = parse_receipt(receipt_data)
    decision = parse_statement(decision_data, DECISION)
    if decision.iss not in trusted_gates:
        raise VerificationError("decision issued by an untrusted gate")
    if receipt.get("decision") != decision.id:
        raise VerificationError("receipt does not reference this decision")
    if decision.get("verdict") != "allow":
        raise VerificationError(f"decision verdict is {decision.get('verdict')!r}, not 'allow'")
    if decision.get("agent") != receipt.iss:
        raise VerificationError("decision was issued for a different agent")
    if decision.get("action") != action_digest(receipt["action"]):
        raise VerificationError("decision was issued for a different action")
    exp = decision.get("exp")
    if not isinstance(exp, int) or not decision.iat <= receipt.iat <= exp:
        raise VerificationError("action ran outside the decision's validity window")
    return receipt
