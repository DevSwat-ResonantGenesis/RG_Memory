from __future__ import annotations

from typing import Any, Collection, Iterable, Mapping, Optional, Union

from .encoding import b64u_decode, b64u_encode
from .keys import KeyPair, public_key_from_dsid, verify_signature
from .statement import Statement, VerificationError, now_ms, parse_statement, sign_statement

DELEGATION = "dsid/delegation"
REVOCATION = "dsid/revocation"
ROTATION = "dsid/rotation"
_ROTATION_ACCEPT_CONTEXT = b"DSID-P rotation-accept v0.1\x00"


def issue_delegation(
    owner: KeyPair,
    agent_dsid: str,
    scope: Iterable[str],
    *,
    expires_at: int,
    not_before: Optional[int] = None,
    iat: Optional[int] = None,
) -> Statement:
    """Owner (human or org) binds an agent key to a scope and a validity window."""
    public_key_from_dsid(agent_dsid)
    scope = sorted(set(scope))
    if not scope or not all(isinstance(s, str) and s for s in scope):
        raise ValueError("scope must be a non-empty list of strings")
    issued = now_ms() if iat is None else iat
    fields = {"sub": agent_dsid, "scope": scope, "nbf": issued if not_before is None else not_before, "exp": expires_at}
    if fields["exp"] <= fields["nbf"]:
        raise ValueError("delegation expires before it starts")
    return sign_statement(owner, DELEGATION, fields, iat=issued)


def verify_delegation(
    data: Union[Statement, Mapping[str, Any]],
    *,
    agent: Optional[str] = None,
    at: Optional[int] = None,
    revoked: Collection[str] = (),
) -> Statement:
    delegation = parse_statement(data, DELEGATION)
    sub, scope, nbf, exp = (delegation.get(k) for k in ("sub", "scope", "nbf", "exp"))
    if not isinstance(scope, list) or not all(isinstance(s, str) for s in scope):
        raise VerificationError("delegation scope must be a list of strings")
    if not all(isinstance(t, int) and not isinstance(t, bool) for t in (nbf, exp)):
        raise VerificationError("delegation requires integer nbf/exp")
    if agent is not None and sub != agent:
        raise VerificationError("delegation subject does not match agent")
    moment = now_ms() if at is None else at
    if not nbf <= moment < exp:
        raise VerificationError("delegation is not valid at this time")
    if delegation.id in revoked:
        raise VerificationError("delegation has been revoked")
    return delegation


def scope_allows(delegation: Statement, action_name: str) -> bool:
    """Scope entries: exact names, '*' for everything, or 'prefix:*' (e.g. 'tool:*')."""
    for entry in delegation["scope"]:
        if entry == "*" or entry == action_name:
            return True
        if entry.endswith(":*") and action_name.startswith(entry[:-1]):
            return True
    return False


def revoke(issuer: KeyPair, target: Statement, *, reason: str = "", iat: Optional[int] = None) -> Statement:
    if target.iss != issuer.dsid:
        raise ValueError("only the issuer of a statement can revoke it")
    return sign_statement(issuer, REVOCATION, {"target": target.id, "reason": reason}, iat=iat)


def verify_revocation(data: Union[Statement, Mapping[str, Any]], target: Statement) -> Statement:
    revocation = parse_statement(data, REVOCATION)
    if revocation.get("target") != target.id:
        raise VerificationError("revocation does not reference this statement")
    if revocation.iss != target.iss:
        raise VerificationError("revocation not signed by the target's issuer")
    return revocation


def rotate(old: KeyPair, new: KeyPair, *, iat: Optional[int] = None) -> Statement:
    """Signed by the old key and countersigned by the new one, proving control of both."""
    accept = new.sign(_ROTATION_ACCEPT_CONTEXT + old.dsid.encode("utf-8"))
    return sign_statement(old, ROTATION, {"next": new.dsid, "next_sig": b64u_encode(accept)}, iat=iat)


def verify_rotation(data: Union[Statement, Mapping[str, Any]]) -> Statement:
    rotation = parse_statement(data, ROTATION)
    nxt, next_sig = rotation.get("next"), rotation.get("next_sig")
    if not isinstance(nxt, str) or not isinstance(next_sig, str):
        raise VerificationError("rotation requires 'next' and 'next_sig'")
    try:
        signature = b64u_decode(next_sig)
    except ValueError as exc:
        raise VerificationError(str(exc)) from None
    if not verify_signature(nxt, _ROTATION_ACCEPT_CONTEXT + rotation.iss.encode("utf-8"), signature):
        raise VerificationError("new key did not countersign the rotation")
    return rotation
