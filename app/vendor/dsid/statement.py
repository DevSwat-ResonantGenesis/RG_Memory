from __future__ import annotations

import time
from typing import Any, Dict, Mapping, Optional, Union

from .encoding import b64u_decode, b64u_encode, canonical_json, sha256_hex
from .keys import InvalidDSID, KeyPair, public_key_from_dsid, verify_signature

PROTOCOL_VERSION = "dsid-p/0.1"
# Domain separation: a DSID-P signature can never be replayed as a signature in another protocol.
SIGNING_CONTEXT = b"DSID-P statement v0.1\x00"
RESERVED_FIELDS = frozenset({"v", "typ", "iss", "iat"})


class VerificationError(ValueError):
    pass


def now_ms() -> int:
    return int(time.time() * 1000)


class Statement:
    """A signed DSID-P statement: {"body": {...}, "sig": base64url(Ed25519)}."""

    __slots__ = ("body", "sig")

    def __init__(self, body: Dict[str, Any], sig: str):
        self.body = body
        self.sig = sig

    @property
    def typ(self) -> str:
        return self.body["typ"]

    @property
    def iss(self) -> str:
        return self.body["iss"]

    @property
    def iat(self) -> int:
        return self.body["iat"]

    def __getitem__(self, key: str) -> Any:
        return self.body[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.body.get(key, default)

    def to_dict(self) -> Dict[str, Any]:
        return {"body": self.body, "sig": self.sig}

    def to_bytes(self) -> bytes:
        return canonical_json(self.to_dict())

    @property
    def id(self) -> str:
        return "sha256:" + sha256_hex(self.to_bytes())

    def __repr__(self) -> str:
        return f"Statement({self.typ} by {self.iss[:20]}…)"


def signing_input(body: Mapping[str, Any]) -> bytes:
    return SIGNING_CONTEXT + canonical_json(dict(body))


def sign_statement(
    keypair: KeyPair, typ: str, fields: Optional[Mapping[str, Any]] = None, *, iat: Optional[int] = None
) -> Statement:
    fields = dict(fields or {})
    clash = RESERVED_FIELDS.intersection(fields)
    if clash:
        raise ValueError(f"reserved statement fields: {sorted(clash)}")
    body = {"v": PROTOCOL_VERSION, "typ": typ, "iss": keypair.dsid, "iat": now_ms() if iat is None else iat}
    body.update(fields)
    signature = keypair.sign(signing_input(body))
    return Statement(body, b64u_encode(signature))


def parse_statement(data: Union[Statement, Mapping[str, Any]], expected_typ: Optional[str] = None) -> Statement:
    """Validate shape and signature; return the Statement. Raises VerificationError."""
    if isinstance(data, Statement):
        data = data.to_dict()
    if not isinstance(data, Mapping) or set(data) != {"body", "sig"}:
        raise VerificationError("statement must be an object with exactly 'body' and 'sig'")
    body, sig = data["body"], data["sig"]
    if not isinstance(body, Mapping) or not isinstance(sig, str):
        raise VerificationError("malformed statement")
    if body.get("v") != PROTOCOL_VERSION:
        raise VerificationError(f"unsupported protocol version {body.get('v')!r}")
    if not isinstance(body.get("typ"), str) or not isinstance(body.get("iat"), int) or isinstance(body.get("iat"), bool):
        raise VerificationError("statement requires string 'typ' and integer 'iat'")
    if expected_typ is not None and body["typ"] != expected_typ:
        raise VerificationError(f"expected {expected_typ!r}, got {body['typ']!r}")
    try:
        public_key_from_dsid(body.get("iss"))
        signature = b64u_decode(sig)
        message = signing_input(body)
    except (InvalidDSID, ValueError) as exc:
        raise VerificationError(str(exc)) from None
    if not verify_signature(body["iss"], message, signature):
        raise VerificationError("bad signature")
    return Statement(dict(body), sig)
