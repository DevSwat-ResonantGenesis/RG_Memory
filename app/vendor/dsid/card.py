"""Binds a DSID to an A2A Agent Card via a capabilities.extensions entry and a JWS card signature."""
from __future__ import annotations

import copy
import json
from typing import Any, Dict, Mapping, Optional

from .encoding import b64u_decode, b64u_encode, canonical_json
from .keys import KeyPair, verify_signature
from .statement import VerificationError

EXTENSION_URI = "https://dsid.dev-swat.com/ext/v0.1"


def dsid_extension(
    dsid: str, *, log_url: Optional[str] = None, delegation: Optional[str] = None, required: bool = False
) -> Dict[str, Any]:
    params: Dict[str, Any] = {"dsid": dsid}
    if log_url:
        params["log"] = log_url
    if delegation:
        params["delegation"] = delegation
    return {
        "uri": EXTENSION_URI,
        "description": "DSID-P verifiable identity, signed action receipts and governance decisions",
        "required": required,
        "params": params,
    }


def attach_extension(card: Mapping[str, Any], extension: Mapping[str, Any]) -> Dict[str, Any]:
    result = copy.deepcopy(dict(card))
    capabilities = result.setdefault("capabilities", {})
    extensions = [e for e in capabilities.get("extensions", []) if e.get("uri") != extension["uri"]]
    extensions.append(dict(extension))
    capabilities["extensions"] = extensions
    return result


def find_extension(card: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
    for extension in card.get("capabilities", {}).get("extensions", []) or []:
        if isinstance(extension, Mapping) and extension.get("uri") == EXTENSION_URI:
            return extension
    return None


def _payload(card: Mapping[str, Any]) -> bytes:
    unsigned = {k: v for k, v in card.items() if k != "signatures"}
    return canonical_json(unsigned)


def sign_card(card: Mapping[str, Any], keypair: KeyPair) -> Dict[str, Any]:
    """Adds an RFC 7515 JWS (EdDSA) over the JCS-canonicalized card, with kid = the agent's DSID."""
    extension = find_extension(card)
    if extension is None or extension.get("params", {}).get("dsid") != keypair.dsid:
        raise ValueError("card must carry a DSID extension for this key before signing")
    protected = b64u_encode(json.dumps({"alg": "EdDSA", "kid": keypair.dsid}, separators=(",", ":")).encode())
    signing_input = (protected + "." + b64u_encode(_payload(card))).encode("ascii")
    signed = copy.deepcopy(dict(card))
    others = [s for s in signed.get("signatures", []) if _kid(s) != keypair.dsid]
    signed["signatures"] = others + [{"protected": protected, "signature": b64u_encode(keypair.sign(signing_input))}]
    return signed


def _kid(signature: Mapping[str, Any]) -> Optional[str]:
    try:
        return json.loads(b64u_decode(signature["protected"])).get("kid")
    except (KeyError, ValueError, TypeError, AttributeError):
        return None


def verify_card(card: Mapping[str, Any]) -> str:
    """Returns the card's DSID if the card is signed by the key its DSID extension names."""
    extension = find_extension(card)
    if extension is None:
        raise VerificationError("card has no DSID extension")
    dsid = extension.get("params", {}).get("dsid")
    payload = b64u_encode(_payload(card))
    for signature in card.get("signatures", []) or []:
        if _kid(signature) != dsid:
            continue
        try:
            header = json.loads(b64u_decode(signature["protected"]))
            raw_signature = b64u_decode(signature["signature"])
        except (KeyError, ValueError, TypeError):
            continue
        if header.get("alg") != "EdDSA":
            continue
        if verify_signature(dsid, (signature["protected"] + "." + payload).encode("ascii"), raw_signature):
            return dsid
    raise VerificationError("no valid signature from the card's DSID")
