from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Union

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from .encoding import b58decode, b58encode, b64u_decode, b64u_encode

DSID_SCHEME = "dsid:"
DID_KEY_SCHEME = "did:key:"
_ED25519_MULTICODEC = b"\xed\x01"


class InvalidDSID(ValueError):
    pass


def dsid_from_public_key(public_key: bytes) -> str:
    if len(public_key) != 32:
        raise InvalidDSID("Ed25519 public keys are 32 bytes")
    return DSID_SCHEME + "z" + b58encode(_ED25519_MULTICODEC + public_key)


def public_key_from_dsid(dsid: str) -> bytes:
    if not isinstance(dsid, str) or not dsid.startswith(DSID_SCHEME + "z"):
        raise InvalidDSID(f"not a DSID: {dsid!r}")
    try:
        raw = b58decode(dsid[len(DSID_SCHEME) + 1 :])
    except ValueError as exc:
        raise InvalidDSID(str(exc)) from None
    if raw[:2] != _ED25519_MULTICODEC or len(raw) != 34:
        raise InvalidDSID("DSID does not encode an Ed25519 public key")
    return raw[2:]


def dsid_to_did_key(dsid: str) -> str:
    public_key_from_dsid(dsid)
    return DID_KEY_SCHEME + dsid[len(DSID_SCHEME) :]


def did_key_to_dsid(did: str) -> str:
    if not did.startswith(DID_KEY_SCHEME):
        raise InvalidDSID(f"not a did:key: {did!r}")
    dsid = DSID_SCHEME + did[len(DID_KEY_SCHEME) :]
    public_key_from_dsid(dsid)
    return dsid


def verify_signature(dsid: str, message: bytes, signature: bytes) -> bool:
    try:
        Ed25519PublicKey.from_public_bytes(public_key_from_dsid(dsid)).verify(signature, message)
        return True
    except (InvalidSignature, InvalidDSID, ValueError):
        return False


class KeyPair:
    def __init__(self, private_key: Ed25519PrivateKey):
        self._private_key = private_key
        self.public_bytes = private_key.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        self.dsid = dsid_from_public_key(self.public_bytes)

    @classmethod
    def generate(cls) -> "KeyPair":
        return cls(Ed25519PrivateKey.generate())

    @classmethod
    def from_seed(cls, seed: bytes) -> "KeyPair":
        if len(seed) != 32:
            raise ValueError("Ed25519 seeds are 32 bytes")
        return cls(Ed25519PrivateKey.from_private_bytes(seed))

    def seed(self) -> bytes:
        return self._private_key.private_bytes(
            serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption()
        )

    def sign(self, message: bytes) -> bytes:
        return self._private_key.sign(message)

    def save(self, path: Union[str, Path]) -> None:
        payload = json.dumps({"dsid": self.dsid, "seed": b64u_encode(self.seed())}, indent=2)
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as handle:
            handle.write(payload)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "KeyPair":
        data = json.loads(Path(path).read_text())
        keypair = cls.from_seed(b64u_decode(data["seed"]))
        if data.get("dsid") not in (None, keypair.dsid):
            raise InvalidDSID("key file DSID does not match its seed")
        return keypair

    def __repr__(self) -> str:
        return f"KeyPair({self.dsid})"
