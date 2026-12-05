from __future__ import annotations

from typing import Any, Collection, Mapping, Optional, Sequence, Union

from . import merkle
from .keys import KeyPair
from .statement import Statement, VerificationError, parse_statement, sign_statement

CHECKPOINT = "dsid/checkpoint"


def issue_checkpoint(log: KeyPair, *, epoch: int, size: int, root_hash: bytes, iat: Optional[int] = None) -> Statement:
    """A log's signed commitment to its first `size` entries at the end of an epoch."""
    return sign_statement(log, CHECKPOINT, {"epoch": epoch, "size": size, "root": root_hash.hex()}, iat=iat)


def parse_checkpoint(
    data: Union[Statement, Mapping[str, Any]], *, trusted_logs: Optional[Collection[str]] = None
) -> Statement:
    checkpoint = parse_statement(data, CHECKPOINT)
    if trusted_logs is not None and checkpoint.iss not in trusted_logs:
        raise VerificationError("checkpoint signed by an untrusted log")
    for key in ("epoch", "size"):
        value = checkpoint.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise VerificationError(f"checkpoint {key!r} must be a non-negative integer")
    root_hex = checkpoint.get("root")
    if not isinstance(root_hex, str) or len(root_hex) != 64:
        raise VerificationError("checkpoint root must be 32 bytes of hex")
    try:
        bytes.fromhex(root_hex)
    except ValueError:
        raise VerificationError("checkpoint root is not hex") from None
    return checkpoint


def verify_inclusion(
    statement: Statement,
    *,
    index: int,
    proof_hex: Sequence[str],
    checkpoint: Union[Statement, Mapping[str, Any]],
    trusted_logs: Collection[str],
) -> Statement:
    """Check that `statement` is entry `index` of the log committed to by `checkpoint`."""
    cp = parse_checkpoint(checkpoint, trusted_logs=trusted_logs)
    try:
        proof = [bytes.fromhex(p) for p in proof_hex]
    except ValueError:
        raise VerificationError("inclusion proof is not hex") from None
    leaf = merkle.leaf_hash(statement.to_bytes())
    if not merkle.verify_inclusion(leaf, index, cp["size"], proof, bytes.fromhex(cp["root"])):
        raise VerificationError("statement is not included in the checkpointed log")
    return cp


def verify_append_only(
    older: Union[Statement, Mapping[str, Any]],
    newer: Union[Statement, Mapping[str, Any]],
    *,
    proof_hex: Sequence[str],
    trusted_logs: Collection[str],
) -> None:
    """Detects a log that rewrote history between two checkpoints it signed."""
    a = parse_checkpoint(older, trusted_logs=trusted_logs)
    b = parse_checkpoint(newer, trusted_logs=trusted_logs)
    if a.iss != b.iss:
        raise VerificationError("checkpoints come from different logs")
    if a["size"] == 0:
        return
    try:
        proof = [bytes.fromhex(p) for p in proof_hex]
    except ValueError:
        raise VerificationError("consistency proof is not hex") from None
    if not merkle.verify_consistency(a["size"], b["size"], bytes.fromhex(a["root"]), bytes.fromhex(b["root"]), proof):
        raise VerificationError("log is not append-only between these checkpoints")
