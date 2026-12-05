"""DSID-P reference implementation: verifiable identity, receipts and governance for AI agents."""
from .card import EXTENSION_URI, attach_extension, dsid_extension, find_extension, sign_card, verify_card
from .checkpoint import CHECKPOINT, issue_checkpoint, parse_checkpoint, verify_append_only, verify_inclusion
from .delegation import (
    DELEGATION,
    REVOCATION,
    ROTATION,
    issue_delegation,
    revoke,
    rotate,
    scope_allows,
    verify_delegation,
    verify_revocation,
    verify_rotation,
)
from .encoding import canonical_json
from .governance import DECISION, issue_decision, verify_governed_receipt
from .keys import InvalidDSID, KeyPair, did_key_to_dsid, dsid_from_public_key, dsid_to_did_key, public_key_from_dsid
from .receipt import RECEIPT, ReceiptChain, action_digest, content_digest, make_action, parse_receipt, verify_chain
from .statement import PROTOCOL_VERSION, Statement, VerificationError, parse_statement, sign_statement

__version__ = "0.1.0"

__all__ = [
    "CHECKPOINT", "DECISION", "DELEGATION", "EXTENSION_URI", "PROTOCOL_VERSION", "RECEIPT", "REVOCATION", "ROTATION",
    "InvalidDSID", "KeyPair", "ReceiptChain", "Statement", "VerificationError",
    "action_digest", "attach_extension", "canonical_json", "content_digest", "did_key_to_dsid", "dsid_extension",
    "dsid_from_public_key", "dsid_to_did_key", "find_extension", "issue_checkpoint", "issue_decision",
    "issue_delegation", "make_action", "parse_checkpoint", "parse_receipt", "parse_statement", "public_key_from_dsid",
    "revoke", "rotate", "scope_allows", "sign_card", "sign_statement", "verify_append_only", "verify_card",
    "verify_chain", "verify_delegation", "verify_governed_receipt", "verify_inclusion", "verify_revocation",
    "verify_rotation",
]
