"""Rules for an agent's shared (collective) memory: records with an agent_hash and no user.

Shared memory is read by every user of the agent, so it may hold only general knowledge.
Writes come from internal services only (browser requests are bound to their user by
identity.BindCallerIdentity); this module rejects content that looks personal.
"""
from __future__ import annotations

import re
from typing import Optional

_PERSONAL_PATTERNS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "an email address"),
    (re.compile(r"(?:\+?\d[\s().-]{0,2}){9,}\d"), "a phone or account number"),
    (re.compile(r"\b(?:\d[ -]?){13,19}\b"), "a card number"),
    (re.compile(r"\b(?:sk|pk|rk)_(?:live|test)_\w+|\bghp_\w{20,}|\bAKIA[0-9A-Z]{16}\b|\beyJ[\w-]{10,}\.[\w-]{10,}"), "a key or token"),
    (re.compile(r"(?i)\b(password|passcode|pin|ssn|social security)\b\s*(is|:|=)"), "a credential"),
]


def personal_content_reason(content: str) -> Optional[str]:
    """Why this text can't go into shared memory, or None if it looks general."""
    for pattern, what in _PERSONAL_PATTERNS:
        if pattern.search(content or ""):
            return f"shared agent memory must be general knowledge; it contains {what}"
    return None
