"""Vault exclusion and the sensitive-text gate.

Vault is a prohibition, not a feature: nothing with any store_type other than
``memory`` is ever embedded or injected. Secrets are caught at write time,
because a credential that reaches the fact table would be delivered to every
future session in the project.
"""

from __future__ import annotations

import re

# sqac's detect_pii covers personal data, not credentials, so the shapes that
# actually leak — API keys, tokens, private keys — are matched here.
_SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}"),                       # OpenAI-style
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),                          # AWS access key id
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),                # GitHub tokens
    re.compile(r"\bxox[abprs]-[A-Za-z0-9\-]{10,}\b"),             # Slack tokens
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),            # PEM blocks
    re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\."),  # JWT
)


def is_indexable(store_type: str, kind: str) -> bool:
    """Only memory rows are ever embedded. ``kind`` is recorded, not consulted."""
    return store_type == "memory"


REDACTED = "[REDACTED]"


def redact(text: str) -> str:
    """Replace credential shapes with a marker, for text we must still store.

    Raw transcript text is kept for extraction and provenance; a key that
    appeared in a tool result must not sit in the database forever.
    """
    if not text:
        return text
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(REDACTED, text)
    return text


def looks_sensitive(text: str) -> bool:
    """True when text carries a credential or personal data."""
    if not text:
        return False
    if any(pattern.search(text) for pattern in _SECRET_PATTERNS):
        return True
    try:
        from sqac.pii import detect_pii
    except ImportError:  # pragma: no cover
        return False
    return bool(detect_pii(text))
