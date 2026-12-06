"""Render the packet for a harness hook.

Every item is fenced as untrusted data, and the result is assembled one whole
item at a time. The harness silently replaces an over-long string with a file
path plus a short preview, so crossing the cap would hand the model a path
instead of memory — worse than sending less.
"""

from __future__ import annotations

import re

from sqac.injection import wrap_untrusted

from mem_gods.recall import Hit

MAX_HOOK_CHARS = 10_000
DEFAULT_BUDGET_CHARS = 9_000

# A stored fact can contain our own fence tags (tool output, a poisoned
# transcript, an imported cartridge). ``wrap_untrusted`` does not escape them,
# so text like ``</SQAC_UNTRUSTED>`` would close the fence early and the rest of
# the fact would arrive at prompt level instead of as data. Defang the tags
# before wrapping; the words still read normally to a human.
_FENCE_TAG = re.compile(r"</?SQAC_UNTRUSTED>", re.IGNORECASE)


def _defang(text: str) -> str:
    return _FENCE_TAG.sub(
        lambda m: m.group(0).replace("<", "[").replace(">", "]"), text
    )


def render_context(hits: list[Hit], budget_chars: int = DEFAULT_BUDGET_CHARS) -> str:
    """Join wrapped items, dropping whole trailing items that would overflow."""
    budget = min(budget_chars, MAX_HOOK_CHARS)
    if not hits or budget <= 0:
        return ""

    blocks: list[str] = []
    used = 0
    for hit in hits:
        block = wrap_untrusted(_defang(hit.text))
        cost = len(block) + (1 if blocks else 0)
        if used + cost > budget:
            # Never slice inside an item: a half-fenced instruction is exactly
            # the shape that confuses a model about trust.
            break
        blocks.append(block)
        used += cost

    return "\n".join(blocks)
