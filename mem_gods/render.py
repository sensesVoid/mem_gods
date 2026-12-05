"""Render the packet for a harness hook.

Every item is fenced as untrusted data, and the result is assembled one whole
item at a time. The harness silently replaces an over-long string with a file
path plus a short preview, so crossing the cap would hand the model a path
instead of memory — worse than sending less.
"""

from __future__ import annotations

from sqac.injection import wrap_untrusted

from mem_gods.recall import Hit

MAX_HOOK_CHARS = 10_000
DEFAULT_BUDGET_CHARS = 9_000


def render_context(hits: list[Hit], budget_chars: int = DEFAULT_BUDGET_CHARS) -> str:
    """Join wrapped items, dropping whole trailing items that would overflow."""
    budget = min(budget_chars, MAX_HOOK_CHARS)
    if not hits or budget <= 0:
        return ""

    blocks: list[str] = []
    used = 0
    for hit in hits:
        block = wrap_untrusted(hit.text)
        cost = len(block) + (1 if blocks else 0)
        if used + cost > budget:
            # Never slice inside an item: a half-fenced instruction is exactly
            # the shape that confuses a model about trust.
            break
        blocks.append(block)
        used += cost

    return "\n".join(blocks)
