"""Cheap health probe for a scope.

Reported on stderr at session start, never on the read path. Every check is
bounded: the probe must not turn into the very table scan it is warning about.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from mem_gods.vectors import VECTOR_BYTES

PROBE_CAP = 1000
# Retries a queued extraction gets before it is left alone. Lives here because
# the probe is what reports an abandoned one.
JOB_MAX_ATTEMPTS = 3


def problems(conn: sqlite3.Connection, scope_dir: Path) -> list[str]:
    """Human-readable degradations; an empty list means the scope is healthy."""
    out: list[str] = []

    missing = conn.execute(
        "SELECT COUNT(*) FROM (SELECT 1 FROM fact WHERE vec IS NULL LIMIT ?)",
        (PROBE_CAP,),
    ).fetchone()[0]
    if missing:
        more = "+" if missing >= PROBE_CAP else ""
        out.append(
            f"{missing}{more} facts have no row vector yet "
            "(Stop backfills them; recall falls back to the sidecar meanwhile)"
        )

    # A job stays pending while it has attempts left; one that exhausted them
    # never finishes, so it would otherwise wait silently forever.
    abandoned = conn.execute(
        "SELECT COUNT(*) FROM (SELECT 1 FROM job WHERE kind='extract'"
        " AND done_at IS NULL AND attempts >= ? LIMIT ?)",
        (JOB_MAX_ATTEMPTS, PROBE_CAP),
    ).fetchone()[0]
    if abandoned:
        more = "+" if abandoned >= PROBE_CAP else ""
        out.append(
            f"{abandoned}{more} queued extraction(s) gave up after "
            f"{JOB_MAX_ATTEMPTS} attempts; those episodes stay unread until "
            "the retry window reopens (checked at session start)"
        )

    # Episodes are the raw fuel for extraction. Unread ones are normal after a
    # backlog, but they are invisible everywhere else, so say how many there are
    # instead of letting a stalled pipeline look like an empty memory.
    unread = conn.execute(
        "SELECT COUNT(*) FROM (SELECT 1 FROM episode"
        " WHERE consumed_at IS NULL LIMIT ?)",
        (PROBE_CAP,),
    ).fetchone()[0]
    if unread:
        more = "+" if unread >= PROBE_CAP else ""
        out.append(
            f"{unread}{more} episode(s) are not extracted yet "
            "(SessionStart retries one queued batch; the next Stop picks up the rest)"
        )

    sidecar = Path(scope_dir) / "vectors.bin"
    if sidecar.exists():
        size = sidecar.stat().st_size
        if size % VECTOR_BYTES:
            out.append(
                f"vectors.bin is {size} bytes, not a whole number of "
                f"{VECTOR_BYTES}-byte records"
            )
        else:
            records = size // VECTOR_BYTES
            max_id = conn.execute("SELECT COALESCE(MAX(id), 0) FROM fact").fetchone()[0]
            if missing and records < max_id:
                out.append(
                    f"vectors.bin covers {records} of {max_id} facts; rows past "
                    "that point cannot rank until their row vector is healed"
                )
    return out
