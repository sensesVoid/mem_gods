"""Self-maintenance that the hook runs itself — agents never call anything.

The hypervector on each fact is derived state. Rows written by older versions
lack it, and readers fall back to the sidecar for those rows. This backfills
them a bounded batch at a time, so the fast row-vector path takes over by
itself. A fully migrated scope does no work at all: the partial index on NULL
vectors makes the "anything missing?" probe cheap.
"""

from __future__ import annotations

import sqlite3

from mem_gods.vectors import encode_text

BATCH = 5000


def backfill_row_vectors(conn: sqlite3.Connection, limit: int | None = BATCH) -> int:
    """Store ``vec`` for facts that lack it; return how many rows were filled.

    ``limit=None`` does the whole remaining backlog (the offline ``compact``
    command); the hook uses the default batch so session end stays bounded.
    """
    sql = "SELECT id, statement FROM fact WHERE vec IS NULL ORDER BY id"
    params: tuple[object, ...] = ()
    if limit is not None:
        sql += " LIMIT ?"
        params = (limit,)
    rows = conn.execute(sql, params).fetchall()
    if not rows:
        return 0

    own_tx = not conn.in_transaction
    if own_tx:
        conn.execute("BEGIN IMMEDIATE")
    try:
        for row in rows:
            conn.execute(
                "UPDATE fact SET vec=? WHERE id=?",
                (encode_text(row["statement"]), row["id"]),
            )
        if own_tx:
            conn.execute("COMMIT")
    except BaseException:
        if own_tx:
            conn.execute("ROLLBACK")
        raise
    return len(rows)
