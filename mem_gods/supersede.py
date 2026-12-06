"""Two-clock supersession.

``tx_to`` means we stopped believing something. ``valid_to`` means the world
stopped being that way. An inference may close only the first — it moves our
belief pointer, and one reversible UPDATE undoes it. Only a human closes the
second, because only a human asserts what was actually true.
"""

from __future__ import annotations

import time
from typing import Literal

THETA = 0.75
MAX_SKEW_MS = 5 * 60 * 1000

Source = Literal["inferred", "human"]
Outcome = Literal["superseded", "tension", "corrected"]


def wall_clock_ms() -> int:
    return int(time.time() * 1000)


def now_ms() -> int:
    """The clock callers and tests share."""
    return wall_clock_ms()


def get_fact(conn, fact_id: int) -> dict:
    row = conn.execute("SELECT * FROM fact WHERE id=?", (fact_id,)).fetchone()
    if row is None:
        raise KeyError(f"no fact {fact_id}")
    return dict(row)


def _scope_of(conn, fact_id: int) -> str:
    """Bookkeeping scope for a tension row; the database file is already per-scope."""
    row = conn.execute(
        "SELECT e.scope FROM fact f JOIN episode e ON e.id = f.episode_id WHERE f.id = ?",
        (fact_id,),
    ).fetchone()
    return row[0] if row and row[0] else ""


def _transaction(conn, statements) -> None:
    """Run the statements as one unit, rolling back on any failure.

    A savepoint, not BEGIN IMMEDIATE: a correction can be recorded while the
    caller already holds a transaction (the extractor writes several facts in
    one unit), and BEGIN inside BEGIN is a hard error that would lose the
    correction. Savepoints nest; the outermost owner still commits.
    """
    conn.execute("SAVEPOINT correction")
    try:
        statements()
        conn.execute("RELEASE correction")
    except BaseException:
        conn.execute("ROLLBACK TO correction")
        conn.execute("RELEASE correction")
        raise


def apply_correction(
    conn,
    old_fact_id: int,
    new_fact_id: int,
    source: Source,
    confidence: float,
    theta: float = THETA,
    now_ms: int | None = None,
) -> Outcome:
    """Record that ``new_fact_id`` challenges ``old_fact_id``.

    At or above theta an inference retires the old belief reversibly; below
    theta it only files a tension row for later evidence. A human correction
    also closes the world clock.
    """
    if source not in ("inferred", "human"):
        raise ValueError(f"unknown correction source {source!r}")

    when = wall_clock_ms() if now_ms is None else int(now_ms)

    if when > wall_clock_ms() + MAX_SKEW_MS:
        raise ValueError(
            f"timestamp {when} is ahead of the wall clock by more than "
            f"{MAX_SKEW_MS} ms; refusing to write a future belief"
        )

    old = get_fact(conn, old_fact_id)
    if when < old["tx_from"]:
        raise ValueError(
            f"timestamp {when} precedes tx_from {old['tx_from']}: an older "
            "observation cannot retire a newer belief"
        )
    get_fact(conn, new_fact_id)  # fail early if the challenger does not exist

    if source == "inferred" and confidence < theta:
        scope = _scope_of(conn, old_fact_id)

        def file_tension():
            conn.execute(
                "INSERT INTO tension (scope, fact_a, fact_b, confidence, status, created_at)"
                " VALUES (?,?,?,?,?,?)",
                (scope, old_fact_id, new_fact_id, confidence, "open", when),
            )

        _transaction(conn, file_tension)
        return "tension"

    closing_world = source == "human"

    def retire():
        conn.execute(
            "UPDATE fact SET tx_to=?, superseded_by=? WHERE id=?",
            (when, new_fact_id, old_fact_id),
        )
        if closing_world:
            conn.execute("UPDATE fact SET valid_to=? WHERE id=?", (when, old_fact_id))

    _transaction(conn, retire)
    return "corrected" if closing_world else "superseded"


def reverse(conn, fact_id: int) -> None:
    """Restore belief in a fact retired by an inference."""

    def restore():
        conn.execute(
            "UPDATE fact SET tx_to=NULL, superseded_by=NULL WHERE id=?", (fact_id,)
        )

    _transaction(conn, restore)
