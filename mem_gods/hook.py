"""Harness hook entrypoint.

This is the whole point of mem_gods: memory arrives because a hook ran, not
because the model remembered to look. Every event exits 0 — a hook that fails
loudly delivers nothing, and the session loses the memory it was relying on.
"""

from __future__ import annotations

import json
import sys
import time
from contextlib import suppress
from pathlib import Path

from mem_gods.db import UnsupportedStorage, open_db
from mem_gods.docs import ingest
from mem_gods.extract import extract
from mem_gods.guard import looks_sensitive, redact
from mem_gods.health import JOB_MAX_ATTEMPTS
from mem_gods.health import problems as health_problems
from mem_gods.maintenance import backfill_row_vectors, prune_if_due
from mem_gods.recall import recall, record_delivery
from mem_gods.render import render_context
from mem_gods.scope import resolve_scope
from mem_gods.supersede import apply_correction
from mem_gods.transcript import Turn, read_since
from mem_gods.vectors import ENC_VER, encode_text

HANDLED = ("SessionStart", "UserPromptSubmit", "PreCompact", "Stop", "PostToolUse")

# One Stop should not grind through a huge backlog; the next one continues.
EXTRACT_EPISODE_CAP = 8
# Session start is on the critical path: a queued extraction gets this long
# before the rest waits for the next session. A single model call cannot be
# interrupted, so the real worst case is one call plus this budget.
DRAIN_BUDGET_S = 2.0
# Document ingestion shares the SessionStart critical path. One second keeps a
# large notes tree from delaying the first packet; the next session continues.
INGEST_BUDGET_S = 1.0


def _report_health(conn, scope_dir) -> None:
    """Say on stderr when memory is degraded; stdout carries only context."""
    try:
        issues = health_problems(conn)
    except Exception:  # noqa: BLE001  a probe must never break a session
        return
    for issue in issues:
        print(f"mem_gods: memory degraded: {issue}", file=sys.stderr)


def _context(event_name: str, text: str) -> dict:
    if not text:
        return {}
    # additionalContext must be nested here; a top-level key is silently ignored.
    return {
        "hookSpecificOutput": {
            "hookEventName": event_name,
            "additionalContext": text,
        }
    }


def _cursor(conn, path: Path) -> int:
    row = conn.execute("SELECT offset FROM cursor WHERE path=?", (str(path),)).fetchone()
    return int(row[0]) if row else 0


def _save_cursor(conn, path: Path, offset: int, now: int) -> None:
    conn.execute(
        "INSERT INTO cursor (path, offset, updated_at) VALUES (?,?,?)"
        " ON CONFLICT(path) DO UPDATE SET offset=excluded.offset,"
        " updated_at=excluded.updated_at",
        (str(path), offset, now),
    )


def _append_episodes(conn, scope: str, event: dict, now: int) -> int:
    """Consume new transcript turns as immutable episodes. Returns how many."""
    raw_path = event.get("transcript_path")
    if not raw_path:
        return 0

    path = Path(raw_path)
    offset = _cursor(conn, path)
    turns, new_offset = read_since(path, offset)

    session = str(event.get("session_id") or "session")
    for turn in turns:
        # Harnesses disagree about the unit and presence of ``ts`` (seconds,
        # milliseconds, or nothing). An implausible value would sort the turn
        # into the past and retention would delete it on the next prune, so
        # fall back to the event time instead of trusting it.
        created = turn.ts
        if not now - 86_400_000 <= created <= now + 60_000:
            created = now
        conn.execute(
            "INSERT INTO episode (scope, session, created_at, role, kind, raw, enc_ver)"
            " VALUES (?,?,?,?,?,?,?)",
            (scope, session, created, turn.role, "turn", redact(turn.text), ENC_VER),
        )

    if new_offset != offset:
        _save_cursor(conn, path, new_offset, now)
    return len(turns)


def _next_turn_id(conn, session: str) -> str:
    # substr, not LIKE: a session id containing % or _ would make the pattern
    # match other turns and hand two turns the same id.
    prefix = f"{session}:"
    row = conn.execute(
        "SELECT count(DISTINCT turn_id) FROM delivery WHERE substr(turn_id, 1, ?) = ?",
        (len(prefix), prefix),
    ).fetchone()
    return f"{session}:{int(row[0]) + 1}"


def _needle_extractor():
    """An extractor for Stop, or None so the turn lands in the job queue.

    Constructing one costs nothing: the engine loads on the first extraction.
    A broken adapter must not cost the turn either, hence the catch.
    """
    try:
        from mem_gods.needle import NeedleExtractor

        return NeedleExtractor()
    except Exception as exc:  # noqa: BLE001  an unimportable extra is not a session-ending event
        print(f"mem_gods: no local extractor ({exc}); work stays queued", file=sys.stderr)
        return None


def _enqueue_extract(conn, scope: str, now: int, reason: str) -> None:
    """Nothing is lost when extraction fails: the work waits in the job table.

    One pending job is enough. Every Stop would otherwise add a row, and a
    backlog nobody drains is just a slower way to forget.
    """
    pending = conn.execute(
        "SELECT 1 FROM job WHERE kind='extract' AND done_at IS NULL"
        " AND attempts < ?",
        (JOB_MAX_ATTEMPTS,),
    ).fetchone()
    if pending:
        return
    conn.execute(
        "INSERT INTO job (kind, payload, created_at) VALUES (?,?,?)",
        ("extract", json.dumps({"scope": scope, "reason": reason}), now),
    )


def _pending_episodes(conn, scope: str) -> int:
    row = conn.execute(
        "SELECT count(*) FROM episode WHERE scope=? AND consumed_at IS NULL",
        (scope,),
    ).fetchone()
    return int(row[0])


def _extract_new_episodes(
    conn, scope: str, model, now: int, deadline: float | None = None
) -> int:
    """Turn unread episodes into facts, one episode at a time.

    Extracting per episode is what makes ``fact.episode_id`` true provenance:
    a batch call cannot say which turn a fact came from, and stamping them all
    with the first episode made every later episode look unread, so it was
    extracted again on the next Stop and wrote duplicate facts.

    ``consumed_at`` is the real cursor, independent of whether the model found
    anything, so an episode with no durable fact is not re-read forever. The
    cap bounds the work a single Stop does on a backlog. ``deadline`` (a
    ``time.monotonic`` value) stops between episodes, leaving the rest unread
    so whoever called can pick them up later; it never abandons a turn that is
    already half-processed.
    """
    rows = conn.execute(
        "SELECT id, role, raw, created_at FROM episode"
        " WHERE scope=? AND consumed_at IS NULL"
        " ORDER BY created_at, id LIMIT ?",
        (scope, EXTRACT_EPISODE_CAP),
    ).fetchall()
    if not rows:
        return 0

    written = 0
    for row in rows:
        if deadline is not None and time.monotonic() >= deadline:
            break
        episode_id = int(row["id"])
        turn = Turn(row["role"] or "", row["raw"], int(row["created_at"]))
        for fact in extract([turn], model):
            if looks_sensitive(fact.statement):
                continue
            # User and assistant turns often state the same thing, and a
            # re-stated belief is the same belief: keep one live copy.
            if conn.execute(
                "SELECT 1 FROM fact WHERE statement=? AND tx_to IS NULL",
                (fact.statement,),
            ).fetchone():
                continue
            vec = encode_text(fact.statement)
            cursor = conn.execute(
                "INSERT INTO fact (episode_id, statement, subject, predicate, object,"
                " kind, valid_from, tx_from, enc_ver, vec) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (episode_id, fact.statement, fact.subject, fact.predicate, fact.object,
                 "fact", now, now, ENC_VER, vec),
            )
            fact_id = cursor.lastrowid
            # vec is stored on the row (fact.vec); scopes that predate fact.vec
            # heal via backfill on Stop.
            written += 1
            if fact.contradicts is not None:
                apply_correction(conn, fact.contradicts, fact_id,
                                 source="inferred", confidence=fact.confidence)
        conn.execute(
            "UPDATE episode SET consumed_at=? WHERE id=?", (now, episode_id)
        )
    return written


def _pending_extract_job(conn):
    return conn.execute(
        "SELECT id, attempts FROM job WHERE kind='extract' AND done_at IS NULL"
        " AND attempts < ? ORDER BY created_at, id LIMIT 1",
        (JOB_MAX_ATTEMPTS,),
    ).fetchone()


REVIVE_COOLDOWN_MS = 6 * 60 * 60 * 1000


def _mark_revive_window(conn, job_id: int, now: int) -> None:
    conn.execute(
        "INSERT INTO meta (key, value) VALUES (?,?)"
        " ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (f"extract.revive:{job_id}", str(now)),
    )


def _revive_abandoned_job(conn, now: int):
    """Requeue the oldest exhausted job, at most once per cooldown.

    Without this an abandoned job is a dead end: the health probe says the
    episodes stay unread, but nothing ever retries them. Reviving it lets a
    transient breakage heal on its own, while the cooldown keeps a permanently
    broken extractor to one failing model call every six hours instead of one
    on every session start.
    """
    row = conn.execute(
        "SELECT id FROM job WHERE kind='extract' AND done_at IS NULL"
        " AND attempts >= ? ORDER BY created_at, id LIMIT 1",
        (JOB_MAX_ATTEMPTS,),
    ).fetchone()
    if row is None:
        return None

    key = f"extract.revive:{row['id']}"
    last = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    if last is not None:
        with suppress(ValueError):
            if now - int(last[0]) < REVIVE_COOLDOWN_MS:
                return None

    conn.execute("UPDATE job SET attempts=0 WHERE id=?", (row["id"],))
    _mark_revive_window(conn, row["id"], now)
    return {"id": row["id"], "attempts": 0}


def _drain_extract_jobs(conn, scope: str, now: int, model=None) -> int:
    """Retry one queued extraction. Runs on ``SessionStart``. An exhausted job
    is revived on a cooldown, so a fixed extractor picks the work back up.

    A failed Stop is followed by a new session, so ``SessionStart`` is the one
    event that is guaranteed to come around again: it is where queued work is
    picked up without asking anyone to run a command. It costs a single
    indexed lookup when the queue is empty, and one batch capped by both
    ``EXTRACT_EPISODE_CAP`` and ``DRAIN_BUDGET_S`` when it is not, so a slow
    model delays one session instead of every one. Whatever is left stays
    queued for the next session. Failures are counted so a permanently broken
    extractor is abandoned instead of retried forever. This must never raise
    into the session.
    """
    job = _pending_extract_job(conn)
    if job is None:
        job = _revive_abandoned_job(conn, now)
        if job is None:
            return 0

    if model is None:
        model = _needle_extractor()
        if model is None:
            return 0  # still no way to extract; the job waits, untouched

    deadline = time.monotonic() + DRAIN_BUDGET_S
    try:
        written = _extract_new_episodes(conn, scope, model, now, deadline)
    except Exception as exc:  # noqa: BLE001  a retry must never break session start
        attempts = int(job["attempts"]) + 1
        # done_at stays NULL on failure: that is what distinguishes a job that
        # gave up (attempts exhausted) from one that finished.
        conn.execute(
            "UPDATE job SET attempts=? WHERE id=?", (attempts, job["id"])
        )
        if attempts >= JOB_MAX_ATTEMPTS:
            # Anchor the retry window at the moment it gave up, not at the
            # first session that notices: otherwise the very next session
            # revives it immediately and the cooldown means nothing.
            _mark_revive_window(conn, job["id"], now)
        verdict = "abandoned" if attempts >= JOB_MAX_ATTEMPTS else "will retry"
        print(
            f"mem_gods: queued extraction failed ({exc}); attempt {attempts}"
            f" of {JOB_MAX_ATTEMPTS}, {verdict}",
            file=sys.stderr,
        )
        return 0

    # Time ran out (or the batch cap left a backlog): that is progress, not
    # failure, so the job stays open without spending an attempt.
    if _pending_episodes(conn, scope):
        return written
    conn.execute(
        "UPDATE job SET attempts=attempts+1, done_at=? WHERE id=?",
        (now, job["id"]),
    )
    return written


def handle(event: dict, model=None) -> dict:
    """Dispatch one hook event. Unknown events are a silent no-op."""
    name = event.get("hook_event_name")
    if name not in HANDLED:
        return {}

    cwd = Path(event.get("cwd") or Path.cwd())
    scope_dir = resolve_scope(cwd)
    scope = str(scope_dir)

    conn = open_db(scope_dir)
    try:
        now = int(time.time() * 1000)

        if name == "SessionStart":
            hits = recall(conn, scope, "", tier="T0")
            _report_health(conn, scope_dir)
            # Documents are refreshed before the next turn's T1 recall. Bounded
            # and swallowed: a broken file must not cost the session.
            with suppress(Exception):
                ingest(conn, scope, now, budget_s=INGEST_BUDGET_S)
            # Pick up work a previous Stop could not finish. Bounded and
            # swallowed: the packet above is already correct without it.
            with suppress(Exception):
                _drain_extract_jobs(conn, scope, now, model)
            return _context(name, render_context(hits))

        if name == "UserPromptSubmit":
            hits = recall(conn, scope, event.get("prompt") or "", tier="T1")
            text = render_context(hits)
            session = str(event.get("session_id") or "session")
            record_delivery(conn, _next_turn_id(conn, session), hits, "T1", now)
            return _context(name, text)

        if name in ("PostToolUse", "PreCompact"):
            _append_episodes(conn, scope, event, now)
            return {}

        if name == "Stop":
            _append_episodes(conn, scope, event, now)
            if model is None:
                if _pending_episodes(conn, scope):
                    _enqueue_extract(conn, scope, now, "no extractor configured")
            else:
                try:
                    _extract_new_episodes(conn, scope, model, now)
                except Exception as exc:  # noqa: BLE001  extraction must never break the session
                    _enqueue_extract(conn, scope, now, f"extraction failed: {exc}")
            # Older scopes may still have facts without a row vector. Fill a
            # bounded batch here so the fast read path takes over by itself;
            # nobody has to run a migration command.
            with suppress(Exception):  # maintenance must never break the session
                backfill_row_vectors(conn)
                prune_if_due(conn, now)
            return {}
    finally:
        conn.close()

    return {}


def main() -> int:
    try:
        raw = sys.stdin.read()
        event = json.loads(raw) if raw.strip() else {}
    except (json.JSONDecodeError, OSError):
        return 0

    # Only Stop extracts; building the extractor for other events would load
    # an engine the read path never uses.
    model = _needle_extractor() if event.get("hook_event_name") == "Stop" else None

    try:
        out = handle(event, model=model)
    except UnsupportedStorage as exc:
        # Exit 0 regardless, but say why on stderr: a scope that cannot host WAL
        # must not look like "there is simply no memory here".
        print(f"mem_gods: {exc}", file=sys.stderr)
        return 0
    except Exception as exc:  # noqa: BLE001  a hook must never break the session
        print(f"mem_gods: hook failed: {exc}", file=sys.stderr)
        return 0

    if out:
        sys.stdout.write(json.dumps(out))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
