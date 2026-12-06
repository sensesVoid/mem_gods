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
from mem_gods.extract import extract
from mem_gods.guard import looks_sensitive
from mem_gods.health import problems as health_problems
from mem_gods.maintenance import backfill_row_vectors
from mem_gods.recall import recall, record_delivery
from mem_gods.render import render_context
from mem_gods.scope import resolve_scope
from mem_gods.supersede import apply_correction
from mem_gods.transcript import Turn, read_since
from mem_gods.vectors import ENC_VER, VectorStore, encode_text

HANDLED = ("SessionStart", "UserPromptSubmit", "PreCompact", "Stop", "PostToolUse")


def _report_health(conn, scope_dir) -> None:
    """Say on stderr when memory is degraded; stdout carries only context."""
    try:
        issues = health_problems(conn, scope_dir)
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
        conn.execute(
            "INSERT INTO episode (scope, session, created_at, role, kind, raw, enc_ver)"
            " VALUES (?,?,?,?,?,?,?)",
            (scope, session, turn.ts or now, turn.role, "turn", turn.text, ENC_VER),
        )

    if new_offset != offset:
        _save_cursor(conn, path, new_offset, now)
    return len(turns)


def _next_turn_id(conn, session: str) -> str:
    row = conn.execute(
        "SELECT count(DISTINCT turn_id) FROM delivery WHERE turn_id LIKE ?",
        (f"{session}:%",),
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
        print(f"mem_gods: no local extractor ({exc}); queuing instead", file=sys.stderr)
        return None


def _enqueue_extract(conn, scope: str, now: int, reason: str) -> None:
    """Nothing is lost when extraction fails: the work waits in the job table."""
    conn.execute(
        "INSERT INTO job (kind, payload, created_at) VALUES (?,?,?)",
        ("extract", json.dumps({"scope": scope, "reason": reason}), now),
    )


def _extract_new_episodes(conn, scope: str, model, vectors, now: int) -> int:
    """Turn episodes no fact points at into facts. Safe to re-run."""
    rows = conn.execute(
        "SELECT id, role, raw, created_at FROM episode"
        " WHERE scope=?"
        "   AND id NOT IN (SELECT episode_id FROM fact WHERE episode_id IS NOT NULL)"
        " ORDER BY created_at, id",
        (scope,),
    ).fetchall()
    if not rows:
        return 0

    turns = [Turn(row["role"] or "", row["raw"], int(row["created_at"])) for row in rows]
    origin = int(rows[0]["id"])

    written = 0
    for fact in extract(turns, model):
        if looks_sensitive(fact.statement):
            continue
        vec = encode_text(fact.statement)
        cursor = conn.execute(
            "INSERT INTO fact (episode_id, statement, subject, predicate, object,"
            " kind, valid_from, tx_from, enc_ver, vec) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (origin, fact.statement, fact.subject, fact.predicate, fact.object,
             "fact", now, now, ENC_VER, vec),
        )
        fact_id = cursor.lastrowid
        vectors.append(fact_id, vec)
        written += 1
        if fact.contradicts is not None:
            apply_correction(conn, fact.contradicts, fact_id,
                             source="inferred", confidence=fact.confidence)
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
        vectors = VectorStore(scope_dir / "vectors.bin")
        now = int(time.time() * 1000)

        if name == "SessionStart":
            hits = recall(conn, vectors, scope, "", tier="T0")
            _report_health(conn, scope_dir)
            return _context(name, render_context(hits))

        if name == "UserPromptSubmit":
            hits = recall(conn, vectors, scope, event.get("prompt") or "", tier="T1")
            text = render_context(hits)
            session = str(event.get("session_id") or "session")
            record_delivery(conn, _next_turn_id(conn, session), hits, "T1")
            return _context(name, text)

        if name in ("PostToolUse", "PreCompact"):
            _append_episodes(conn, scope, event, now)
            return {}

        if name == "Stop":
            _append_episodes(conn, scope, event, now)
            if model is None:
                _enqueue_extract(conn, scope, now, "no extractor configured")
            else:
                try:
                    _extract_new_episodes(conn, scope, model, vectors, now)
                except Exception as exc:  # noqa: BLE001  extraction must never break the session
                    _enqueue_extract(conn, scope, now, f"extraction failed: {exc}")
            # Older scopes may still have facts without a row vector. Fill a
            # bounded batch here so the fast read path takes over by itself;
            # nobody has to run a migration command.
            with suppress(Exception):  # maintenance must never break the session
                backfill_row_vectors(conn)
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
