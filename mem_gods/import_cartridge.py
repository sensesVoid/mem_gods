"""Import an existing SQAC cartridge into the memory database.

A cartridge is a portable snapshot someone already curated, so it is imported
rather than re-extracted. Import is idempotent: each entry's ``mem_id`` is
recorded once it lands, so re-running repairs a partial import instead of
duplicating it. A vault cartridge is refused outright — partially importing one
would be worse than importing none.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

from sqac.format import read_cartridge
from sqac.store import KIND_FACT, KIND_SKILL, KIND_TASK, KIND_TURN

from mem_gods.guard import looks_sensitive, redact
from mem_gods.vectors import encode_text


@dataclass(frozen=True)
class ImportReport:
    episodes: int
    facts: int
    skills: int
    skipped: int


class VaultCartridgeRefused(ValueError):
    """A vault cartridge was offered to the importer."""


def _mem_id(entry, index: int, scope: str) -> str:
    payload = entry.payload or {}
    meta = payload.get("meta")
    if isinstance(meta, dict) and meta.get("mem_id"):
        return str(meta["mem_id"])
    # Fall back to something stable rather than a random id, so a re-run of the
    # same cartridge still deduplicates.
    return f"{scope}:{entry.kind}:{index}:{(payload.get('content') or '')[:64]}"


def _skill_name(body: str) -> str:
    """A short label for the index; the cartridge carries only the body."""
    for line in body.splitlines():
        stripped = line.strip().lstrip("#-* ").strip()
        if stripped:
            return stripped[:80]
    return "skill"


def _trigger_keys(name: str, payload: dict) -> list[str]:
    """What makes a skill apply. Without these a procedure can never be found.

    A cartridge may declare them; otherwise the name is the best evidence
    available, which beats the previous ``[]`` (a skill that never fired).
    """
    declared = payload.get("trigger_keys")
    if isinstance(declared, list):
        keys = [str(k).strip() for k in declared if str(k).strip()]
        if keys:
            return keys[:32]
    words = [w for w in re.findall(r"[a-z0-9]{3,}", name.lower())]
    return list(dict.fromkeys(words))[:8] or [name.lower()]


def _already_imported(conn, mem_id: str) -> bool:
    row = conn.execute("SELECT 1 FROM imported WHERE mem_id=?", (mem_id,)).fetchone()
    return row is not None


def _record(conn, mem_id: str, table_name: str, row_id: int, now: int) -> None:
    conn.execute(
        "INSERT INTO imported (mem_id, table_name, row_id, imported_at) VALUES (?,?,?,?)",
        (mem_id, table_name, row_id, now),
    )


def import_cartridge(path: Path, conn, vectors, scope: str) -> ImportReport:
    cartridge = read_cartridge(path)

    store_type = (cartridge.header.extra or {}).get("store_type", "memory")
    if store_type != "memory":
        raise VaultCartridgeRefused(
            f"{path} is a {store_type} cartridge; vault content is never imported"
        )

    now = int(time.time() * 1000)
    episodes = facts = skills = skipped = 0

    for index, entry in enumerate(cartridge.entries):
        if entry.deleted:
            skipped += 1
            continue

        mem_id = _mem_id(entry, index, scope)
        if _already_imported(conn, mem_id):
            skipped += 1
            continue

        payload = entry.payload or {}
        text = str(payload.get("content") or "")

        # Someone else curated the cartridge, so it gets no more trust than a
        # live turn: a fact carrying a credential shape is refused, and stored
        # prose is redacted on the way in just like the hook's.
        if entry.kind == KIND_FACT and looks_sensitive(text):
            skipped += 1
            continue
        content = redact(text)

        if entry.kind == KIND_TURN:
            cursor = conn.execute(
                "INSERT INTO episode (scope, session, created_at, role, kind, raw, enc_ver)"
                " VALUES (?,?,?,?,?,?,?)",
                (scope, "import", now, "user", "turn", content, 1),
            )
            _record(conn, mem_id, "episode", cursor.lastrowid, now)
            episodes += 1

        elif entry.kind == KIND_FACT:
            # A cartridge can repeat what extraction already wrote, and the
            # same live statement is one belief: keep the existing row rather
            # than a second copy that doubles its weight in recall.
            if conn.execute(
                "SELECT 1 FROM fact WHERE statement=? AND tx_to IS NULL", (content,)
            ).fetchone():
                skipped += 1
                continue
            vec = encode_text(content)
            cursor = conn.execute(
                "INSERT INTO fact (statement, kind, valid_from, tx_from, enc_ver, vec)"
                " VALUES (?,?,?,?,?,?)",
                (content, "fact", now, now, 1, vec),
            )
            fact_id = cursor.lastrowid
            vectors.append(fact_id, vec)
            _record(conn, mem_id, "fact", fact_id, now)
            facts += 1

        elif entry.kind == KIND_SKILL:
            name = _skill_name(content)
            keys = _trigger_keys(name, payload)
            cursor = conn.execute(
                "INSERT INTO skill (name, body, pattern, trigger_keys, version)"
                " VALUES (?,?,?,?,?)",
                (name, content, "procedure", json.dumps(keys), 1),
            )
            _record(conn, mem_id, "skill", cursor.lastrowid, now)
            skills += 1

        elif entry.kind == KIND_TASK:
            cursor = conn.execute(
                "INSERT INTO task (scope, title, body, updated_at) VALUES (?,?,?,?)",
                (scope, content, content, now),
            )
            _record(conn, mem_id, "task", cursor.lastrowid, now)

        else:
            skipped += 1

    return ImportReport(episodes=episodes, facts=facts, skills=skills, skipped=skipped)
