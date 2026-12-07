"""Tiered recall.

T0 is static working state rendered at session start. T1 is the per-turn push:
current beliefs reranked by hypervector distance, plus skills the turn asked
for. Both assemble greedily under a token budget, so the packet is bounded by
construction rather than by hoping the store is small.

Skills are demand-injected, never catalogued. A turn gets a skill body only if
it names it (``skill 12``) or matches one of its trigger keys as whole words,
and at most one implicit skill per turn. The whole body is additionally clipped
to a line boundary, so one long procedure cannot crowd out the beliefs the
answer actually needs. Nothing injects a list of every skill: an agent that
needs one references it by id in the task it is doing.
"""

from __future__ import annotations

import datetime as _dt
import json
import re
import sqlite3
from dataclasses import dataclass
from typing import Literal

from mem_gods.vectors import DIMS, VECTOR_BYTES, encode_text, scan_pairs

TIER_BUDGETS = {"T0": 200, "T1": 800}
RERANK_LIMIT = 256
DOC_RERANK_LIMIT = 64
DOC_LINK_DEPTH = 2
DOC_LINK_DOCS = 8
# A trigger-matched skill is a guess about the task; an explicit reference is
# the task saying what it wants, so it gets more room and outranks the rest.
SKILL_BODY_TOKENS = 200
SKILL_ID_TOKENS = 400
SKILL_LIMIT = 1
SKILL_ID_LIMIT = 2
SECTION_ORDER = ("identity", "instruction", "preference", "goal", "decision", "note")

Tier = Literal["T0", "T1", "T2"]


@dataclass(frozen=True)
class Hit:
    """One item offered to the packet."""

    kind: str
    id: int
    text: str
    score: float
    why: str
    tokens: int


def estimate_tokens(text: str) -> int:
    """Cheap, deliberately over-generous: 4 characters per token."""
    return max(1, len(text) // 4)


_SKILL_REF = re.compile(r"\bskills?\s*#?\s*(\d+)\b", re.IGNORECASE)
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_FTS_TOKEN = re.compile(r"[^\W_]{2,}", re.UNICODE)


def _skill_refs(query: str) -> list[int]:
    """Skill ids the turn named outright. This is the id query."""
    return [int(m) for m in _SKILL_REF.findall(query)]


def _words(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def _phrase_in(key: str, query_words: set[str]) -> bool:
    """Whole-word match, so ``release`` does not fire on ``released``.

    Substring matching is what turned a targeted trigger into a skill that
    injected itself on unrelated turns. Every word of the key must be present,
    which also makes a multi-word key more specific than a single one.
    """
    parts = [w for w in _WORD.findall(key.lower()) if len(w) >= 3]
    return bool(parts) and all(part in query_words for part in parts)


def _clip(text: str, max_tokens: int) -> str:
    """Cut on a line boundary so a partial step never reads as a whole one."""
    if estimate_tokens(text) <= max_tokens:
        return text
    limit = max_tokens * 4
    cut = text.rfind("\n", 0, limit)
    if cut < limit // 2:
        cut = text.rfind(" ", 0, limit)
    if cut <= 0:
        cut = limit
    return text[:cut].rstrip() + "\n[truncated]"


def _iso(ms: int) -> str:
    return _dt.datetime.fromtimestamp(ms / 1000, tz=_dt.timezone.utc).strftime("%Y-%m-%d")


def _fill(hits: list[Hit], budget_tokens: int) -> list[Hit]:
    """Greedy in score order, skipping anything that would overflow the budget."""
    out: list[Hit] = []
    used = 0
    for hit in hits:
        if used + hit.tokens <= budget_tokens:
            out.append(hit)
            used += hit.tokens
    return out


def _t0(conn, scope: str, budget_tokens: int) -> list[Hit]:
    rank = {name: i for i, name in enumerate(SECTION_ORDER)}
    rows = conn.execute(
        "SELECT section, key, body, updated_at FROM agent_state WHERE scope=?",
        (scope,),
    ).fetchall()
    rows.sort(key=lambda r: (rank.get(r[0], len(rank)), r[1] or ""))

    hits = []
    for index, (section, key, body, _updated) in enumerate(rows):
        text = body or ""
        why = f"T0:{section}" + (f"/{key}" if key else "")
        hits.append(Hit("agent", index, text, 1.0, why, estimate_tokens(text)))
    return _fill(hits, budget_tokens)


def _fts_query(text: str) -> str:
    """Turn free text into a safe FTS5 OR query; never pass raw syntax."""
    tokens = _FTS_TOKEN.findall(text.lower())
    return " OR ".join(f'"{token}"' for token in tokens)


def _chunks(conn, ids: list[int]):
    if not ids:
        return []
    marks = ",".join("?" * len(ids))
    return conn.execute(
        f"SELECT id, doc_id, text, vec FROM doc_chunk WHERE id IN ({marks})",
        tuple(ids),
    ).fetchall()


def _rank_chunks(rows, query: str, base: float, spread: float, why: str) -> list[Hit]:
    items = [
        (r["id"], bytes(r["vec"]))
        for r in rows
        if r["vec"] is not None and len(r["vec"]) == VECTOR_BYTES
    ]
    if not items:
        return []
    distances = dict(scan_pairs(encode_text(query), items, limit=DOC_RERANK_LIMIT))
    hits = []
    for row in rows:
        distance = distances.get(row["id"])
        if distance is None:
            continue
        text = row["text"]
        hits.append(Hit(
            "doc",
            row["id"],
            text,
            base + spread * (1.0 - distance / DIMS),
            f"{why}={distance}",
            estimate_tokens(text),
        ))
    return hits


def _linked_docs(conn, doc_ids: list[int]) -> list[int]:
    if not doc_ids:
        return []
    marks = ",".join("?" * len(doc_ids))
    rows = conn.execute(
        "SELECT dst_doc_id AS id FROM doc_link WHERE src_doc_id IN (" + marks + ")"
        " UNION SELECT src_doc_id AS id FROM doc_link WHERE dst_doc_id IN (" + marks + ")",
        tuple(doc_ids) * 2,
    ).fetchall()
    return sorted({int(r["id"]) for r in rows})


def _doc_hits(conn, query: str) -> list[Hit]:
    """FTS narrows chunks, vectors rerank them, then links add neighbours."""
    fts = _fts_query(query)
    if not fts:
        return []
    try:
        rows = conn.execute(
            "SELECT rowid FROM doc_chunk_fts WHERE doc_chunk_fts MATCH ? LIMIT ?",
            (fts, DOC_RERANK_LIMIT),
        ).fetchall()
    except sqlite3.OperationalError:
        return []  # a scope the Python writer has not opened yet

    seed_rows = _chunks(conn, [int(r[0]) for r in rows])
    hits = _rank_chunks(seed_rows, query, -0.5, 0.1, "T1:doc")
    seen_chunks = {h.id for h in hits}
    seen_docs = {int(r["doc_id"]) for r in seed_rows}
    frontier = sorted(seen_docs)

    for depth in range(DOC_LINK_DEPTH):
        neighbours = [d for d in _linked_docs(conn, frontier) if d not in seen_docs]
        neighbours = neighbours[:DOC_LINK_DOCS]
        if not neighbours:
            break
        marks = ",".join("?" * len(neighbours))
        linked_rows = conn.execute(
            f"SELECT id, doc_id, text, vec FROM doc_chunk"
            f" WHERE doc_id IN ({marks}) ORDER BY doc_id, ordinal LIMIT ?",
            (*neighbours, DOC_RERANK_LIMIT),
        ).fetchall()
        linked = _rank_chunks(
            linked_rows, query, -0.6 - 0.02 * depth, 0.05, "T1:doc-link"
        )
        for hit in linked:
            if hit.id not in seen_chunks:
                hits.append(hit)
                seen_chunks.add(hit.id)
        seen_docs.update(neighbours)
        frontier = neighbours

    return hits


def _t1(conn, query: str, budget_tokens: int) -> list[Hit]:
    hits: list[Hit] = []

    # Current beliefs only (tx_to IS NULL). Vectors live on the row (fact.vec),
    # so this is O(live) I/O with no full-file read and no sidecar fallback.
    rows = conn.execute(
        "SELECT id, statement, valid_from, vec FROM fact_current"
    ).fetchall()
    qvec = encode_text(query)
    if rows and all(r["vec"] is not None for r in rows):
        items = [(r["id"], bytes(r["vec"])) for r in rows]
        distances = dict(scan_pairs(qvec, items, limit=RERANK_LIMIT))
    else:
        distances = {}

    for row in rows:
        fact_id = row["id"]
        distance = distances.get(fact_id)
        if distance is None:
            continue
        statement = row["statement"]
        hits.append(Hit(
            "fact",
            fact_id,
            statement,
            1.0 - distance / DIMS,
            f"T1:ham={distance} valid_from={_iso(row['valid_from'])}",
            estimate_tokens(statement),
        ))

    # Documents are supporting context, so they rank below every belief.
    hits.extend(_doc_hits(conn, query))

    # 1. Explicit references win: the task named this skill, so send its body.
    requested = list(dict.fromkeys(_skill_refs(query)))[:SKILL_ID_LIMIT]
    for skill_id in requested:
        row = conn.execute(
            "SELECT id, name, body FROM skill WHERE id=? AND retired_at IS NULL",
            (skill_id,),
        ).fetchone()
        if row is None:
            continue
        text = _clip(row["body"] or row["name"], SKILL_ID_TOKENS)
        hits.append(Hit(
            "skill", row["id"], text, 1.05,
            f"T1:skill#{skill_id}", estimate_tokens(text),
        ))

    # 2. At most one implicit skill: the best whole-word trigger match. An
    #    unasked skill stays out of the packet entirely; there is no catalog
    #    to browse, which is the point.
    words = _words(query)
    candidates: list[tuple[int, int, str]] = []
    for row in conn.execute(
        "SELECT id, name, body, trigger_keys FROM skill WHERE retired_at IS NULL"
    ):
        skill_id = row["id"]
        if skill_id in requested:
            continue
        try:
            keys = json.loads(row["trigger_keys"] or "[]")
        except (TypeError, ValueError):
            keys = []  # a malformed row must not break the turn
        body = row["body"] or row["name"]
        best = max(
            (len(str(k)) for k in [*keys, row["name"]] if _phrase_in(str(k), words)),
            default=0,
        )
        if best:
            candidates.append((best, skill_id, body))

    candidates.sort(key=lambda c: (-c[0], c[1]))
    for _length, skill_id, body in candidates[:SKILL_LIMIT]:
        text = _clip(body, SKILL_BODY_TOKENS)
        hits.append(Hit(
            "skill", skill_id, text, 1.0,
            f"T1:trigger={skill_id}", estimate_tokens(text),
        ))

    hits.sort(key=lambda h: (-h.score, h.id))
    return _fill(hits, budget_tokens)


def recall(
    conn,
    scope: str,
    query: str = "",
    budget_tokens: int | None = None,
    tier: Tier = "T1",
) -> list[Hit]:
    """Assemble the packet for one turn. Pure: it writes nothing."""
    if tier == "T0":
        budget = TIER_BUDGETS["T0"] if budget_tokens is None else budget_tokens
        return _t0(conn, scope, budget)

    if tier == "T2":
        raise NotImplementedError("T2 deep search needs the episode index; not built yet")

    if tier != "T1":
        raise ValueError(f"unknown tier {tier!r}")

    budget = TIER_BUDGETS["T1"] if budget_tokens is None else budget_tokens
    cleaned = (query or "").strip()
    if not cleaned:
        # A whitespace prompt must not match everything; it matches nothing.
        return []
    return _t1(conn, cleaned, budget)


def record_delivery(
    conn, turn_id: str, hits: list[Hit], tier: str, created_at: int | None = None
) -> None:
    """Append the audit/tuning rows for what the model actually received."""
    conn.executemany(
        "INSERT INTO delivery"
        " (turn_id, tier, item_kind, item_id, rank, tokens, utility_at_delivery,"
        "  created_at)"
        " VALUES (?,?,?,?,?,?,?,?)",
        [
            (str(turn_id), tier, h.kind, h.id, rank, h.tokens, None, created_at)
            for rank, h in enumerate(hits)
        ],
    )
