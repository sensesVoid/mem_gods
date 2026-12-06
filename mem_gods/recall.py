"""Tiered recall.

T0 is static working state rendered at session start. T1 is the per-turn push:
current beliefs reranked by hypervector distance, plus skills whose trigger keys
the turn matched. Both assemble greedily under a token budget, so the packet is
bounded by construction rather than by hoping the store is small.
"""

from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass
from typing import Literal

from mem_gods.vectors import DIMS, encode_text, scan_pairs

TIER_BUDGETS = {"T0": 200, "T1": 800}
RERANK_LIMIT = 256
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


def _t1(conn, vectors, query: str, budget_tokens: int) -> list[Hit]:
    hits: list[Hit] = []

    # Current beliefs only (tx_to IS NULL). When their vectors are stored in
    # the row (fact.vec), this is O(live) I/O with no full-file read; otherwise
    # fall back to scanning vectors.bin for just the live ids.
    rows = conn.execute(
        "SELECT id, statement, valid_from, vec FROM fact_current"
    ).fetchall()
    qvec = encode_text(query)
    if rows and all(r["vec"] is not None for r in rows):
        items = [(r["id"], bytes(r["vec"])) for r in rows]
        distances = dict(scan_pairs(qvec, items, limit=RERANK_LIMIT))
    elif len(vectors):
        distances = dict(
            vectors.scan_ids(qvec, [r["id"] for r in rows], limit=RERANK_LIMIT)
        )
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

    lowered = query.lower()
    for skill_id, name, body, trigger_keys in conn.execute(
        "SELECT id, name, body, trigger_keys FROM skill WHERE retired_at IS NULL"
    ):
        matched = [
            key for key in json.loads(trigger_keys or "[]")
            if key.lower() in lowered
        ]
        if matched:
            text = body or name
            hits.append(Hit(
                "skill",
                skill_id,
                text,
                1.0,
                f"T1:trigger={matched[0]}",
                estimate_tokens(text),
            ))

    hits.sort(key=lambda h: (-h.score, h.id))
    return _fill(hits, budget_tokens)


def recall(
    conn,
    vectors,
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
    return _t1(conn, vectors, cleaned, budget)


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
