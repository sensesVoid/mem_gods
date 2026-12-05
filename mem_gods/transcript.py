"""Incremental transcript reading.

The hook sees the transcript as a growing JSONL file and remembers how far it
has consumed. Only whole lines are consumed: a half-written final line is left
for the next call, and an undecodable line is skipped rather than aborting the
whole read.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Turn:
    role: str
    text: str
    ts: int


def read_since(path: Path, offset: int) -> tuple[list[Turn], int]:
    """Read whole lines after ``offset``; return them and the new offset."""
    path = Path(path)
    with path.open("rb") as handle:
        handle.seek(offset)
        chunk = handle.read()

    if not chunk:
        return [], offset

    end = chunk.rfind(b"\n")
    if end == -1:
        # Everything available is an unfinished line.
        return [], offset

    complete = chunk[: end + 1]
    new_offset = offset + len(complete)

    turns: list[Turn] = []
    for line in complete.split(b"\n"):
        if not line.strip():
            continue
        try:
            record = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(record, dict):
            continue

        content = record.get("content")
        if not isinstance(content, str):
            continue

        try:
            ts = int(record.get("ts") or 0)
        except (TypeError, ValueError):
            ts = 0

        turns.append(Turn(str(record.get("role") or ""), content, ts))

    return turns, new_offset
