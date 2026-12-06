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

# One event can point at any file. Cap the bytes read so a huge (or endless)
# transcript cannot exhaust memory inside a hook.
MAX_CHUNK_BYTES = 4 * 1024 * 1024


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
        chunk = handle.read(MAX_CHUNK_BYTES)

    if not chunk:
        return [], offset

    end = chunk.rfind(b"\n")
    if end == -1:
        if len(chunk) == MAX_CHUNK_BYTES:
            # One line larger than the cap: step past it instead of re-reading
            # the same bytes on every event forever.
            return [], offset + len(chunk)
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
