"""mem-gods command line: one-shot maintenance over a memory scope.

``mem-gods compact`` brings an older scope up to the current storage shape:
it backfills ``fact.vec`` for rows written before vectors lived on the row, then
rebuilds ``vectors.bin`` from those row vectors so the sidecar is consistent for
any legacy reader. Both are derived from the statements, so it is safe to rerun.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from mem_gods.db import open_db
from mem_gods.maintenance import backfill_row_vectors
from mem_gods.scope import resolve_scope
from mem_gods.vectors import VECTOR_BYTES, VectorStore

_ZERO = bytes(VECTOR_BYTES)


def compact(scope_dir: Path) -> dict:
    """Backfill missing row vectors and rebuild ``vectors.bin`` from them."""
    scope_dir = Path(scope_dir)
    conn = open_db(scope_dir)
    try:
        backfilled = backfill_row_vectors(conn, limit=None)

        rows = conn.execute(
            "SELECT id, vec FROM fact WHERE vec IS NOT NULL ORDER BY id"
        ).fetchall()
        pairs: list[tuple[int, bytes]] = []
        expected = 1
        for row in rows:
            fact_id = int(row["id"])
            while expected < fact_id:  # keep record n aligned with fact.id n
                pairs.append((expected, _ZERO))
                expected += 1
            pairs.append((fact_id, bytes(row["vec"])))
            expected = fact_id + 1

        VectorStore(scope_dir / "vectors.bin").rebuild(pairs)
        return {
            "scope": str(scope_dir),
            "backfilled": backfilled,
            "vectors": len(pairs),
            "sidecar_bytes": (scope_dir / "vectors.bin").stat().st_size,
        }
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mem-gods")
    sub = parser.add_subparsers(dest="command", required=True)

    p_compact = sub.add_parser(
        "compact", help="backfill row vectors and rebuild vectors.bin"
    )
    p_compact.add_argument(
        "--scope",
        type=Path,
        default=None,
        help="scope directory (default: resolved from the current directory)",
    )

    args = parser.parse_args(argv)

    if args.command == "compact":
        scope = args.scope.expanduser() if args.scope else resolve_scope(Path.cwd())
        report = compact(scope)
        print(f"scope     : {report['scope']}")
        print(f"backfilled: {report['backfilled']} facts (vec was missing)")
        print(f"vectors   : {report['vectors']} records in vectors.bin")
        print(f"sidecar   : {report['sidecar_bytes']} bytes")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
