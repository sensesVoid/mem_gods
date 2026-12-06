"""mem-gods command line: one-shot maintenance over a memory scope.

``mem-gods compact`` brings an older scope up to the current storage shape:
it backfills ``fact.vec`` for rows written before vectors lived on the row, then
rebuilds ``vectors.bin`` from those row vectors so the sidecar is consistent for
any legacy reader. Both are derived from the statements, so it is safe to rerun.
"""

from __future__ import annotations

import argparse
import sys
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


def _skill(scope: Path, skill_id: int | None) -> int:
    """The id query, on the command line.

    ``mem-gods skill`` lists what exists so a task can name one; ``mem-gods
    skill 7`` prints the whole body, which is how a turn that got a truncated
    injection reads the rest without loading every skill.
    """
    conn = open_db(Path(scope))
    try:
        if skill_id is None:
            rows = conn.execute(
                "SELECT id, name FROM skill WHERE retired_at IS NULL ORDER BY id"
            ).fetchall()
            if not rows:
                print("mem-gods: no skills stored for this scope")
                return 0
            for row in rows:
                print(f"{row['id']}\t{row['name']}")
            return 0

        row = conn.execute(
            "SELECT id, name, body FROM skill WHERE id=? AND retired_at IS NULL",
            (skill_id,),
        ).fetchone()
        if row is None:
            print(f"mem-gods: no live skill {skill_id}", file=sys.stderr)
            return 1
        print(row["body"] or row["name"])
        return 0
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mem-gods",
        description="memory that arrives through hooks; skills are pulled by id",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_install = sub.add_parser(
        "install", help="write the harness hook entries (safe to rerun)"
    )
    p_install.add_argument(
        "--settings", type=Path, default=None, help="settings.json to edit"
    )
    p_install.add_argument("--dry-run", action="store_true", help="print, do not write")

    sub.add_parser("hook", help="run the hook on stdin (the harness calls this)")

    p_compact = sub.add_parser(
        "compact", help="backfill row vectors and rebuild vectors.bin (offline ops)"
    )
    p_compact.add_argument(
        "--scope",
        type=Path,
        default=None,
        help="scope directory (default: resolved from the current directory)",
    )

    p_skill = sub.add_parser(
        "skill", help="list skill ids, or print one skill's body by id"
    )
    p_skill.add_argument(
        "id",
        nargs="?",
        type=int,
        default=None,
        help="skill id to print (omit to list ids and names)",
    )
    p_skill.add_argument(
        "--scope",
        type=Path,
        default=None,
        help="scope directory (default: resolved from the current directory)",
    )

    args = parser.parse_args(argv)

    if args.command == "hook":
        from mem_gods.hook import main as hook_main

        return hook_main()

    if args.command == "install":
        from mem_gods.install import install

        report = install(args.settings, dry_run=args.dry_run)
        if args.dry_run:
            print(report["settings_json"])
            return 0
        added, updated = report["added"], report["updated"]
        if added:
            state, events = "added to", added
        elif updated:
            state, events = "updated in", updated
        else:
            state, events = "already present in", []
        detail = f" ({', '.join(events)})" if events else ""
        print(f"mem-gods: hooks {state} {report['settings']}{detail}")
        print("mem-gods: ready - start a new session; no other setup to remember")
        return 0

    if args.command == "skill":
        scope = args.scope.expanduser() if args.scope else resolve_scope(Path.cwd())
        return _skill(scope, args.id)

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
