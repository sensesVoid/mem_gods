"""mem-gods command line: one-shot maintenance over a memory scope.

``mem-gods compact`` brings an older scope up to the current storage shape:
it backfills ``fact.vec`` for rows written before vectors lived on the row.
Vectors are derived from the statements, so it is safe to rerun.
``mem-gods docs`` reports the document index and can run ingestion by hand.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from mem_gods.db import open_db
from mem_gods.docs import ingest
from mem_gods.maintenance import backfill_row_vectors
from mem_gods.scope import resolve_scope


def compact(scope_dir: Path) -> dict:
    """Backfill missing row vectors."""
    scope_dir = Path(scope_dir)
    conn = open_db(scope_dir)
    try:
        backfilled = backfill_row_vectors(conn, limit=None)

        vec_count = conn.execute(
            "SELECT COUNT(*) FROM fact WHERE vec IS NOT NULL"
        ).fetchone()[0]
        return {
            "scope": str(scope_dir),
            "backfilled": backfilled,
            "vectors": vec_count,
        }
    finally:
        conn.close()


def docs_status(scope_dir: Path, do_ingest: bool = False) -> dict:
    """Show the document index, optionally ingesting first."""
    scope_dir = Path(scope_dir)
    conn = open_db(scope_dir)
    try:
        report = None
        if do_ingest:
            report = ingest(
                conn,
                str(scope_dir),
                int(time.time() * 1000),
                budget_s=float("inf"),
            )
        return {
            "scope": str(scope_dir),
            "ingest": report,
            "docs": conn.execute("SELECT COUNT(*) FROM doc").fetchone()[0],
            "chunks": conn.execute("SELECT COUNT(*) FROM doc_chunk").fetchone()[0],
            "links": conn.execute("SELECT COUNT(*) FROM doc_link").fetchone()[0],
            "missing_vectors": conn.execute(
                "SELECT COUNT(*) FROM doc_chunk WHERE vec IS NULL"
            ).fetchone()[0],
        }
    finally:
        conn.close()


def _format_docs_report(report: dict, as_json: bool = False) -> str:
    if as_json:
        return json.dumps(report, sort_keys=True)
    lines: list[str] = []
    if report["ingest"] is not None:
        run = report["ingest"]
        lines.append(f"ingested  : {run['docs']} documents")
        lines.append(f"new chunks: {run['chunks']}")
        lines.append(f"skipped   : {run['skipped']} files")
        lines.append(f"deleted   : {run['deleted']} documents")
    lines.append(f"scope     : {report['scope']}")
    lines.append(f"docs      : {report['docs']}")
    lines.append(f"chunks    : {report['chunks']}")
    lines.append(f"links     : {report['links']}")
    lines.append(f"missing   : {report['missing_vectors']} doc chunks without vectors")
    return "\n".join(lines)


def _print_docs_report(report: dict, as_json: bool = False) -> None:
    print(_format_docs_report(report, as_json), flush=True)


def docs_watch(
    scope_dir: Path,
    interval: float = 2.0,
    iterations: int | None = None,
    as_json: bool = False,
    once: bool = False,
) -> int:
    """Ingest and report on a loop; Ctrl-C exits cleanly.

    ``once`` runs a single cycle and returns, which is what ``--once`` uses.
    """
    if once:
        iterations = 1
    try:
        while iterations is None or iterations > 0:
            _print_docs_report(docs_status(scope_dir, do_ingest=True), as_json)
            if iterations is not None:
                iterations -= 1
                if iterations <= 0:
                    break
            time.sleep(max(0.0, interval))
    except KeyboardInterrupt:
        return 0
    return 0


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
        "compact", help="backfill row vectors (offline ops)"
    )
    p_compact.add_argument(
        "--scope",
        type=Path,
        default=None,
        help="scope directory (default: resolved from the current directory)",
    )

    p_docs = sub.add_parser(
        "docs", help="show document index status, or ingest now"
    )
    p_docs.add_argument(
        "--ingest", action="store_true", help="walk the scope and notes dir now"
    )
    p_docs.add_argument(
        "--watch",
        action="store_true",
        help="ingest and report repeatedly until Ctrl-C",
    )
    p_docs.add_argument(
        "--once",
        action="store_true",
        help="run a single ingest/report cycle and exit (implies --watch)",
    )
    p_docs.add_argument(
        "--interval",
        type=float,
        default=2.0,
        help="seconds between watch cycles (default: 2)",
    )
    p_docs.add_argument(
        "--json", action="store_true", help="emit one JSON object per report"
    )
    p_docs.add_argument(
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
        print(f"vectors   : {report['vectors']} rows carry a vec")
        return 0

    if args.command == "docs":
        scope = args.scope.expanduser() if args.scope else resolve_scope(Path.cwd())
        if args.watch or args.once:
            return docs_watch(
                scope, args.interval, as_json=args.json, once=args.once
            )
        _print_docs_report(docs_status(scope, do_ingest=args.ingest), args.json)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
