"""Ingest markdown and plain-text documents into the doc tables.

Ingestion is best-effort and time-bounded: SessionStart calls it, so a broken
file, a huge tree, or a slow disk must never delay the session's first packet.
Chunks are small (about 400 tokens) and carry the same 128-byte hypervector as
facts; links are derived from ``[[wikilinks]]`` and markdown links.
"""

from __future__ import annotations

import hashlib
import os
import re
import time
from pathlib import Path

from mem_gods.recall import estimate_tokens
from mem_gods.vectors import encode_text

CHUNK_TOKENS = 400
MAX_FILE_BYTES = 1_000_000
TEXT_SUFFIXES = {".md", ".markdown", ".txt"}
IGNORE_DIRS = {
    ".git",
    ".venv",
    ".superpowers",
    ".freebuff",
    ".pytest_cache",
    "__pycache__",
    "bench_hybrid_work",
    "build",
    "dist",
    "eval_drift_work",
    "node_modules",
    "target",
    "venv",
}

_WIKILINK = re.compile(r"\[\[([^\]|#]+)(?:[|#][^\]]*)?\]\]")
_MDLINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
_REF_DEF = re.compile(r"^[ \t]{0,3}\[([^\]]+)\]:[ \t]*(.*)$", re.MULTILINE)
_REF_TARGET = re.compile(r"^(?:<([^>\n]+)>|(\S+))")
_REF_DEF_LINE = re.compile(r"^[ \t]{0,3}\[[^\]]+\]:[^\n]*$", re.MULTILINE)
_REF_FULL = re.compile(r"(?<!!)\[([^\]]*)\]\[([^\]]*)\]")
_REF_SHORTCUT = re.compile(r"(?<!!)(?<!\[)\[([^\]\[]+)\](?![\[(])")
_HEADING = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)


def _pack(parts: list[str], sep: str, max_tokens: int) -> list[str]:
    out: list[str] = []
    current: list[str] = []
    for part in parts:
        candidate = sep.join([*current, part])
        if current and estimate_tokens(candidate) > max_tokens:
            out.append(sep.join(current))
            current = [part]
        else:
            current.append(part)
    if current:
        out.append(sep.join(current))
    return out


def _split_long(block: str, max_tokens: int) -> list[str]:
    """Break one oversized paragraph on lines, then words."""
    pieces: list[str] = []
    for line in block.splitlines() or [block]:
        if estimate_tokens(line) <= max_tokens:
            pieces.append(line)
        else:
            pieces.extend(_pack(line.split(), " ", max_tokens))
    return _pack(pieces, "\n", max_tokens)


def chunk_text(text: str, max_tokens: int = CHUNK_TOKENS) -> list[str]:
    """Split text on blank lines, keeping every chunk under ``max_tokens``."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    pieces: list[str] = []
    for block in blocks:
        pieces.extend(_split_long(block, max_tokens))

    chunks: list[str] = []
    current: list[str] = []
    for piece in pieces:
        candidate = "\n\n".join([*current, piece])
        if current and estimate_tokens(candidate) > max_tokens:
            chunks.append("\n\n".join(current))
            current = [piece]
        else:
            current.append(piece)
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def _label(text: str) -> str:
    return " ".join(text.split()).lower()


def _first_target(rest: str) -> str:
    rest = rest.strip()
    if not rest:
        return ""
    match = _REF_TARGET.match(rest)
    return (match.group(1) or match.group(2) or "") if match else ""


def _reference_definitions(text: str) -> dict[str, str]:
    refs: dict[str, str] = {}
    for match in _REF_DEF.finditer(text):
        target = _first_target(match.group(2))
        if not target and text.startswith("\n", match.end()):
            line = text[match.end() + 1 :].split("\n", 1)[0].strip()
            if line and not re.match(r"^\[[^\]]+\]:", line):
                target = _first_target(line)
        if target:
            refs.setdefault(_label(match.group(1)), target)
    return refs


def extract_links(text: str) -> list[str]:
    """Return unique local link targets from wikilinks and markdown links."""
    # Wikilinks may name a title with no extension; markdown links must point
    # at a text file, otherwise every asset reference would become an edge.
    found = [(m.group(1).strip(), False) for m in _WIKILINK.finditer(text)]
    found += [(m.group(1).strip(), True) for m in _MDLINK.finditer(text)]

    # Reference definitions are document-scoped, so resolve usages only after
    # collecting the label -> target map.
    refs = _reference_definitions(text)
    for match in _REF_FULL.finditer(text):
        target = refs.get(_label(match.group(2) or match.group(1)))
        if target:
            found.append((target, True))
    without_defs = _REF_DEF_LINE.sub("", text)
    for match in _REF_SHORTCUT.finditer(without_defs):
        target = refs.get(_label(match.group(1)))
        if target:
            found.append((target, True))

    out: list[str] = []
    for target, needs_suffix in found:
        target = target.strip("<>")
        target = target.split("#", 1)[0].strip()
        if not target or target.startswith(("http://", "https://", "mailto:")):
            continue
        if needs_suffix and Path(target).suffix.lower() not in TEXT_SUFFIXES:
            continue
        if target not in out:
            out.append(target)
    return out


def _title(text: str, path: Path) -> str:
    match = _HEADING.search(text)
    return match.group(1).strip() if match else path.stem


def _iter_files(root: Path):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in IGNORE_DIRS]
        for name in filenames:
            path = Path(dirpath) / name
            if path.is_symlink() or path.suffix.lower() not in TEXT_SUFFIXES:
                continue
            if name.startswith("memory.db"):
                continue
            yield path


def _roots(scope: Path, roots: list[Path] | None) -> list[Path]:
    if roots is not None:
        return [Path(r) for r in roots]
    out = [scope]
    notes = os.environ.get("MEM_GODS_NOTES_DIR")
    if notes:
        notes_path = Path(os.path.expanduser(notes))
        if notes_path.exists():
            out.append(notes_path)
    return out


def _is_under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


def _doc_id(conn, scope: str, path: str) -> int | None:
    row = conn.execute(
        "SELECT id FROM doc WHERE scope=? AND path=?", (scope, path)
    ).fetchone()
    return int(row[0]) if row else None


def _upsert_doc(
    conn, scope: str, path: str, title: str, stat, digest: str, now: int
) -> int:
    conn.execute(
        "INSERT INTO doc"
        " (scope, path, title, mtime_ns, size_bytes, content_hash, updated_at)"
        " VALUES (?,?,?,?,?,?,?)"
        " ON CONFLICT(scope, path) DO UPDATE SET"
        "  title=excluded.title, mtime_ns=excluded.mtime_ns,"
        "  size_bytes=excluded.size_bytes, content_hash=excluded.content_hash,"
        "  updated_at=excluded.updated_at",
        (scope, path, title, stat.st_mtime_ns, stat.st_size, digest, now),
    )
    doc_id = _doc_id(conn, scope, path)
    assert doc_id is not None
    return doc_id


def _link_maps(conn, scope: str):
    by_path: dict[str, list[int]] = {}
    by_title: dict[str, list[int]] = {}
    by_stem: dict[str, list[int]] = {}
    for row in conn.execute("SELECT id, path, title FROM doc WHERE scope=?", (scope,)):
        path = str(row["path"])
        by_path.setdefault(path, []).append(row["id"])
        by_title.setdefault((row["title"] or "").lower(), []).append(row["id"])
        by_stem.setdefault(Path(path).stem.lower(), []).append(row["id"])
    return by_path, by_title, by_stem


def _one(ids: list[int] | None) -> int | None:
    return ids[0] if ids and len(ids) == 1 else None


def _resolve_target(target: str, src_path: Path, maps):
    by_path, by_title, by_stem = maps
    target_path = Path(target)
    if target_path.is_absolute():
        resolved = target_path
    else:
        resolved = src_path.parent / target_path
    try:
        resolved = resolved.resolve()
    except OSError:
        pass
    found = _one(by_path.get(str(resolved)))
    if found is not None:
        return found
    if target_path.suffix.lower() in TEXT_SUFFIXES:
        return _one(by_stem.get(target_path.stem.lower()))
    return _one(by_title.get(target.lower())) or _one(by_stem.get(target.lower()))


def _rebuild_links(conn, scope: str, maps) -> int:
    """Rebuild every edge from the link-bearing chunks currently stored.

    This is what completes an edge when a target file appears later: the
    source did not change, so a changed-file pass would never see it.
    """
    rows = conn.execute(
        "SELECT c.doc_id, d.path, c.text FROM doc_chunk c"
        " JOIN doc d ON d.id = c.doc_id"
        " WHERE d.scope=? AND (c.text LIKE '%[[%' OR c.text LIKE '%](%'"
        " OR c.text LIKE '%][%' OR c.text LIKE '%]:%')"
        " ORDER BY c.doc_id, c.ordinal",
        (scope,),
    ).fetchall()
    by_doc: dict[int, tuple[str, list[str]]] = {}
    for row in rows:
        doc_id = int(row["doc_id"])
        path, texts = by_doc.setdefault(doc_id, (row["path"], []))
        texts.append(row["text"])

    conn.execute(
        "DELETE FROM doc_link WHERE src_doc_id IN (SELECT id FROM doc WHERE scope=?)",
        (scope,),
    )
    links = 0
    for src_id, (path, texts) in by_doc.items():
        for target in extract_links("\n".join(texts)):
            dst_id = _resolve_target(target, Path(path), maps)
            if dst_id is None or dst_id == src_id:
                continue
            cursor = conn.execute(
                "INSERT OR IGNORE INTO doc_link (src_doc_id, dst_doc_id, kind)"
                " VALUES (?,?,?)",
                (src_id, dst_id, "link"),
            )
            links += cursor.rowcount
    return links


def ingest(
    conn,
    scope: str,
    now: int,
    budget_s: float = 1.0,
    roots: list[Path] | None = None,
) -> dict[str, int]:
    """Discover and ingest documents under ``roots`` (or the scope + notes dir).

    Unchanged files cost one stat and one row read. Changed files are hashed,
    re-chunked, re-encoded, and their links are rebuilt. Files that disappeared
    are removed only when the walk completed inside the time budget.
    """
    report = {"docs": 0, "chunks": 0, "links": 0, "skipped": 0, "deleted": 0}
    scope_path = Path(scope)
    search_roots = _roots(scope_path, roots)
    deadline = time.monotonic() + max(0.0, budget_s)
    seen: set[str] = set()
    budget_hit = False

    started = not conn.in_transaction
    if started:
        conn.execute("BEGIN IMMEDIATE")
    ok = False
    try:
        for root in search_roots:
            if budget_hit or not root.exists():
                continue
            for path in _iter_files(root):
                if time.monotonic() >= deadline:
                    budget_hit = True
                    break

                key = str(path.resolve())
                seen.add(key)
                row = conn.execute(
                    "SELECT id, mtime_ns, size_bytes, content_hash FROM doc"
                    " WHERE scope=? AND path=?",
                    (scope, key),
                ).fetchone()
                try:
                    stat = path.stat()
                except OSError:
                    if row is not None:
                        conn.execute("DELETE FROM doc WHERE id=?", (row["id"],))
                    report["skipped"] += 1
                    continue
                if stat.st_size > MAX_FILE_BYTES:
                    if row is not None:
                        conn.execute("DELETE FROM doc WHERE id=?", (row["id"],))
                    report["skipped"] += 1
                    continue
                if (
                    row is not None
                    and row["mtime_ns"] == stat.st_mtime_ns
                    and row["size_bytes"] == stat.st_size
                ):
                    continue

                try:
                    raw = path.read_bytes()
                    text = raw.decode("utf-8-sig")
                except (OSError, UnicodeDecodeError):
                    if row is not None:
                        conn.execute("DELETE FROM doc WHERE id=?", (row["id"],))
                    report["skipped"] += 1
                    continue

                if not text.strip():
                    if row is not None:
                        conn.execute("DELETE FROM doc WHERE id=?", (row["id"],))
                    report["skipped"] += 1
                    continue

                digest = hashlib.sha256(raw).hexdigest()
                if row is not None and row["content_hash"] == digest:
                    conn.execute(
                        "UPDATE doc SET mtime_ns=?, size_bytes=?, updated_at=?"
                        " WHERE id=?",
                        (stat.st_mtime_ns, stat.st_size, now, row["id"]),
                    )
                    continue

                title = _title(text, path)
                doc_id = _upsert_doc(conn, scope, key, title, stat, digest, now)
                chunks = chunk_text(text)
                conn.execute("DELETE FROM doc_chunk WHERE doc_id=?", (doc_id,))
                conn.execute("DELETE FROM doc_link WHERE src_doc_id=?", (doc_id,))
                for ordinal, chunk in enumerate(chunks):
                    conn.execute(
                        "INSERT INTO doc_chunk"
                        " (doc_id, ordinal, text, token_count, vec)"
                        " VALUES (?,?,?,?,?)",
                        (doc_id, ordinal, chunk, estimate_tokens(chunk),
                         encode_text(chunk)),
                    )
                report["docs"] += 1
                report["chunks"] += len(chunks)
            if budget_hit:
                break

        if not budget_hit:
            for row in conn.execute(
                "SELECT id, path FROM doc WHERE scope=?", (scope,)
            ).fetchall():
                path = Path(row["path"])
                if (
                    any(_is_under(path, root) for root in search_roots)
                    and str(path.resolve()) not in seen
                ):
                    conn.execute("DELETE FROM doc WHERE id=?", (row["id"],))
                    report["deleted"] += 1

        maps = _link_maps(conn, scope)
        if report["docs"] or report["deleted"]:
            report["links"] = _rebuild_links(conn, scope, maps)
        ok = True
    finally:
        if started:
            conn.execute("COMMIT" if ok else "ROLLBACK")

    return report
