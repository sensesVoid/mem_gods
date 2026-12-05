"""Task 3: the append-only hypervector sidecar is a rebuildable cache."""

import pytest

from mem_gods.vectors import (
    VECTOR_BYTES,
    VectorStore,
    VectorStoreCorrupt,
    encode_text,
)


def test_append_get_roundtrip(tmp_path):
    vs = VectorStore(tmp_path / "vectors.bin")
    vs.append(1, encode_text("hello world"))
    assert vs.get(1) == encode_text("hello world")
    assert vs.get(7) is None          # holes are misses, not errors


def test_scan_is_ordered_by_distance(tmp_path):
    vs = VectorStore(tmp_path / "vectors.bin")
    vs.append(1, encode_text("rate times time equals distance"))
    vs.append(2, encode_text("prefer tabs over spaces"))
    hits = vs.scan(encode_text("rate times time"))
    assert hits[0][0] == 1 and hits[0][1] < hits[1][1]


def test_absent_id_returns_none(tmp_path):
    assert VectorStore(tmp_path / "v.bin").get(99) is None


def test_truncated_file_raises(tmp_path):
    p = tmp_path / "v.bin"
    p.write_bytes(b"x" * 130)
    with pytest.raises(VectorStoreCorrupt):
        VectorStore(p).integrity()


def test_rebuild_replaces_contents(tmp_path):
    vs = VectorStore(tmp_path / "v.bin")
    vs.append(1, encode_text("a"))
    vs.rebuild([(1, encode_text("b"))])
    assert vs.get(1) == encode_text("b")
    assert vs.get(2) is None
