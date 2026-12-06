"""Task 3: the append-only hypervector sidecar is a rebuildable cache."""

import pytest

from mem_gods.vectors import (
    VectorStore,
    VectorStoreCorrupt,
    encode_text,
    scan_pairs,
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


def test_scan_ids_ranks_only_the_given_ids(tmp_path):
    vs = VectorStore(tmp_path / "vectors.bin")
    vs.append(1, encode_text("rate times time equals distance"))
    vs.append(2, encode_text("prefer tabs over spaces"))
    vs.append(3, encode_text("rate times time"))
    hits = vs.scan_ids(encode_text("rate times time"), [1, 3])
    ids = [h[0] for h in hits]
    assert 2 not in ids                 # excluded by the id list
    assert ids[0] == 3                  # exact match ranks first


def test_scan_pairs_ranks_in_memory_items():
    a = encode_text("rate times time equals distance")
    b = encode_text("prefer tabs over spaces")
    hits = scan_pairs(encode_text("rate times time"), [(1, a), (2, b)])
    assert hits[0][0] == 1 and hits[0][1] < hits[1][1]


def test_scan_pairs_matches_scan_ids(tmp_path):
    vs = VectorStore(tmp_path / "vectors.bin")
    vs.append(1, encode_text("rate times time equals distance"))
    vs.append(2, encode_text("prefer tabs over spaces"))
    q = encode_text("rate times time")
    from_file = vs.scan_ids(q, [1, 2])
    from_pairs = scan_pairs(q, [(1, vs.get(1)), (2, vs.get(2))])
    assert from_file == from_pairs


def test_scan_ids_skips_out_of_range_ids(tmp_path):
    vs = VectorStore(tmp_path / "vectors.bin")
    vs.append(1, encode_text("hello"))
    assert [h[0] for h in vs.scan_ids(encode_text("hello"), [1, 99])] == [1]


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
