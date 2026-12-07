"""Hypervector encoding and in-memory ranking for mem_gods (no sidecar)."""

from mem_gods.vectors import encode_text, scan_pairs


def test_encode_text_returns_128_bytes():
    assert len(encode_text("hello world")) == 128


def test_scan_pairs_ranks_in_memory_items():
    a = encode_text("rate times time equals distance")
    b = encode_text("prefer tabs over spaces")
    hits = scan_pairs(encode_text("rate times time"), [(1, a), (2, b)])
    assert hits[0][0] == 1 and hits[0][1] < hits[1][1]