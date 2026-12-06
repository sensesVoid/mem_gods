"""Task 7: read a transcript incrementally, never losing or repeating a turn."""

from mem_gods.transcript import read_since


def test_reads_only_new_lines(transcript):
    turns, off = read_since(transcript, 0)
    assert [t.role for t in turns] == ["user", "assistant"]
    assert read_since(transcript, off)[0] == []


def test_partial_trailing_line_not_consumed(transcript):
    with transcript.open("a") as f:
        f.write('{"role":"user","content":"half')
    turns, off = read_since(transcript, 0)
    assert len(turns) == 2
    assert off < transcript.stat().st_size


def test_malformed_line_is_skipped(transcript):
    with transcript.open("a") as f:
        f.write('not json\n{"role":"user","content":"ok"}\n')
    turns, _ = read_since(transcript, 0)
    assert turns[-1].text == "ok"


def test_a_line_larger_than_the_cap_advances_instead_of_stalling(tmp_path):
    from mem_gods.transcript import MAX_CHUNK_BYTES

    path = tmp_path / "huge.jsonl"
    path.write_bytes(b"x" * (MAX_CHUNK_BYTES + 10) + b"\n")

    turns, offset = read_since(path, 0)
    assert turns == []
    assert offset == MAX_CHUNK_BYTES  # moved, not stuck at 0

    turns, offset = read_since(path, offset)
    assert turns == []  # the remainder is not valid JSON, and is skipped
    assert offset == path.stat().st_size
