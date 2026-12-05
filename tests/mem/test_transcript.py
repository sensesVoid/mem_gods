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
