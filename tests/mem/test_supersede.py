"""Task 6: the two clocks move independently, and belief moves are reversible."""

import pytest

from mem_gods.supersede import apply_correction, get_fact, now_ms, reverse


def test_inferred_above_theta_closes_belief_only(pair):
    assert apply_correction(pair.conn, pair.old_id, pair.new_id,
                            source="inferred", confidence=0.9) == "superseded"
    old = get_fact(pair.conn, pair.old_id)
    assert old["tx_to"] is not None and old["valid_to"] is None


def test_inferred_below_theta_only_records_tension(pair):
    assert apply_correction(pair.conn, pair.old_id, pair.new_id,
                            source="inferred", confidence=0.5) == "tension"
    assert get_fact(pair.conn, pair.old_id)["tx_to"] is None
    assert pair.conn.execute("SELECT count(*) FROM tension").fetchone()[0] == 1


def test_human_correction_closes_world_time(pair):
    assert apply_correction(pair.conn, pair.old_id, pair.new_id,
                            source="human", confidence=1.0) == "corrected"
    old = get_fact(pair.conn, pair.old_id)
    assert old["tx_to"] is not None and old["valid_to"] is not None


def test_reverse_restores_belief(pair):
    apply_correction(pair.conn, pair.old_id, pair.new_id, source="inferred", confidence=0.9)
    reverse(pair.conn, pair.old_id)
    assert get_fact(pair.conn, pair.old_id)["tx_to"] is None


def test_future_timestamp_is_rejected(pair):
    with pytest.raises(ValueError):
        apply_correction(pair.conn, pair.old_id, pair.new_id, source="inferred",
                         confidence=0.9, now_ms=now_ms() + 86_400_000)


def test_older_timestamp_cannot_close_a_newer_belief(pair):
    formed_at = get_fact(pair.conn, pair.old_id)["tx_from"]
    with pytest.raises(ValueError):
        apply_correction(pair.conn, pair.old_id, pair.new_id, source="inferred",
                         confidence=0.9, now_ms=formed_at - 60_000)


def test_a_correction_can_run_inside_the_callers_transaction(pair):
    """The extractor writes a fact and its correction as one unit."""
    pair.conn.execute("BEGIN IMMEDIATE")
    try:
        outcome = apply_correction(
            pair.conn, pair.old_id, pair.new_id, source="inferred", confidence=0.9
        )
        pair.conn.execute("COMMIT")
    except BaseException:
        pair.conn.execute("ROLLBACK")
        raise

    assert outcome == "superseded"
    assert get_fact(pair.conn, pair.old_id)["tx_to"] is not None
