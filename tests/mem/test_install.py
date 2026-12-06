"""`mem-gods install` is the whole setup: one write, safe to rerun."""

import json

import pytest

from mem_gods.install import EVENTS, install


def test_fresh_install_writes_every_hook(tmp_path):
    target = tmp_path / "settings.json"
    report = install(target)

    assert report["added"] == list(EVENTS)
    data = json.loads(target.read_text(encoding="utf-8"))
    for event in EVENTS:
        assert data["hooks"][event][0]["hooks"][0]["command"] == "mem-gods hook"


def test_install_is_idempotent_and_keeps_other_settings(tmp_path):
    target = tmp_path / "settings.json"
    target.write_text(
        json.dumps(
            {
                "theme": "dark",
                "hooks": {"Stop": [{"hooks": [{"type": "command", "command": "other"}]}]},
            }
        ),
        encoding="utf-8",
    )

    install(target)
    second = install(target)

    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["theme"] == "dark"
    assert len(data["hooks"]["Stop"]) == 2  # theirs plus ours, once
    assert second["added"] == []
    assert (tmp_path / "settings.json.bak").exists()


def test_invalid_json_is_reported_not_overwritten(tmp_path):
    target = tmp_path / "settings.json"
    target.write_text("{not json", encoding="utf-8")

    with pytest.raises(ValueError):
        install(target)

    assert target.read_text(encoding="utf-8") == "{not json"
