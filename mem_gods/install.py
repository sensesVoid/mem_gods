"""One-command setup: write the harness hook entries and stop there.

There is nothing to configure per project afterwards. The schema upgrades when a
scope is opened, and rows written by older versions heal on ``Stop``, so the
installer only has to make the harness call the hook.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

EVENTS = ("SessionStart", "UserPromptSubmit", "PreCompact", "Stop", "PostToolUse")
HOOK_COMMAND = "mem-gods hook"
SETTINGS_ENV = "MEM_GODS_SETTINGS"


def settings_path() -> Path:
    override = os.environ.get(SETTINGS_ENV)
    if override:
        return Path(override).expanduser()
    return Path.home() / ".claude" / "settings.json"


def _entry() -> dict:
    return {"hooks": [{"type": "command", "command": HOOK_COMMAND}]}


def _commands(entry: object) -> str:
    if not isinstance(entry, dict):
        return ""
    hooks = entry.get("hooks")
    if not isinstance(hooks, list):
        return ""
    return " ".join(
        str(h.get("command", "")) for h in hooks if isinstance(h, dict)
    )


def merge(settings: dict) -> tuple[dict, list[str]]:
    """Add whichever hooks are missing; return the settings and events added."""
    hooks = settings.get("hooks")
    if not isinstance(hooks, dict):
        hooks = {}
        settings["hooks"] = hooks

    added: list[str] = []
    for event in EVENTS:
        entries = hooks.get(event)
        if not isinstance(entries, list):
            entries = []
            hooks[event] = entries
        if any(HOOK_COMMAND in _commands(entry) for entry in entries):
            continue
        entries.append(_entry())
        added.append(event)
    return settings, added


def install(path: Path | None = None, dry_run: bool = False) -> dict:
    """Write (or preview) the hook entries. Idempotent; preserves other keys."""
    target = Path(path or settings_path())
    existed = target.exists()

    settings: dict = {}
    if existed:
        raw = target.read_text(encoding="utf-8").strip()
        try:
            settings = json.loads(raw) if raw else {}
        except json.JSONDecodeError as exc:
            raise ValueError(f"{target} is not valid JSON: {exc}") from exc
        if not isinstance(settings, dict):
            raise ValueError(f"{target} does not contain a JSON object")

    settings, added = merge(settings)
    report = {"settings": str(target), "added": added, "existed": existed}
    if dry_run:
        report["settings_json"] = json.dumps(settings, indent=2)
        return report

    target.parent.mkdir(parents=True, exist_ok=True)
    if existed:
        shutil.copy2(target, target.with_suffix(target.suffix + ".bak"))
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    return report
