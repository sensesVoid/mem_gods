"""One-command setup: write the harness hook entries and stop there.

There is nothing to configure per project afterwards. The schema upgrades when a
scope is opened, and rows written by older versions heal on ``Stop``, so the
installer only has to make the harness call the hook.

The hook is invoked as ``"<this interpreter>" -m mem_gods hook`` rather than
``mem-gods hook``: a harness does not always inherit the shell that installed
the package, and a hook that cannot be found fails silently. Resolving the
interpreter at install time removes the PATH dependency entirely.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

EVENTS = ("SessionStart", "UserPromptSubmit", "PreCompact", "Stop", "PostToolUse")
SETTINGS_ENV = "MEM_GODS_SETTINGS"


def hook_command() -> str:
    """The exact command a harness should run, independent of PATH."""
    return f'"{Path(sys.executable).resolve()}" -m mem_gods hook'


def settings_path() -> Path:
    override = os.environ.get(SETTINGS_ENV)
    if override:
        return Path(override).expanduser()
    return Path.home() / ".claude" / "settings.json"


def _entry() -> dict:
    return {"hooks": [{"type": "command", "command": hook_command()}]}


def _commands(entry: object) -> str:
    if not isinstance(entry, dict):
        return ""
    hooks = entry.get("hooks")
    if not isinstance(hooks, list):
        return ""
    return " ".join(
        str(h.get("command", "")) for h in hooks if isinstance(h, dict)
    )


def _is_ours(entry: object) -> bool:
    """Match both the current form and the old PATH-dependent one."""
    commands = _commands(entry)
    return "mem_gods hook" in commands or "mem-gods hook" in commands


def merge(settings: dict) -> tuple[dict, list[str], list[str]]:
    """Add missing hooks, and rewrite our own old-form entries in place."""
    hooks = settings.get("hooks")
    if not isinstance(hooks, dict):
        hooks = {}
        settings["hooks"] = hooks

    added: list[str] = []
    updated: list[str] = []
    for event in EVENTS:
        entries = hooks.get(event)
        if not isinstance(entries, list):
            entries = []
            hooks[event] = entries

        ours = [i for i, entry in enumerate(entries) if _is_ours(entry)]
        if ours:
            first = ours[0]
            if _commands(entries[first]) != hook_command():
                entries[first] = _entry()
                updated.append(event)
            continue

        entries.append(_entry())
        added.append(event)
    return settings, added, updated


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

    settings, added, updated = merge(settings)
    report = {
        "settings": str(target),
        "added": added,
        "updated": updated,
        "existed": existed,
    }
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
