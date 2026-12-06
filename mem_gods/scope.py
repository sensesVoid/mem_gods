"""Scope resolution.

A scope is one directory holding one memory database. If the hook keyed off its
own working directory instead, every subdirectory invocation would start a new
memory and the project would fragment, so the git repository root wins.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping
from pathlib import Path

ENV_OVERRIDE = "CLAUDE_PROJECT_DIR"


def _git_common_dir(cwd: Path) -> Path | None:
    """The repository's common git directory, or None outside a repository."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(cwd), "rev-parse",
             "--path-format=absolute", "--git-common-dir"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    value = proc.stdout.strip()
    return Path(value) if value else None


def resolve_scope(cwd: Path, env: Mapping[str, str] | None = None) -> Path:
    """Resolve the scope directory for a hook invocation.

    Order: an explicit ``CLAUDE_PROJECT_DIR``, then the git repository root
    (the common dir's parent, so linked worktrees share one memory), then the
    working directory itself.
    """
    cwd = Path(cwd)
    env = os.environ if env is None else env

    override = str(env.get(ENV_OVERRIDE, "")).strip()
    if override:
        path = Path(override).expanduser()
        return path if path.is_absolute() else cwd / path

    common = _git_common_dir(cwd)
    if common is not None:
        return common.parent

    return cwd
