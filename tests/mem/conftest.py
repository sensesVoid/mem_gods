"""Shared fixtures for mem_gods tests."""

import subprocess

import pytest


@pytest.fixture
def repo(tmp_path):
    """A real git repository, so scope resolution is exercised against git."""
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(
        ["git", "init", "-q", str(root)],
        check=True,
        capture_output=True,
    )
    return root
