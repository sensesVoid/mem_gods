"""Task 2: one scope per project, regardless of where the hook is invoked."""

from mem_gods.scope import resolve_scope


def test_nested_dir_resolves_to_git_root(repo):
    (repo / "a" / "b").mkdir(parents=True)
    assert resolve_scope(repo / "a" / "b") == repo


def test_non_repo_resolves_to_itself(tmp_path):
    assert resolve_scope(tmp_path) == tmp_path


def test_env_override_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path / "proj"))
    assert resolve_scope(tmp_path) == tmp_path / "proj"
