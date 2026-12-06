import json
import os
import pathlib
import subprocess

import pytest

from mem_gods.hook import handle

ROOT = pathlib.Path(__file__).parents[2]

GOLDEN_EVENTS = [
    {"hook_event_name": "SessionStart"},
    {"hook_event_name": "UserPromptSubmit", "prompt": "what is the deploy target?"},
    {"hook_event_name": "UserPromptSubmit", "prompt": ""},
    {"hook_event_name": "Notification"},
]


def test_rust_warning_text_matches_the_installed_sqac():
    """If sqac rewords its warning, the Rust constant must move with it."""
    import sqac.injection as inj

    src = (ROOT / "mem-gods-hook" / "src" / "sanitize.rs").read_text(encoding="utf-8")
    for name in ("INJECTION_WARNING", "UNTRUSTED_OPEN", "UNTRUSTED_CLOSE"):
        assert getattr(inj, name) in src


@pytest.fixture(scope="module")
def rust_binary():
    subprocess.run(
        ["cargo", "build", "--release", "-p", "mem-gods-hook", "--bin", "mem-gods-hook"],
        cwd=ROOT, check=True,
    )
    exe = ROOT / "target" / "release" / ("mem-gods-hook.exe" if os.name == "nt" else "mem-gods-hook")
    assert exe.exists(), exe
    return exe


@pytest.fixture
def golden_corpus(seeded_scope):
    """The seeded scope, addressed the way a harness addresses it."""
    return seeded_scope


@pytest.mark.parametrize("event", GOLDEN_EVENTS)
def test_rust_matches_python(event, golden_corpus, rust_binary):
    event = {**event, "cwd": str(golden_corpus)}
    expected = handle(event)
    proc = subprocess.run(
        [str(rust_binary)], input=json.dumps(event),
        capture_output=True, text=True, encoding="utf-8",
        check=False,
    )
    actual = json.loads(proc.stdout or "{}")
    assert actual == expected, (proc.stderr, proc.stdout)
