"""Smoke-test release wheels before they are attached to a GitHub release.

Run after ``maturin build``, once per built wheel:

    python scripts/check_wheel.py target/wheels/*.whl --tag v1.0.0 \
        --target x86_64-unknown-linux-gnu

Nothing here touches the network. Each wheel is checked for the tagged
version, the requested target platform and the expected contents. A wheel
built for this interpreter is then installed with ``--no-deps`` into a scratch
directory and imported, which is the one check that proves the compiled
extension actually loads. A cross-built wheel cannot be imported on the build
host, so it is checked statically instead and reported as such.
"""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

# target triple -> (wheel platform family, arch markers inside the platform tag)
TARGETS = {
    "x86_64-unknown-linux-gnu": ("linux", ("x86_64",)),
    "aarch64-unknown-linux-gnu": ("linux", ("aarch64",)),
    "x86_64-apple-darwin": ("macos", ("x86_64",)),
    "aarch64-apple-darwin": ("macos", ("arm64", "aarch64")),
    "x86_64-pc-windows-msvc": ("windows", ("win_amd64",)),
}


def _split_wheel(path: Path) -> tuple[str, str, str, str, str]:
    parts = path.name[:-4].split("-")
    if len(parts) != 5:
        raise SystemExit(f"{path.name}: not a PEP 427 wheel name")
    name, version, py, abi, plat = parts
    return name, version, py, abi, plat


def _platform_ok(plat: str, target: str) -> bool:
    family, arches = TARGETS[target]
    for tag in plat.split("."):
        if family == "linux" and not tag.startswith(("manylinux", "linux")):
            continue
        if family == "macos" and not tag.startswith("macosx"):
            continue
        if family == "windows" and not tag.startswith("win"):
            continue
        if any(arch in tag for arch in arches):
            return True
    return False


def _host_target() -> str | None:
    machine = platform.machine().lower()
    arch = {"amd64": "x86_64", "x86_64": "x86_64", "arm64": "arm64", "aarch64": "aarch64"}.get(
        machine, machine
    )
    if sys.platform.startswith("win"):
        return "x86_64-pc-windows-msvc" if arch == "x86_64" else None
    if sys.platform.startswith("linux"):
        return f"{arch}-unknown-linux-gnu"
    if sys.platform == "darwin":
        return "aarch64-apple-darwin" if arch in ("arm64", "aarch64") else "x86_64-apple-darwin"
    return None


def _runs_here(py: str, abi: str, target: str) -> bool:
    if target != _host_target():
        return False
    interpreter = f"cp{sys.version_info.major}{sys.version_info.minor}"
    return abi == "abi3" or py == interpreter


def _check_contents(path: Path) -> None:
    with zipfile.ZipFile(path) as wheel:
        members = wheel.namelist()
        # Top-level files shipped alongside the package (license, logo) are allowed.
        allowed_top = {"LICENSE", "mem_gods.png", "README.md"}
        stray = [
            m
            for m in members
            if not m.startswith(("mem_gods/", "mem_gods-", "mem_gods_"))
            and m not in allowed_top
        ]
        if stray:
            raise SystemExit(f"{path.name}: unexpected members {stray[:5]}")
        if "mem_gods/schema.sql" not in members:
            raise SystemExit(f"{path.name}: mem_gods/schema.sql is missing")
        extension = [m for m in members if m.startswith("mem_gods/_rust.") and not m.endswith(".py")]
        if len(extension) != 1:
            raise SystemExit(f"{path.name}: expected one compiled _rust extension, found {extension}")
        dist_info = [m for m in members if m.endswith(".dist-info/entry_points.txt")]
        if len(dist_info) != 1:
            raise SystemExit(f"{path.name}: missing dist-info entry_points.txt")
        entries = wheel.read(dist_info[0]).decode("utf-8")
        if "mem-gods=mem_gods.cli:main" not in entries.replace(" ", ""):
            raise SystemExit(f"{path.name}: console script mem-gods is not registered")


def _install_and_import(path: Path, version: str) -> None:
    with tempfile.TemporaryDirectory() as scratch:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--target", scratch, str(path)],
            check=True,
        )
        probe = (
            "import mem_gods, mem_gods._rust, importlib.metadata as md\n"
            f"assert md.version('mem_gods') == {version!r}, md.version('mem_gods')\n"
            "print('loaded', mem_gods._rust.__file__)\n"
        )
        # Import from the scratch copy, never from the repository checkout.
        env = dict(os.environ, PYTHONPATH=scratch)
        subprocess.run([sys.executable, "-c", probe], check=True, cwd=scratch, env=env)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("wheels", nargs="+", type=Path)
    parser.add_argument("--tag", help="release tag the wheels must match, e.g. v1.0.0")
    parser.add_argument("--target", help="Rust target triple the wheels were built for")
    args = parser.parse_args()

    if args.target and args.target not in TARGETS:
        return _fail(f"unknown target {args.target}")
    expected = args.tag.lstrip("v") if args.tag else None

    for path in args.wheels:
        if not path.is_file():
            return _fail(f"{path}: no wheel built")
        name, version, py, abi, plat = _split_wheel(path)
        if name != "mem_gods":
            return _fail(f"{path.name}: unexpected distribution {name}")
        if expected and version != expected:
            return _fail(f"{path.name}: wheel version {version} does not match tag {args.tag}")
        if args.target and not _platform_ok(plat, args.target):
            return _fail(f"{path.name}: platform tag {plat} does not match {args.target}")
        _check_contents(path)
        if args.target and _runs_here(py, abi, args.target):
            _install_and_import(path, version)
            print(f"ok {path.name} ({version}, {plat}): installed and imported")
        else:
            print(f"ok {path.name} ({version}, {plat}): cross-built, static checks only")
    return 0


def _fail(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
