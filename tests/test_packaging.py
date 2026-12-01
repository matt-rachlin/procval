"""Packaging checks: the lock and the project settings agree on every machine."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_exclude_newer_lives_in_the_project() -> None:
    """uv.lock records the exclude-newer span; pyproject must carry the same setting.

    Otherwise the lock only matches on machines whose own uv config sets it,
    and `uv sync --locked` fails on a clean runner.
    """
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    setting = project.get("tool", {}).get("uv", {}).get("exclude-newer")
    span = lock.get("options", {}).get("exclude-newer-span")
    assert setting == "7 days"
    assert span == "P7D"


def test_py_typed_marker_ships() -> None:
    assert (ROOT / "src" / "procval" / "py.typed").exists()


def test_readme_names_the_repository() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "<this repository>" not in readme
    assert "git clone https://github.com/matt-rachlin/procval" in readme
    assert "uv tool install git+https://github.com/matt-rachlin/procval" in readme
