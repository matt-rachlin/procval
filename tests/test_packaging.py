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


def test_ci_pins_actions_and_enforces_coverage() -> None:
    """Actions pinned to full commit SHAs (verified against the release pages by the
    coordinator), uv pinned to the version that wrote uv.lock, Python 3.13 and 3.14 in the
    matrix and a coverage floor of 95 percent."""
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1" in ci
    assert "astral-sh/setup-uv@1db35dd8eee11c5894872e0b383ae6c406cf738d" in ci
    assert 'version: "0.11.21"' in ci
    assert '"3.13"' in ci and '"3.14"' in ci
    assert "--cov-fail-under=95" in ci
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9" in readme
    assert "@v4" not in readme and "@v5" not in readme


def test_no_empty_extras() -> None:
    """The plot extra installed matplotlib for code that does not exist; it is gone."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert "plot" not in project["project"].get("optional-dependencies", {})
