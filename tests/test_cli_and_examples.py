"""Command line and example data: reproducibility, known truth and error handling.

The example data is synthetic (``examples/generate.py``); its truth is in
``examples/truth.json``. Checks against the truth are statistical, with the tolerance stated.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from procval.cli import app

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
runner = CliRunner()


def _generator_main(out: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "procval_examples_generate", EXAMPLES / "generate.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main(out)


def test_examples_are_reproducible(tmp_path: Path) -> None:
    """The committed CSVs and truth.json are exactly what the seeded generator writes."""
    _generator_main(tmp_path)
    for name in (
        "capability_normal.csv",
        "xbar_shift.csv",
        "individuals_drift.csv",
        "p_lots.csv",
        "truth.json",
    ):
        assert (tmp_path / name).read_bytes() == (EXAMPLES / name).read_bytes(), name


def test_capability_cli_recovers_truth() -> None:
    """The 95 % intervals from 125 points cover the generating Cp = 1.1667 and Cpk = 1.0
    (truth.json). A 95 % interval misses with probability 0.05; this seed is fixed."""
    truth = json.loads((EXAMPLES / "truth.json").read_text())["capability_normal.csv"]
    result = runner.invoke(
        app,
        [
            "capability",
            str(EXAMPLES / "capability_normal.csv"),
            "-c",
            "diameter",
            "--lsl",
            "9.7",
            "--usl",
            "10.4",
            "--subgroup-size",
            "5",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    rep = json.loads(result.output)
    assert rep["n"] == 125
    assert rep["pp_ci"]["lower"] <= truth["true_cp"] <= rep["pp_ci"]["upper"]
    assert rep["ppk_ci"]["lower"] <= truth["true_cpk"] <= rep["ppk_ci"]["upper"]
    assert rep["cpk"] <= rep["cp"]


def test_capability_cli_text_and_one_sided() -> None:
    result = runner.invoke(
        app,
        ["capability", str(EXAMPLES / "capability_normal.csv"), "-c", "diameter", "--usl", "10.4"],
    )
    assert result.exit_code == 0, result.output
    assert "Cpk" in result.output
    assert re.search(r"^Cp\s+-\s*$", result.output, re.MULTILINE)


def test_chart_cli_finds_the_shift_and_not_the_baseline() -> None:
    """Xbar-R with limits from the 20 in-control subgroups: no point of the baseline is beyond
    the limits, and the 1.5 sigma shift (3.35 sigma of the subgroup mean, truth.json) is
    flagged from index 20 on by rule 1. Observed run, seed 20261201."""
    result = runner.invoke(
        app,
        [
            "chart",
            str(EXAMPLES / "xbar_shift.csv"),
            "-t",
            "xbar-r",
            "-c",
            "value",
            "--subgroup-column",
            "subgroup",
            "--baseline",
            "20",
            "--rules",
            "both",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    xbar, rchart = json.loads(result.output)["charts"]
    assert xbar["name"] == "Xbar" and rchart["name"] == "R"
    assert all(i >= 20 for i in xbar["out_of_limits"])
    assert 20 in xbar["rules"]["WE1"]
    assert rchart["out_of_limits"] == []


def test_chart_cli_attribute_and_individuals() -> None:
    p = runner.invoke(
        app,
        [
            "chart",
            str(EXAMPLES / "p_lots.csv"),
            "-t",
            "p",
            "-c",
            "defectives",
            "--size-column",
            "inspected",
            "--json",
        ],
    )
    assert p.exit_code == 0, p.output
    assert 24 in json.loads(p.output)["charts"][0]["out_of_limits"]
    imr = runner.invoke(
        app,
        [
            "chart",
            str(EXAMPLES / "individuals_drift.csv"),
            "-t",
            "imr",
            "-c",
            "torque",
            "--baseline",
            "25",
            "--rules",
            "nelson",
        ],
    )
    assert imr.exit_code == 0, imr.output
    assert "I chart" in imr.output and "MR chart" in imr.output


def test_np_c_u_and_xbar_s_from_csv(tmp_path: Path) -> None:
    data = tmp_path / "counts.csv"
    data.write_text("# fictional\nlot,count,n\n1,2,50\n2,3,50\n3,1,50\n4,4,50\n")
    for kind, extra in (("np", ["--size", "50"]), ("c", []), ("u", ["--size-column", "n"])):
        result = runner.invoke(app, ["chart", str(data), "-t", kind, "-c", "count", *extra])
        assert result.exit_code == 0, (kind, result.output)
    xs = runner.invoke(
        app, ["chart", str(data), "-t", "xbar-s", "-c", "count", "--subgroup-size", "2"]
    )
    assert xs.exit_code == 0, xs.output
    assert "S chart" in xs.output


@pytest.mark.parametrize(
    "args",
    [
        ["capability", "{f}", "-c", "nope", "--usl", "1"],
        ["capability", "{f}", "-c", "x"],
        ["chart", "{f}", "-t", "p", "-c", "x"],
        ["chart", "{f}", "-t", "xbar-r", "-c", "x"],
        ["chart", "{f}", "-t", "xbar-r", "-c", "x", "--subgroup-size", "3"],
    ],
)
def test_cli_errors_exit_2(tmp_path: Path, args: list[str]) -> None:
    data = tmp_path / "x.csv"
    data.write_text("x\n1\n2\n3\n4\n")
    result = runner.invoke(app, [a.format(f=data) for a in args])
    assert result.exit_code == 2
    assert "error:" in result.output


def test_bad_number_and_ragged_rows(tmp_path: Path) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text("x\n1\nabc\n")
    assert runner.invoke(app, ["capability", str(bad), "-c", "x", "--usl", "5"]).exit_code == 2
    ragged = tmp_path / "ragged.csv"
    ragged.write_text("x,y\n1,2\n3\n")
    assert runner.invoke(app, ["capability", str(ragged), "-c", "x", "--usl", "5"]).exit_code == 2


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.output.startswith("procval ")
