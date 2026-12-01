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
        "gauge_study.csv",
        "seal_strength.csv",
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


def test_grr_cli_on_gauge_example() -> None:
    """The gauge example (truth.json: part sd 0.08, operator 0.012, interaction 0.006,
    repeatability 0.01 mm; tolerance 0.4) has true %SV(GRR) 20.47 and ndc value 6.76.
    One study of 90 readings estimates them with large error, chiefly from the operator
    component's 2 degrees of freedom; the run of 2026-12-01 gives %SV 23.46 (ANOVA) and 23.57
    (average and range). The test asserts within 8 points of the truth and that both methods
    agree within 2 points with each other, and that ndc is 5 (observed, seed 20261201)."""
    truth = json.loads((EXAMPLES / "truth.json").read_text())["gauge_study.csv"]
    result = runner.invoke(
        app,
        [
            "grr",
            str(EXAMPLES / "gauge_study.csv"),
            "-c",
            "thickness",
            "--tolerance",
            "0.4",
            "--method",
            "both",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    anova, avr = json.loads(result.output)["studies"]
    sv = [
        next(r for r in s["components"] if r["source"] == "Total gauge R&R")["pct_study_variation"]
        for s in (anova, avr)
    ]
    assert sv[0] == pytest.approx(truth["true_pct_study_variation_grr"], abs=8.0)
    assert sv[0] == pytest.approx(sv[1], abs=2.0)
    assert anova["ndc"] == 5
    assert anova["method"] == "anova" and avr["method"] == "average-and-range"
    text = runner.invoke(app, ["grr", str(EXAMPLES / "gauge_study.csv"), "-c", "thickness"])
    assert text.exit_code == 0 and "alpha to remove 0.25" in text.output


def test_plan_cli() -> None:
    """Success run (closed form): ceil(ln 0.05 / ln 0.95) = 59. Attribute plan n = 132,
    c = 3 for AQL 1 %, RQL 5 % is checked by brute force in tests/test_sampling.py."""
    rel = runner.invoke(
        app, ["plan", "reliability", "--confidence", "0.95", "--reliability", "0.95", "--json"]
    )
    assert rel.exit_code == 0, rel.output
    assert json.loads(rel.output)["n"] == 59
    att = runner.invoke(app, ["plan", "attribute", "--aql", "0.01", "--rql", "0.05", "--json"])
    assert att.exit_code == 0, att.output
    assert (json.loads(att.output)["n"], json.loads(att.output)["c"]) == (132, 3)
    tol = runner.invoke(
        app,
        ["plan", "tolerance", "--coverage", "0.99", "--confidence", "0.95", "--k-max", "3.5"],
    )
    assert tol.exit_code == 0 and "n = " in tol.output
    bad = runner.invoke(app, ["plan", "attribute", "--aql", "0.05", "--rql", "0.01"])
    assert bad.exit_code == 2


def test_report_cli(tmp_path: Path) -> None:
    """The sealing example passes (exit 0) and its report is byte-identical across runs; a
    copy with a tighter PQ rule fails (exit 1) and still writes the report."""
    yaml_path = EXAMPLES / "sealing_validation.yaml"
    one = runner.invoke(app, ["report", str(yaml_path)])
    two = runner.invoke(app, ["report", str(yaml_path)])
    assert one.exit_code == 0, one.output
    assert one.output == two.output
    assert "Overall: **PASS**" in one.output
    proto = runner.invoke(app, ["report", str(yaml_path), "--protocol"])
    assert proto.exit_code == 0 and proto.output.startswith("# Protocol:")
    (tmp_path / "seal_strength.csv").write_bytes((EXAMPLES / "seal_strength.csv").read_bytes())
    strict = tmp_path / "strict.yaml"
    strict.write_text(yaml_path.read_text().replace("min: 1.33", "min: 2.5"), encoding="utf-8")
    out = tmp_path / "report.md"
    failed = runner.invoke(app, ["report", str(strict), "-o", str(out)])
    assert failed.exit_code == 1
    assert "(FAIL)" in failed.output
    assert "Overall: **FAIL**" in out.read_text()
