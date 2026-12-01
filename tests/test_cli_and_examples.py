"""Command line and example data: reproducibility, known truth and error handling.

The example data is synthetic (``examples/generate.py``); its truth is in
``examples/truth.json``. Checks against the truth are statistical, with the tolerance stated.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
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


@pytest.mark.parametrize(
    "text",
    [
        "protocol: {id: X, title: T\nstages: [",  # YAML syntax error
        "- just\n- a list\n",
        "protocol: {id: X, title: T}\nstages:\n  - id: S\n    items:\n"
        "      - id: a\n        rule: {type: attribute, confidence: 0.95, reliability: 0.95}\n"
        "        data: {n: 59, failures: -3}\n",
        "protocol: {id: X, title: T}\nstages:\n  - id: S\n    items:\n"
        "      - id: a\n        rule: {type: ppk_min, lsl: 0, usl: 6}\n"
        "        data: {values: [1, 2, 3]}\n",
        "protocol: {id: X, title: T}\nstages:\n  - id: S\n    items:\n"
        "      - id: a\n        rule: {type: mean_within, lsl: 0, usl: 6}\n"
        "        data: {values: [1, null, 3]}\n",
        "protocol: {id: X, title: T}\nstages:\n  - id: S\n    items:\n"
        "      - id: a\n        rule: {type: check}\n",
    ],
)
def test_report_load_errors_exit_2(tmp_path: Path, text: str) -> None:
    """Every load or usage error is exit 2 with one clean line, never a traceback or a
    verdict; exit 1 is kept for items that fail their criteria."""
    path = tmp_path / "bad.yaml"
    path.write_text(text, encoding="utf-8")
    result = runner.invoke(app, ["report", str(path)])
    assert result.exit_code == 2, result.output
    assert "error:" in result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)


def test_exit_codes_are_documented() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "Exit status" in result.output
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "Exit status" in readme


@pytest.mark.parametrize(("kind", "value"), [("imr", "5"), ("c", "0"), ("xbar-r", "5")])
def test_chart_on_constant_data_is_a_clean_error(tmp_path: Path, kind: str, value: str) -> None:
    """Zero variation in the baseline leaves sigma at zero: limits collapse and the run rules
    are undefined. The command says so and exits 2 (the review found a traceback)."""
    data = tmp_path / "const.csv"
    data.write_text("x\n" + f"{value}\n" * 12, encoding="utf-8")
    args = ["chart", str(data), "-t", kind, "-c", "x"]
    if kind == "xbar-r":
        args += ["--subgroup-size", "3"]
    result = runner.invoke(app, args)
    assert result.exit_code == 2, result.output
    assert "no variation" in result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)


def test_capability_text_withholds_within_sigma_intervals() -> None:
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
        ],
    )
    assert result.exit_code == 0, result.output
    lines: dict[str, str] = {}
    for ln in result.output.splitlines():
        if ln.strip():
            lines.setdefault(ln.split()[0], ln)
    assert "not provided" in lines["Cp"] and "not provided" in lines["Cpk"]
    assert "[" in lines["Pp"] and "[" in lines["Ppk"]


def test_dispersion_charts_get_test_1_only_by_default(tmp_path: Path) -> None:
    """Zone and run rules assume a symmetric, roughly normal statistic; the MR and R
    distributions are skewed and their points are correlated (MR), so the review measured
    0.99 (MR) and 0.70 (R) of in-control series signalling under the four WE rules. By default
    the dispersion chart gets test 1 (beyond the limits) only; --dispersion-rules all restores
    the full set."""
    data = tmp_path / "ind.csv"
    rng = np.random.default_rng(1)
    data.write_text("x\n" + "".join(f"{v:.6f}\n" for v in rng.standard_normal(60)))
    base = ["chart", str(data), "-t", "imr", "-c", "x", "--rules", "both", "--json"]
    default = json.loads(runner.invoke(app, base).output)["charts"]
    assert sorted(default[0]["rules"]) == sorted(
        ["WE1", "WE2", "WE3", "WE4", "N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8"]
    )
    assert sorted(default[1]["rules"]) == ["N1", "WE1"]
    full = runner.invoke(app, [*base, "--dispersion-rules", "all"])
    assert full.exit_code == 0, full.output
    assert len(json.loads(full.output)["charts"][1]["rules"]) == 12
    text = runner.invoke(app, base[:-1])
    assert "MR chart" in text.output and "test 1 only" in text.output, text.output


def test_csv_with_byte_order_mark_reads(tmp_path: Path) -> None:
    """Spreadsheet exports often start with a UTF-8 byte order mark; the first column name
    must not carry it."""
    data = tmp_path / "bom.csv"
    data.write_bytes("﻿x\n1\n2\n3\n4\n".encode())
    result = runner.invoke(app, ["capability", str(data), "-c", "x", "--usl", "9"])
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("sep", [";", "\t", "|"])
def test_non_comma_delimiter_is_a_clear_error(tmp_path: Path, sep: str) -> None:
    data = tmp_path / "semi.csv"
    data.write_text(f"x{sep}y\n1{sep}2\n3{sep}4\n", encoding="utf-8")
    result = runner.invoke(app, ["capability", str(data), "-c", "x", "--usl", "9"])
    assert result.exit_code == 2
    assert "comma-separated only" in result.output


def test_plan_attribute_lot_prints_defectives_and_warns() -> None:
    """Lot 100, AQL 0.004: D_AQL = floor(0.4 + 0.5) = 0, so Pa(AQL) = 1 and the producer's
    risk is not tested; the command must say so."""
    result = runner.invoke(
        app, ["plan", "attribute", "--aql", "0.004", "--rql", "0.05", "--lot-size", "100"]
    )
    assert result.exit_code == 0, result.output
    assert "D at AQL = 0" in result.output and "D at RQL = 5" in result.output
    assert "warning" in result.output
    as_json = runner.invoke(
        app,
        ["plan", "attribute", "--aql", "0.01", "--rql", "0.05", "--lot-size", "500", "--json"],
    )
    rec = json.loads(as_json.output)
    assert (rec["d_aql"], rec["d_rql"]) == (5, 25)


def test_grr_constant_data_and_one_operator(tmp_path: Path) -> None:
    const = tmp_path / "const.csv"
    rows = [f"{p},{o},5" for p in range(3) for o in range(2) for _ in range(2)]
    const.write_text("part,operator,y\n" + "\n".join(rows) + "\n", encoding="utf-8")
    bad = runner.invoke(app, ["grr", str(const), "-c", "y"])
    assert bad.exit_code == 2 and "no variation" in bad.output
    one = tmp_path / "one.csv"
    rows = [f"{p},A,{p + 0.1 * t}" for p in range(3) for t in range(2)]
    one.write_text("part,operator,y\n" + "\n".join(rows) + "\n", encoding="utf-8")
    ok = runner.invoke(app, ["grr", str(one), "-c", "y", "--method", "average-range"])
    assert ok.exit_code == 0, ok.output
    assert "3 parts x 1 operator x 2 trials" in ok.output


def test_version_is_a_plain_flag_in_help() -> None:
    result = runner.invoke(app, ["--help"])
    assert "<bool>" not in result.output
    assert re.search(r"--version\s+Print the version\.", result.output)
