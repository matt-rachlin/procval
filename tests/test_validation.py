"""Validation protocol and report generation: rule verdicts against hand-derived values,
deterministic output and input hashing.

Expected verdicts are derived in each docstring from the rule definitions in
``procval.validation`` and closed forms.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import pytest

from procval import __version__
from procval.validation import evaluate, load, render_protocol, render_report

YAML = """\
protocol:
  id: TEST-001
  title: Unit test protocol
  revision: A
  date: 2026-12-01
  fictional: true
  purpose: Exercise every rule.
stages:
  - id: IQ
    title: Installation qualification
    items:
      - id: IQ-1
        description: Installed
        rule: {type: check}
        result: pass
      - id: IQ-2
        description: Calibrated
        rule: {type: check}
        result: fail
  - id: OQ
    title: Operational qualification
    items:
      - id: OQ-1
        description: All within
        settings: {temperature_C: 150}
        rule: {type: all_within, lsl: 0, usl: 3}
        data: {values: [1, 2, 3]}
      - id: OQ-2
        description: All within, tight
        rule: {type: all_within, usl: 2.5}
        data: {values: [1, 2, 3]}
      - id: OQ-3
        description: Mean
        rule: {type: mean_within, lsl: 1.9, usl: 2.1}
        data: {values: [1, 2, 3]}
      - id: OQ-4
        description: Ppk
        rule: {type: ppk_min, min: 0.6, lsl: 0, usl: 6}
        data: {values: [1, 3, 2, 4]}
      - id: OQ-5
        description: Ppk high bar
        rule: {type: ppk_min, min: 0.7, lsl: 0, usl: 6}
        data: {values: [1, 3, 2, 4]}
      - id: OQ-6
        description: Tolerance interval
        rule: {type: tolerance, lsl: 0, usl: 100, coverage: 0.9, confidence: 0.9}
        data: {file: data.csv, column: x}
  - id: PQ
    title: Performance qualification
    items:
      - id: PQ-1
        description: Zero-failure attribute run
        rule: {type: attribute, confidence: 0.95, reliability: 0.95}
        data: {n: 59, failures: 0}
      - id: PQ-2
        description: One short
        rule: {type: attribute, confidence: 0.95, reliability: 0.95}
        data: {n: 58, failures: 0}
"""
CSV = "x\n48\n50\n52\n49\n51\n"


def _write(tmp_path: Path, yaml_text: str = YAML, csv_text: str = CSV) -> Path:
    (tmp_path / "data.csv").write_text(csv_text, encoding="utf-8")
    path = tmp_path / "val.yaml"
    path.write_text(yaml_text, encoding="utf-8")
    return path


def test_rule_verdicts(tmp_path: Path) -> None:
    """Hand-derived verdicts.

    IQ-1 pass, IQ-2 fail (recorded). OQ-1: 1..3 in [0, 3] pass; OQ-2: 3 > 2.5 fail;
    OQ-3: mean 2 in [1.9, 2.1] pass. OQ-4/5: values 1, 3, 2, 4 with specs 0..6 have
    Ppk = 2.5 / (3 sqrt(5/3)) = 0.6455 (closed form), so min 0.6 passes and 0.7 fails.
    OQ-6: mean 50, s = sqrt(2.5) = 1.58, so the interval 50 +- k s lies far inside 0..100.
    PQ-1: success run, 59 >= ceil(ln 0.05 / ln 0.95) = 59 pass; PQ-2: 58 < 59 fail.
    """
    results = {f"{r.stage}/{r.item}": r for r in evaluate(load(_write(tmp_path)))}
    expected = {
        "IQ/IQ-1": True,
        "IQ/IQ-2": False,
        "OQ/OQ-1": True,
        "OQ/OQ-2": False,
        "OQ/OQ-3": True,
        "OQ/OQ-4": True,
        "OQ/OQ-5": False,
        "OQ/OQ-6": True,
        "PQ/PQ-1": True,
        "PQ/PQ-2": False,
    }
    assert {k: r.passed for k, r in results.items()} == expected
    assert results["OQ/OQ-4"].observed == f"Ppk {2.5 / (3 * math.sqrt(5 / 3)):.3f}"
    assert "n >= 59" in results["PQ/PQ-1"].criterion


def test_tolerance_bounds_closed_form(tmp_path: Path) -> None:
    """One-sided tolerance with only an upper limit: the bound is mean + k1 s; for 48..52
    (mean 50, s = sqrt(2.5)) with k1 from procval.sampling it must be printed, and the item
    must fail when the limit sits just below it."""
    from procval.sampling import k_one_sided

    k = k_one_sided(5, 0.9, 0.9)
    upper = 50 + k * math.sqrt(2.5)
    text = YAML.replace("lsl: 0, usl: 100, coverage", f"usl: {upper - 0.01}, coverage")
    r = next(x for x in evaluate(load(_write(tmp_path, text))) if x.item == "OQ-6")
    assert not r.passed
    assert f"upper {upper:.4g}" in r.observed


def test_report_is_deterministic_and_hashed(tmp_path: Path) -> None:
    """Same inputs, same bytes. The per-file SHA-256 values are recomputed here with hashlib,
    and the data hash is SHA-256 of the sorted "name  digest" lines (definition)."""
    path = _write(tmp_path)
    plan = load(path)
    one = render_report(plan, evaluate(plan))
    two = render_report(load(path), evaluate(load(path)))
    assert one == two
    yaml_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    csv_sha = hashlib.sha256((tmp_path / "data.csv").read_bytes()).hexdigest()
    assert dict(plan.files) == {"val.yaml": yaml_sha, "data.csv": csv_sha}
    listing = f"data.csv  {csv_sha}\nval.yaml  {yaml_sha}\n"
    assert plan.data_hash == hashlib.sha256(listing.encode()).hexdigest()
    assert plan.data_hash in one
    assert f"procval {__version__}" in one
    assert "Overall: **FAIL**. 6 of 10 items" in one
    (tmp_path / "data.csv").write_text(CSV + "50\n", encoding="utf-8")
    assert load(path).data_hash != plan.data_hash


def test_protocol_has_criteria_and_no_results(tmp_path: Path) -> None:
    text = render_protocol(load(_write(tmp_path)))
    assert text.startswith("# Protocol: Unit test protocol")
    assert "every value in [0, 3]" in text
    assert "temperature_C 150" in text
    assert "Fictional example" in text
    assert "PASS" not in text and "FAIL" not in text


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("type: mean_within, lsl: 1.9, usl: 2.1", "type: mean_within", "lsl, usl"),
        ("type: check}\n        result: pass", "type: nonsense}", "rule.type"),
        ("file: data.csv", "file: missing.csv", "not found"),
        ("id: OQ-2", "id: OQ-1", "duplicate"),
        ("{n: 59, failures: 0}", "{n: 59}", "n: and failures:"),
    ],
)
def test_bad_files_are_rejected(tmp_path: Path, old: str, new: str, message: str) -> None:
    assert old in YAML
    with pytest.raises(ValueError, match=message):
        load(_write(tmp_path, YAML.replace(old, new, 1)))


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("{n: 59, failures: 0}", "{n: 59, failures: -3}", "failures must be"),
        ("{n: 59, failures: 0}", "{n: 59, failures: 60}", "failures must be"),
        ("{n: 59, failures: 0}", "{n: 0, failures: 0}", "n must be"),
        ("{n: 59, failures: 0}", "{n: 59.5, failures: 0}", "n must be"),
        ("{n: 59, failures: 0}", "{n: '59', failures: 0}", "n must be"),
        ("{n: 59, failures: 0}", "{n: 59, failures: true}", "failures must be"),
        ("reliability: 0.95}", "reliability: 0.95, max_failures: -1}", "max_failures"),
        ("min: 0.6, lsl: 0, usl: 6", "lsl: 0, usl: 6", "rule.min is required"),
        ("min: 0.6, lsl: 0, usl: 6", "min: high, lsl: 0, usl: 6", "rule.min must be a number"),
        ("min: 0.6, lsl: 0, usl: 6", "minimum: 0.6, lsl: 0, usl: 6", "unknown rule key"),
        ("{values: [1, 3, 2, 4]}", "{values: [1, null, 2, 4]}", "values must be numbers"),
        ("{values: [1, 3, 2, 4]}", "{values: [1, two, 2, 4]}", "values must be numbers"),
        ("{values: [1, 3, 2, 4]}", "{values: 5}", "values must be a list"),
        ("{values: [1, 3, 2, 4]}", "{values: [1, .nan, 2, 4]}", "finite"),
        ("min: 0.6, lsl: 0, usl: 6", "min: 0.6, lsl: 0, usl: 6, lower_bound: maybe", "true or"),
        ("min: 0.6, lsl: 0, usl: 6", "min: 0.6, lsl: 0, usl: 6, confidence: 1.5", "confidence"),
        ("coverage: 0.9, confidence: 0.9", "coverage: 2, confidence: 0.9", "coverage"),
        ("type: all_within, lsl: 0, usl: 3", "type: all_within, lsl: '0', usl: 3", "rule.lsl"),
        ("rule: {type: check}\n        result: pass", "rule: {type: check, min: 1}", "unknown"),
        ("rule: {type: check}\n        result: pass", "rule: check", "rule must be a mapping"),
    ],
)
def test_bad_rule_values_are_rejected(tmp_path: Path, old: str, new: str, message: str) -> None:
    """Impossible or mistyped rule settings and evidence fail at load with a clear message,
    rather than evaluating to a verdict (the review found failures: -3 reported PASS)."""
    assert old in YAML
    with pytest.raises(ValueError, match=message):
        load(_write(tmp_path, YAML.replace(old, new, 1)))


def test_cpk_min_subgroup_size_is_checked(tmp_path: Path) -> None:
    text = YAML.replace(
        "rule: {type: ppk_min, min: 0.6, lsl: 0, usl: 6}",
        "rule: {type: cpk_min, min: 0.6, lsl: 0, usl: 6, subgroup_size: 0}",
        1,
    )
    with pytest.raises(ValueError, match="subgroup_size"):
        load(_write(tmp_path, text))


def test_cpk_min_lower_bound_is_refused(tmp_path: Path) -> None:
    """A lower confidence bound needs an interval; none is offered for within-sigma Cpk."""
    text = YAML.replace(
        "rule: {type: ppk_min, min: 0.6, lsl: 0, usl: 6}",
        "rule: {type: cpk_min, min: 0.6, lsl: 0, usl: 6, lower_bound: true}",
        1,
    )
    with pytest.raises(ValueError, match="ppk_min only"):
        load(_write(tmp_path, text))


def test_header_carries_the_disclaimer(tmp_path: Path) -> None:
    plan = load(_write(tmp_path))
    for text in (render_protocol(plan), render_report(plan, evaluate(plan))):
        head = "\n".join(text.splitlines()[:4])
        assert "Not regulatory advice" in head
