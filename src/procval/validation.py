"""IQ/OQ/PQ protocols and reports as Markdown from a YAML description.

A validation file names the protocol, then lists stages (IQ, OQ, PQ or any others), each with
items. An item carries an acceptance rule and, for a report, its evidence: a recorded result
for a check, a column of measurements, or attribute counts. :func:`load` reads and checks the
file and hashes it with every data file it names; :func:`evaluate` applies each rule;
:func:`render_protocol` and :func:`render_report` write Markdown. Output is deterministic: the
same inputs give the same bytes, with no timestamps (a ``date`` in the file is printed as
given).

Rules (``rule.type``):

==================== ======================================================================
``check``            the recorded ``result`` is ``pass`` (IQ-style yes/no checks)
``all_within``       every value lies in ``[lsl, usl]`` (either limit may be omitted)
``mean_within``      the sample mean lies in ``[lsl, usl]``
``ppk_min``          Ppk (overall sigma) is at least ``min``; with ``lower_bound: true`` its
                     lower confidence bound (Bissell, at ``confidence``) must be
``cpk_min``          Cpk (within sigma, ``subgroup_size`` consecutive values per subgroup)
                     is at least ``min``; ``lower_bound`` as for ``ppk_min``
``tolerance``        the normal tolerance interval ``xbar +- k s`` (one-sided when only one
                     limit is given) at ``coverage`` and ``confidence`` lies inside the limits
``attribute``        ``failures`` out of ``n`` is at most ``max_failures``, and ``n`` is at
                     least the sample size that demonstrates ``reliability`` at
                     ``confidence`` with that many failures (:mod:`procval.sampling`)
==================== ======================================================================

Not regulatory advice. A report from this module is a calculation record. It does not make a
process validated, and it does not replace validated software, review or approval in a
regulated quality system.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import yaml

from procval import __version__
from procval._csvio import column, floats, read_columns
from procval.capability import capability, cpk_interval
from procval.sampling import (
    demonstrated_reliability,
    k_one_sided,
    k_two_sided,
    reliability_sample_size,
)

__all__ = [
    "RULES",
    "Item",
    "ItemResult",
    "Plan",
    "Stage",
    "evaluate",
    "load",
    "render_protocol",
    "render_report",
]

FloatArray = npt.NDArray[np.float64]
RULES = (
    "check",
    "all_within",
    "mean_within",
    "ppk_min",
    "cpk_min",
    "tolerance",
    "attribute",
)
_NUMERIC_RULES = {"all_within", "mean_within", "ppk_min", "cpk_min", "tolerance"}


@dataclass(frozen=True, slots=True)
class Item:
    """One acceptance item: its rule, settings and evidence."""

    id: str
    description: str
    rule: dict[str, Any]
    settings: dict[str, Any] = field(default_factory=dict)
    result: str | None = None
    values: FloatArray | None = None
    source: str | None = None
    counts: tuple[int, int] | None = None


@dataclass(frozen=True, slots=True)
class Stage:
    """A stage of the protocol (for example IQ, OQ or PQ)."""

    id: str
    title: str
    items: tuple[Item, ...]


@dataclass(frozen=True, slots=True)
class Plan:
    """A loaded validation file with the SHA-256 of every input."""

    meta: dict[str, Any]
    stages: tuple[Stage, ...]
    files: tuple[tuple[str, str], ...]

    @property
    def data_hash(self) -> str:
        """SHA-256 over the sorted ``name  sha256`` lines of every input file."""
        lines = "".join(f"{name}  {digest}\n" for name, digest in sorted(self.files))
        return hashlib.sha256(lines.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class ItemResult:
    """The outcome of one item: pass or fail, the observed statistic and the criterion."""

    stage: str
    item: str
    passed: bool
    observed: str
    criterion: str
    n: int | None = None


def _fail(where: str, message: str) -> ValueError:
    return ValueError(f"{where}: {message}")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _num(rule: Mapping[str, Any], key: str, where: str) -> float | None:
    value = rule.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise _fail(where, f"rule.{key} must be a number")
    return float(value)


def _limits(rule: Mapping[str, Any], where: str) -> tuple[float | None, float | None]:
    lsl, usl = _num(rule, "lsl", where), _num(rule, "usl", where)
    if lsl is None and usl is None:
        raise _fail(where, "the rule needs lsl, usl or both")
    if lsl is not None and usl is not None and not usl > lsl:
        raise _fail(where, "usl must be greater than lsl")
    return lsl, usl


def _load_item(raw: Any, stage: str, base: Path, files: dict[str, str]) -> Item:
    if not isinstance(raw, dict):
        raise _fail(stage, "each item must be a mapping")
    item_id = str(raw.get("id", ""))
    where = f"{stage}/{item_id or '?'}"
    if not item_id:
        raise _fail(where, "item needs an id")
    rule = raw.get("rule")
    if not isinstance(rule, dict) or rule.get("type") not in RULES:
        raise _fail(where, f"rule.type must be one of {', '.join(RULES)}")
    kind = rule["type"]
    settings = raw.get("settings") or {}
    if not isinstance(settings, dict):
        raise _fail(where, "settings must be a mapping")
    values = None
    source = None
    counts = None
    result = raw.get("result")
    if kind in _NUMERIC_RULES:
        _limits(rule, where)
        data = raw.get("data")
        if isinstance(data, dict) and "values" in data:
            values = np.asarray([float(v) for v in data["values"]], dtype=np.float64)
            source = "inline"
        elif isinstance(data, dict) and "file" in data and "column" in data:
            rel = str(data["file"])
            path = (base / rel).resolve()
            if not path.is_file():
                raise _fail(where, f"data file {rel!r} not found")
            files.setdefault(rel, _sha256(path.read_bytes()))
            values = floats(column(read_columns(path), str(data["column"])), str(data["column"]))
            source = f"{rel}, column {data['column']}"
        elif data is not None:
            raise _fail(where, "data needs either values: [...] or file: and column:")
        if values is not None and values.size < 2:
            raise _fail(where, "at least two values are needed")
    elif kind == "attribute":
        for key in ("confidence", "reliability"):
            v = _num(rule, key, where)
            if v is None or not 0 < v < 1:
                raise _fail(where, f"rule.{key} must be in (0, 1)")
        data = raw.get("data")
        if data is not None:
            if not isinstance(data, dict) or "n" not in data or "failures" not in data:
                raise _fail(where, "attribute data needs n: and failures:")
            counts = (int(data["n"]), int(data["failures"]))
    if result is not None:
        result = str(result).lower()
        if kind != "check" or result not in ("pass", "fail"):
            raise _fail(where, "result: pass or fail belongs to a check item only")
    return Item(
        id=item_id,
        description=str(raw.get("description", "")),
        rule=dict(rule),
        settings=dict(settings),
        result=result,
        values=values,
        source=source,
        counts=counts,
    )


def load(path: Path) -> Plan:
    """Read and check a validation YAML file; data file paths are relative to it."""
    raw_bytes = path.read_bytes()
    doc = yaml.safe_load(raw_bytes)
    if not isinstance(doc, dict):
        raise _fail(str(path), "expected a mapping at the top level")
    meta = doc.get("protocol")
    if not isinstance(meta, dict) or "id" not in meta or "title" not in meta:
        raise _fail(str(path), "protocol: needs id: and title:")
    stages_raw = doc.get("stages")
    if not isinstance(stages_raw, list) or not stages_raw:
        raise _fail(str(path), "stages: must be a non-empty list")
    files: dict[str, str] = {path.name: _sha256(raw_bytes)}
    stages = []
    seen: set[str] = set()
    for st in stages_raw:
        if not isinstance(st, dict) or "id" not in st or not isinstance(st.get("items"), list):
            raise _fail(str(path), "each stage needs id: and items:")
        sid = str(st["id"])
        items = tuple(_load_item(it, sid, path.parent, files) for it in st["items"])
        for it in items:
            key = f"{sid}/{it.id}"
            if key in seen:
                raise _fail(key, "duplicate item id")
            seen.add(key)
        stages.append(Stage(sid, str(st.get("title", sid)), items))
    return Plan(dict(meta), tuple(stages), tuple(sorted(files.items())))


def _g(x: float) -> str:
    return f"{x:.4g}"


def _range_text(lsl: float | None, usl: float | None) -> str:
    if lsl is None:
        return f"<= {_g(usl)}" if usl is not None else ""
    if usl is None:
        return f">= {_g(lsl)}"
    return f"in [{_g(lsl)}, {_g(usl)}]"


def criterion_text(rule: Mapping[str, Any]) -> str:
    """The acceptance criterion of a rule in words."""
    kind = rule["type"]
    lsl, usl = rule.get("lsl"), rule.get("usl")
    lim = _range_text(lsl, usl) if kind in _NUMERIC_RULES else ""
    conf = rule.get("confidence", 0.95)
    if kind == "check":
        return "recorded result is pass"
    if kind == "all_within":
        return f"every value {lim}"
    if kind == "mean_within":
        return f"mean {lim}"
    if kind in ("ppk_min", "cpk_min"):
        name = "Ppk" if kind == "ppk_min" else "Cpk"
        bound = f" (lower {_g(100 * conf)}% bound)" if rule.get("lower_bound") else ""
        sub = f", subgroups of {rule.get('subgroup_size', 1)}" if kind == "cpk_min" else ""
        return f"{name}{bound} >= {_g(rule['min'])}, specs {lim}{sub}"
    if kind == "tolerance":
        cov = rule.get("coverage", 0.99)
        return (
            f"normal tolerance interval ({_g(100 * cov)}% coverage, {_g(100 * conf)}% "
            f"confidence) {lim}"
        )
    f = int(rule.get("max_failures", 0))
    return (
        f"at most {f} failures, reliability {_g(100 * rule['reliability'])}% at "
        f"{_g(100 * rule['confidence'])}% confidence (n >= "
        f"{reliability_sample_size(rule['confidence'], rule['reliability'], f)})"
    )


def _within(x: float, lsl: float | None, usl: float | None) -> bool:
    return (lsl is None or x >= lsl) and (usl is None or x <= usl)


def _evaluate_item(stage: str, item: Item) -> ItemResult:
    rule = item.rule
    kind = rule["type"]
    crit = criterion_text(rule)
    where = f"{stage}/{item.id}"
    if kind == "check":
        if item.result is None:
            raise _fail(where, "no recorded result")
        return ItemResult(stage, item.id, item.result == "pass", item.result, crit)
    if kind == "attribute":
        if item.counts is None:
            raise _fail(where, "no attribute data")
        n, f = item.counts
        c, r = float(rule["confidence"]), float(rule["reliability"])
        max_f = int(rule.get("max_failures", 0))
        need = reliability_sample_size(c, r, max_f)
        ok = f <= max_f and n >= need
        shown = demonstrated_reliability(n, f, c) if 0 <= f < n else 0.0
        obs = f"{f} failures in {n}; reliability >= {100 * shown:.2f}% at {_g(100 * c)}%"
        return ItemResult(stage, item.id, ok, obs, crit, n)
    if item.values is None:
        raise _fail(where, "no data")
    x = item.values
    n = int(x.size)
    lsl, usl = _limits(rule, where)
    mean = float(x.mean())
    s = float(x.std(ddof=1))
    conf = float(rule.get("confidence", 0.95))
    if kind == "all_within":
        ok = bool(np.all([_within(float(v), lsl, usl) for v in x]))
        obs = f"min {_g(float(x.min()))}, max {_g(float(x.max()))}"
        return ItemResult(stage, item.id, ok, obs, crit, n)
    if kind == "mean_within":
        return ItemResult(stage, item.id, _within(mean, lsl, usl), f"mean {_g(mean)}", crit, n)
    if kind in ("ppk_min", "cpk_min"):
        sub = int(rule.get("subgroup_size", 1)) if kind == "cpk_min" else 1
        rep = capability(x, lsl, usl, subgroup_size=sub)
        value = rep.ppk if kind == "ppk_min" else rep.cpk
        name = "Ppk" if kind == "ppk_min" else "Cpk"
        if rule.get("lower_bound"):
            # Two-sided interval at 1 - 2(1 - C) has lower end = one-sided C lower bound.
            lower = cpk_interval(value, n, 2 * (1 - conf)).lower
            ok = lower >= float(rule["min"])
            obs = f"{name} {value:.3f}, lower {_g(100 * conf)}% bound {lower:.3f}"
        else:
            ok = value >= float(rule["min"])
            obs = f"{name} {value:.3f}"
        return ItemResult(stage, item.id, ok, obs, crit, n)
    cov = float(rule.get("coverage", 0.99))
    if lsl is not None and usl is not None:
        k = k_two_sided(n, cov, conf)
        lo, hi = mean - k * s, mean + k * s
    else:
        k = k_one_sided(n, cov, conf)
        lo = mean - k * s if lsl is not None else -math.inf
        hi = mean + k * s if usl is not None else math.inf
    ok = (lsl is None or lo >= lsl) and (usl is None or hi <= usl)
    bounds = [
        f"lower {_g(lo)}" if lsl is not None else "",
        f"upper {_g(hi)}" if usl is not None else "",
    ]
    obs = f"k {k:.4f}; " + ", ".join(b for b in bounds if b)
    return ItemResult(stage, item.id, ok, obs, crit, n)


def evaluate(plan: Plan) -> list[ItemResult]:
    """Apply every item's rule. Raises ``ValueError`` when an item has no evidence."""
    return [_evaluate_item(st.id, it) for st in plan.stages for it in st.items]


def _cell(text: object) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _settings_text(settings: Mapping[str, Any]) -> str:
    return ", ".join(f"{k} {v}" for k, v in settings.items()) or "-"


def _header(plan: Plan, kind: str) -> list[str]:
    m = plan.meta
    lines = [f"# {kind}: {_cell(m['title'])}", ""]
    rows = [("Protocol", m["id"])]
    for key in ("revision", "date", "process", "equipment"):
        if key in m:
            rows.append((key.capitalize(), m[key]))
    lines += ["| Field | Value |", "|---|---|"]
    lines += [f"| {k} | {_cell(v)} |" for k, v in rows]
    for key in ("purpose", "scope"):
        if key in m:
            lines += ["", f"## {key.capitalize()}", "", str(m[key]).strip()]
    if m.get("fictional"):
        lines += ["", "> Fictional example. No real process, product or company."]
    return lines


def _footer(plan: Plan) -> list[str]:
    lines = [
        "",
        "## Inputs and software",
        "",
        f"Generated by procval {__version__}. Data hash (SHA-256 over the input list below): "
        f"`{plan.data_hash}`",
        "",
        "| File | SHA-256 |",
        "|---|---|",
    ]
    lines += [f"| {_cell(name)} | `{digest}` |" for name, digest in plan.files]
    lines += [
        "",
        "This document is a calculation record produced by software. It is not regulatory "
        "advice and does not replace review and approval under the user's quality system.",
    ]
    return lines


def render_protocol(plan: Plan) -> str:
    """Markdown protocol: every stage and item with its settings and acceptance criterion."""
    lines = _header(plan, "Protocol")
    for st in plan.stages:
        lines += ["", f"## {st.id}: {_cell(st.title)}", ""]
        lines += ["| Item | Description | Settings | Acceptance criterion |", "|---|---|---|---|"]
        for it in st.items:
            lines.append(
                f"| {_cell(it.id)} | {_cell(it.description)} | "
                f"{_cell(_settings_text(it.settings))} | {_cell(criterion_text(it.rule))} |"
            )
    lines += _footer(plan)
    return "\n".join(lines) + "\n"


def render_report(plan: Plan, results: list[ItemResult]) -> str:
    """Markdown report: each item's evidence, observed statistic, criterion and verdict."""
    lines = _header(plan, "Report")
    failed = [r for r in results if not r.passed]
    verdict = "PASS" if not failed else "FAIL"
    lines += [
        "",
        "## Summary",
        "",
        f"Overall: **{verdict}**. {len(results) - len(failed)} of {len(results)} items met "
        "their acceptance criteria.",
    ]
    if failed:
        lines += ["", "Items that failed: " + ", ".join(f"{r.stage}/{r.item}" for r in failed)]
    by_key = {(r.stage, r.item): r for r in results}
    for st in plan.stages:
        lines += ["", f"## {st.id}: {_cell(st.title)}", ""]
        lines += [
            "| Item | Description | Settings | Evidence | n | Observed | Criterion | Result |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for it in st.items:
            r = by_key[(st.id, it.id)]
            evidence = it.source or ("recorded" if it.result else "counts")
            lines.append(
                f"| {_cell(it.id)} | {_cell(it.description)} | "
                f"{_cell(_settings_text(it.settings))} | {_cell(evidence)} | "
                f"{'' if r.n is None else r.n} | {_cell(r.observed)} | {_cell(r.criterion)} | "
                f"{'pass' if r.passed else '**FAIL**'} |"
            )
    lines += _footer(plan)
    return "\n".join(lines) + "\n"
