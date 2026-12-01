"""Command line interface: ``procval capability`` and ``procval chart`` over CSV input.

Output is plain text by default and JSON with ``--json``. Point indices are 0-based, counted
over data rows (or subgroups) in file order. Not regulatory advice.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import asdict
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import typer

from procval import __version__
from procval._csvio import column, floats, read_columns
from procval.capability import CapabilityReport, Interval, SigmaMethod, capability
from procval.control import (
    NELSON_RULES,
    WESTERN_ELECTRIC_RULES,
    Chart,
    apply_rules,
    c_chart,
    imr_chart,
    np_chart,
    p_chart,
    u_chart,
    xbar_r_chart,
    xbar_s_chart,
)
from procval.control.rules import Rule

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Statistics for manufacturing process validation. Not regulatory advice.",
)


class SigmaMethodOption(StrEnum):
    """Within-sigma estimators offered on the command line."""

    moving_range = "moving-range"
    range = "range"
    stddev = "stddev"


_SIGMA: dict[SigmaMethodOption, SigmaMethod] = {
    SigmaMethodOption.moving_range: "moving-range",
    SigmaMethodOption.range: "range",
    SigmaMethodOption.stddev: "stddev",
}


class ChartType(StrEnum):
    """Chart types offered on the command line."""

    xbar_r = "xbar-r"
    xbar_s = "xbar-s"
    imr = "imr"
    p = "p"
    np = "np"
    c = "c"
    u = "u"


class RuleSet(StrEnum):
    """Run-rule sets offered on the command line."""

    none = "none"
    we = "we"
    nelson = "nelson"
    both = "both"


def _fail(message: str) -> typer.Exit:
    typer.echo(f"error: {message}", err=True)
    return typer.Exit(code=2)


def _version(value: bool) -> None:
    if value:
        typer.echo(f"procval {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version, is_eager=True, help="Print the version."),
    ] = False,
) -> None:
    """Statistics for manufacturing process validation. Not regulatory advice."""


def _fmt(value: float | None, digits: int = 4) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _fmt_ci(ci: Interval | None) -> str:
    return "" if ci is None else f"[{ci.lower:.4f}, {ci.upper:.4f}]"


def _capability_text(rep: CapabilityReport, name: str) -> str:
    lines = [
        f"procval {__version__} capability: column {name!r}, n = {rep.n}",
        f"LSL {_fmt(rep.lsl)}  USL {_fmt(rep.usl)}  target {_fmt(rep.target)}",
        f"mean {rep.mean:.6g}  sigma within {rep.sigma_within:.6g}  "
        f"sigma overall {rep.sigma_overall:.6g}",
        "",
        f"{'index':<6}{'value':>9}  {round(rep.cpk_ci.confidence * 100)}% interval",
    ]
    for label, value, ci in (
        ("Cp", rep.cp, rep.cp_ci),
        ("Cpk", rep.cpk, rep.cpk_ci),
        ("Pp", rep.pp, rep.pp_ci),
        ("Ppk", rep.ppk, rep.ppk_ci),
        ("Cpm", rep.cpm, rep.cpm_ci),
    ):
        lines.append(f"{label:<6}{_fmt(value):>9}  {_fmt_ci(ci)}")
    if rep.normality is not None:
        verdict = "not rejected" if rep.normality.normal else "REJECTED"
        lines.append("")
        lines.append(
            f"normality ({rep.normality.method}): W = {rep.normality.statistic:.4f}, "
            f"p = {rep.normality.p_value:.4g}, {verdict} at alpha {rep.normality.alpha}"
        )
    lines.append("Intervals: Cp, Pp chi-square; Cpk, Ppk Bissell (1990); Cpm Boyles (1991).")
    return "\n".join(lines)


@app.command("capability")
def capability_command(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="CSV file.")],
    column_name: Annotated[str, typer.Option("--column", "-c", help="Column to analyse.")],
    lsl: Annotated[float | None, typer.Option(help="Lower specification limit.")] = None,
    usl: Annotated[float | None, typer.Option(help="Upper specification limit.")] = None,
    target: Annotated[float | None, typer.Option(help="Target for Cpm (default midpoint).")] = None,
    subgroup_size: Annotated[
        int, typer.Option(help="Consecutive rows per subgroup for within sigma.")
    ] = 1,
    sigma_method: Annotated[
        SigmaMethodOption | None, typer.Option(help="Within-sigma estimator.")
    ] = None,
    alpha: Annotated[float, typer.Option(help="1 - confidence for the intervals.")] = 0.05,
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON.")] = False,
) -> None:
    """Capability and performance indices (Cp, Cpk, Pp, Ppk, Cpm) with intervals."""
    try:
        data = floats(column(read_columns(path), column_name), column_name)
        method = None if sigma_method is None else _SIGMA[sigma_method]
        rep = capability(data, lsl, usl, target, subgroup_size, method, alpha)
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    if as_json:
        out = {"procval_version": __version__, "column": column_name, **asdict(rep)}
        typer.echo(json.dumps(out, indent=2))
    else:
        typer.echo(_capability_text(rep, column_name))


def _subgroup_matrix(
    cols: dict[str, list[str]],
    value_name: str,
    subgroup_column: str | None,
    subgroup_size: int | None,
) -> np.ndarray[Any, np.dtype[np.float64]]:
    values = floats(column(cols, value_name), value_name)
    if subgroup_column is not None:
        keys = column(cols, subgroup_column)
        order: dict[str, list[float]] = {}
        for key, value in zip(keys, values, strict=True):
            order.setdefault(key, []).append(float(value))
        sizes = {len(v) for v in order.values()}
        if len(sizes) != 1:
            raise ValueError(f"subgroups have unequal sizes {sorted(sizes)}")
        return np.array(list(order.values()), dtype=np.float64)
    if subgroup_size is None or subgroup_size < 2:
        raise ValueError("give --subgroup-column or --subgroup-size of at least 2")
    if values.size % subgroup_size:
        raise ValueError("row count is not a multiple of --subgroup-size")
    return values.reshape(-1, subgroup_size)


def _sizes(
    cols: dict[str, list[str]], size_column: str | None, size: float | None
) -> np.ndarray[Any, np.dtype[np.float64]] | float:
    if size_column is not None:
        return floats(column(cols, size_column), size_column)
    if size is None:
        raise ValueError("this chart needs --size-column or --size")
    return size


def _scalar_or_list(arr: np.ndarray[Any, np.dtype[np.float64]]) -> float | list[float]:
    if arr.size and np.all(arr == arr[0]):
        return float(arr[0])
    return [float(v) for v in arr]


def _rule_sets(rules: RuleSet) -> dict[str, Rule]:
    chosen: dict[str, Rule] = {}
    if rules in (RuleSet.we, RuleSet.both):
        chosen.update(WESTERN_ELECTRIC_RULES)
    if rules in (RuleSet.nelson, RuleSet.both):
        chosen.update(NELSON_RULES)
    return chosen


def _chart_record(chart: Chart, rules: dict[str, Rule]) -> dict[str, Any]:
    return {
        "name": chart.name,
        "baseline": chart.baseline,
        "center": _scalar_or_list(chart.center),
        "lcl": _scalar_or_list(chart.lcl),
        "ucl": _scalar_or_list(chart.ucl),
        "values": [float(v) for v in chart.values],
        "out_of_limits": chart.out_of_limits(),
        "rules": apply_rules(rules, chart.values, chart.center, chart.sigma) if rules else {},
    }


def _limit_text(value: float | list[float]) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    return f"varies ({min(value):.6g} to {max(value):.6g})"


def _chart_text(records: list[dict[str, Any]], kind: str) -> str:
    lines = [f"procval {__version__} chart {kind} (indices are 0-based)"]
    for rec in records:
        lines.append("")
        lines.append(
            f"{rec['name']} chart: {len(rec['values'])} points, limits from the first "
            f"{rec['baseline']}"
        )
        lines.append(
            f"  CL {_limit_text(rec['center'])}  LCL {_limit_text(rec['lcl'])}  "
            f"UCL {_limit_text(rec['ucl'])}"
        )
        beyond = rec["out_of_limits"]
        lines.append(f"  beyond limits: {beyond if beyond else 'none'}")
        for rule, hits in rec["rules"].items():
            if hits:
                lines.append(f"  {rule}: {hits}")
        quiet = [rule for rule, hits in rec["rules"].items() if not hits]
        if quiet:
            lines.append(f"  no signal: {', '.join(quiet)}")
    return "\n".join(lines)


@app.command("chart")
def chart_command(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="CSV file.")],
    kind: Annotated[ChartType, typer.Option("--type", "-t", help="Chart type.")],
    column_name: Annotated[
        str, typer.Option("--column", "-c", help="Measurements, defectives or defect counts.")
    ],
    subgroup_column: Annotated[
        str | None, typer.Option(help="Column naming each row's subgroup (Xbar charts).")
    ] = None,
    subgroup_size: Annotated[
        int | None, typer.Option(help="Consecutive rows per subgroup (Xbar charts).")
    ] = None,
    size_column: Annotated[
        str | None, typer.Option(help="Column of sample sizes or units (p, np, u).")
    ] = None,
    size: Annotated[float | None, typer.Option(help="Constant sample size (p, np, u).")] = None,
    baseline: Annotated[
        int | None, typer.Option(help="Leading subgroups or points used for the limits.")
    ] = None,
    rules: Annotated[RuleSet, typer.Option(help="Run rules to apply.")] = RuleSet.we,
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON.")] = False,
) -> None:
    """Control chart limits, points beyond them and run-rule signals."""
    try:
        cols = read_columns(path)
        charts: list[Chart]
        if kind in (ChartType.xbar_r, ChartType.xbar_s):
            matrix = _subgroup_matrix(cols, column_name, subgroup_column, subgroup_size)
            build: Callable[..., tuple[Chart, Chart]] = (
                xbar_r_chart if kind is ChartType.xbar_r else xbar_s_chart
            )
            charts = list(build(matrix, baseline))
        else:
            values = floats(column(cols, column_name), column_name)
            if kind is ChartType.imr:
                charts = list(imr_chart(values, baseline))
            elif kind is ChartType.c:
                charts = [c_chart(values, baseline)]
            elif kind is ChartType.p:
                charts = [p_chart(values, _sizes(cols, size_column, size), baseline)]
            elif kind is ChartType.u:
                charts = [u_chart(values, _sizes(cols, size_column, size), baseline)]
            else:
                n = _sizes(cols, size_column, size)
                if not isinstance(n, float):
                    if not np.all(n == n[0]):
                        raise ValueError("an np chart needs a constant sample size")
                    n = float(n[0])
                charts = [np_chart(values, n, baseline)]
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    chosen = _rule_sets(rules)
    records = [_chart_record(c, chosen) for c in charts]
    if as_json:
        out = {"procval_version": __version__, "chart": kind.value, "charts": records}
        typer.echo(json.dumps(out, indent=2, allow_nan=False, default=_json_default))
    else:
        typer.echo(_chart_text(records, kind.value))


def _json_default(obj: object) -> object:
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    raise TypeError(f"cannot serialise {type(obj).__name__}")
