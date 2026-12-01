"""Command line interface: ``capability``, ``chart``, ``grr``, ``plan`` and ``report``.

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
import yaml

from procval import __version__
from procval._csvio import column, floats, read_columns
from procval.capability import CapabilityReport, Interval, SigmaMethod, capability
from procval.control import (
    DISPERSION_CHARTS,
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
from procval.msa import GaugeRR, grr_anova, grr_array, grr_average_range
from procval.sampling import (
    demonstrated_reliability,
    lot_defectives,
    oc_binomial,
    oc_hypergeometric,
    reliability_sample_size,
    single_sampling_plan,
    tolerance_sample_size,
)
from procval.validation import evaluate, load, render_protocol, render_report

_EXIT_HELP = (
    "Exit status: 0 success; 1 the report found items that failed their acceptance criteria; "
    "2 a usage, input or load error (bad option, unreadable or invalid file, data the method "
    "cannot use)."
)

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    rich_markup_mode=None,
    help="Statistics for manufacturing process validation. Not regulatory advice.",
    epilog=_EXIT_HELP,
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
        f"{'index':<6}{'value':>9}  {round(rep.ppk_ci.confidence * 100)}% interval",
    ]
    for label, value, ci in (
        ("Cp", rep.cp, rep.cp_ci),
        ("Cpk", rep.cpk, rep.cpk_ci),
        ("Pp", rep.pp, rep.pp_ci),
        ("Ppk", rep.ppk, rep.ppk_ci),
        ("Cpm", rep.cpm, rep.cpm_ci),
    ):
        within = label in ("Cp", "Cpk") and value is not None
        shown = "not provided (within sigma)" if within else _fmt_ci(ci)
        lines.append(f"{label:<6}{_fmt(value):>9}  {shown}".rstrip())
    if rep.normality is not None:
        verdict = "not rejected" if rep.normality.normal else "REJECTED"
        lines.append("")
        lines.append(
            f"normality ({rep.normality.method}): W = {rep.normality.statistic:.4f}, "
            f"p = {rep.normality.p_value:.4g}, {verdict} at alpha {rep.normality.alpha}"
        )
    lines.append("Intervals: Pp chi-square (exact); Ppk Bissell (1990); Cpm Boyles (1991).")
    lines.append(
        "Cp and Cpk use the within sigma; no interval is given because the chi-square degrees "
        "of freedom the intervals assume do not apply to it."
    )
    return "\n".join(lines)


@app.command("capability")
def capability_command(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="CSV file.")],
    column_name: Annotated[str, typer.Option("--column", "-c", help="Column to analyse.")],
    lsl: Annotated[float | None, typer.Option(help="Lower specification limit.")] = None,
    usl: Annotated[float | None, typer.Option(help="Upper specification limit.")] = None,
    target: Annotated[
        float | None, typer.Option(help="Target for Cpm; only the midpoint is accepted.")
    ] = None,
    subgroup_size: Annotated[
        int, typer.Option(help="Consecutive rows per subgroup for within sigma.")
    ] = 1,
    sigma_method: Annotated[
        SigmaMethodOption | None, typer.Option(help="Within-sigma estimator.")
    ] = None,
    alpha: Annotated[float, typer.Option(help="1 - confidence for the intervals.")] = 0.05,
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON.")] = False,
) -> None:
    """Capability and performance indices (Cp, Cpk, Pp, Ppk, Cpm).

    Confidence intervals are given for Pp, Ppk and Cpm (overall sigma) only.
    """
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


class DispersionRules(StrEnum):
    """Which run rules the R, S and MR charts get."""

    test1 = "test1"
    all = "all"


# Test 1 (one point beyond 3 sigma) in each rule set; the only rule applied to a dispersion
# chart by default.
_TEST_1 = ("WE1", "N1")


def _rules_for(
    chart: Chart, chosen: dict[str, Rule], dispersion: DispersionRules
) -> dict[str, Rule]:
    if chart.name in DISPERSION_CHARTS and dispersion is DispersionRules.test1:
        return {k: v for k, v in chosen.items() if k in _TEST_1}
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
        "dispersion": chart.name in DISPERSION_CHARTS,
    }


def _limit_text(value: float | list[float]) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    return f"varies ({min(value):.6g} to {max(value):.6g})"


def _chart_text(records: list[dict[str, Any]], kind: str, dispersion: DispersionRules) -> str:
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
        if rec["dispersion"] and rec["rules"] and dispersion is DispersionRules.test1:
            lines.append("  run rules: test 1 only on a dispersion chart (--dispersion-rules all)")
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
    dispersion_rules: Annotated[
        DispersionRules,
        typer.Option(
            help="Rules for R, S and MR charts: test1 (beyond 3 sigma only, default) or all. "
            "The zone and run rules raise false alarms on these skewed statistics."
        ),
    ] = DispersionRules.test1,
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
        for c in charts:
            if not np.all(c.sigma > 0):
                raise ValueError(
                    f"{c.name} chart: the baseline has no variation (sigma of the plotted "
                    "statistic is zero), so its limits and run rules are undefined"
                )
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    chosen = _rule_sets(rules)
    records = [_chart_record(c, _rules_for(c, chosen, dispersion_rules)) for c in charts]
    if as_json:
        out = {"procval_version": __version__, "chart": kind.value, "charts": records}
        typer.echo(json.dumps(out, indent=2, allow_nan=False, default=_json_default))
    else:
        typer.echo(_chart_text(records, kind.value, dispersion_rules))


def _json_default(obj: object) -> object:
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    raise TypeError(f"cannot serialise {type(obj).__name__}")


class GrrMethod(StrEnum):
    """Gauge R&R estimators offered on the command line."""

    anova = "anova"
    average_range = "average-range"
    both = "both"


class InteractionOption(StrEnum):
    """How the ANOVA method treats the part-by-operator interaction."""

    auto = "auto"
    include = "include"
    exclude = "exclude"


def _grr_record(res: GaugeRR) -> dict[str, Any]:
    comps = res.components()
    pct_tol = res.pct_tolerance()
    rows = [
        {
            "source": name,
            "variance": var,
            "sd": math.sqrt(var),
            "study_variation": res.study_multiplier * math.sqrt(var),
            "pct_contribution": res.pct_contribution()[name],
            "pct_study_variation": res.pct_study_variation()[name],
            "pct_tolerance": None if pct_tol is None else pct_tol[name],
        }
        for name, var in comps.items()
    ]
    return {
        "method": res.method,
        "parts": res.n_parts,
        "operators": res.n_operators,
        "trials": res.n_trials,
        "interaction_included": res.interaction_included,
        "components": rows,
        "ndc": res.ndc,
        "ndc_value": None if math.isinf(res.ndc_value) else res.ndc_value,
        "anova": [_finite(asdict(row)) for row in res.anova],
        "raw_variances": res.raw,
        "notes": list(res.notes),
    }


def _finite(record: dict[str, Any]) -> dict[str, Any]:
    """Replace NaN and infinite floats (not valid JSON) with None."""
    return {
        k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in record.items()
    }


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _grr_text(res: GaugeRR) -> str:
    title = "ANOVA" if res.method == "anova" else "average and range"
    lines = [
        f"Gauge R&R by {title}: {_plural(res.n_parts, 'part')} x "
        f"{_plural(res.n_operators, 'operator')} x {_plural(res.n_trials, 'trial')}",
    ]
    if res.anova:
        lines += ["", f"{'source':<17}{'df':>4}{'SS':>13}{'MS':>13}{'F':>10}{'p':>9}"]
        for row in res.anova:
            ms = "" if math.isnan(row.ms) else f"{row.ms:.6g}"
            f = "" if row.f is None else f"{row.f:.4g}"
            if row.p_value is None:
                pv = ""
            else:
                pv = "<0.0001" if row.p_value < 1e-4 else f"{row.p_value:.4f}"
            line = f"{row.source:<17}{row.df:>4}{row.ss:>13.6g}{ms:>13}{f:>10}{pv:>9}"
            lines.append(line.rstrip())
    pct_tol = res.pct_tolerance()
    head = f"{'source':<17}{'variance':>12}{'sd':>11}{'%contrib':>10}{'%study var':>12}"
    lines += ["", head + ("" if pct_tol is None else f"{'%tolerance':>12}")]
    contrib, sv = res.pct_contribution(), res.pct_study_variation()
    for name, var in res.components().items():
        line = (
            f"{name:<17}{var:>12.4g}{math.sqrt(var):>11.4g}{contrib[name]:>10.2f}{sv[name]:>12.2f}"
        )
        if pct_tol is not None:
            line += f"{pct_tol[name]:>12.2f}"
        lines.append(line)
    ndc = "undefined (GRR is zero)" if res.ndc is None else f"{res.ndc} ({res.ndc_value:.3f})"
    lines += ["", f"number of distinct categories: {ndc}"]
    lines += [f"note: {n}" for n in res.notes]
    return "\n".join(lines)


@app.command("grr")
def grr_command(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="CSV file.")],
    value_column: Annotated[str, typer.Option("--column", "-c", help="Measurement column.")],
    part_column: Annotated[str, typer.Option(help="Part identifier column.")] = "part",
    operator_column: Annotated[str, typer.Option(help="Operator identifier column.")] = "operator",
    tolerance: Annotated[float | None, typer.Option(help="USL - LSL, for %tolerance.")] = None,
    lsl: Annotated[float | None, typer.Option(help="Lower spec (with --usl).")] = None,
    usl: Annotated[float | None, typer.Option(help="Upper spec (with --lsl).")] = None,
    method: Annotated[GrrMethod, typer.Option(help="Estimator.")] = GrrMethod.anova,
    interaction: Annotated[
        InteractionOption,
        typer.Option(help="ANOVA interaction: auto pools it when p > --alpha-to-remove."),
    ] = InteractionOption.auto,
    alpha_to_remove: Annotated[
        float, typer.Option(help="Pooling level for auto (0.25: a convention, not a cited rule).")
    ] = 0.25,
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON.")] = False,
) -> None:
    """Gauge R&R (crossed study) by ANOVA and/or average and range, from long-format CSV."""
    try:
        if tolerance is None and lsl is not None and usl is not None:
            tolerance = usl - lsl
        cols = read_columns(path)
        y, _, _ = grr_array(
            column(cols, part_column),
            column(cols, operator_column),
            floats(column(cols, value_column), value_column),
        )
        results: list[GaugeRR] = []
        if method in (GrrMethod.anova, GrrMethod.both):
            results.append(grr_anova(y, tolerance, interaction.value, alpha_to_remove))
        if method in (GrrMethod.average_range, GrrMethod.both):
            results.append(grr_average_range(y, tolerance))
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    if as_json:
        out = {
            "procval_version": __version__,
            "column": value_column,
            "tolerance": tolerance,
            "studies": [_grr_record(r) for r in results],
        }
        typer.echo(json.dumps(out, indent=2, allow_nan=False, default=_json_default))
        return
    header = f"procval {__version__} grr: column {value_column!r}"
    header += "" if tolerance is None else f", tolerance {tolerance:g}"
    typer.echo("\n\n".join([header, *(_grr_text(r) for r in results)]))


plan_app = typer.Typer(
    no_args_is_help=True,
    rich_markup_mode=None,
    help="Sample sizes: attribute plans, reliability demonstration, tolerance intervals.",
)
app.add_typer(plan_app, name="plan")


@plan_app.command("attribute")
def plan_attribute(
    aql: Annotated[float, typer.Option(help="Acceptable quality level (fraction).")],
    rql: Annotated[float, typer.Option(help="Rejectable quality level (fraction).")],
    alpha: Annotated[float, typer.Option(help="Producer's risk at the AQL.")] = 0.05,
    beta: Annotated[float, typer.Option(help="Consumer's risk at the RQL.")] = 0.10,
    lot_size: Annotated[
        int | None, typer.Option(help="Finite lot size (hypergeometric model).")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON.")] = False,
) -> None:
    """Smallest single sampling plan (n, c) meeting both risks, with its OC curve."""
    try:
        plan = single_sampling_plan(aql, rql, alpha, beta, lot_size)
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    grid = sorted({0.0, aql, rql, *(round(rql * f, 6) for f in (0.25, 0.5, 1.5, 2.0))})
    oc = []
    for q in grid:
        if lot_size is None:
            pa = oc_binomial(plan.n, plan.c, q)
        else:
            pa = oc_hypergeometric(lot_size, plan.n, plan.c, lot_defectives(q, lot_size))
        oc.append({"p": q, "pa": pa})
    if as_json:
        out = {"procval_version": __version__, **asdict(plan), "oc": oc}
        typer.echo(json.dumps(out, indent=2))
        return
    model = plan.model + ("" if lot_size is None else f", lot size {lot_size}")
    lines = [
        f"procval {__version__} plan attribute ({model})",
        f"AQL {aql:g} (producer risk <= {alpha:g}), RQL {rql:g} (consumer risk <= {beta:g})",
        "",
        *(
            []
            if plan.d_aql is None
            else [
                f"lot defectives: D at AQL = {plan.d_aql}, D at RQL = {plan.d_rql} "
                "(D = floor(p N + 1/2), round half up)"
            ]
        ),
        *(
            [
                "warning: D at AQL is 0, so Pa(AQL) = 1 for any plan and the producer's risk "
                "is not tested; the plan is set by the RQL alone"
            ]
            if plan.d_aql == 0
            else []
        ),
        f"sample n = {plan.n}, accept if at most c = {plan.c} nonconforming",
        f"achieved: Pa(AQL) = {plan.pa_aql:.4f} (producer risk {plan.producer_risk:.4f}), "
        f"Pa(RQL) = {plan.pa_rql:.4f} (consumer risk {plan.consumer_risk:.4f})",
        "",
        f"{'p':>10}{'Pa':>10}",
        *(f"{row['p']:>10.4g}{row['pa']:>10.4f}" for row in oc),
    ]
    typer.echo("\n".join(lines))


@plan_app.command("reliability")
def plan_reliability(
    confidence: Annotated[float, typer.Option(help="Confidence, e.g. 0.95.")],
    reliability: Annotated[float, typer.Option(help="Reliability to show, e.g. 0.99.")],
    failures: Annotated[int, typer.Option(help="Failures allowed (0: success run).")] = 0,
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON.")] = False,
) -> None:
    """Sample size that demonstrates a reliability at a confidence (success-run theorem)."""
    try:
        n = reliability_sample_size(confidence, reliability, failures)
        shown = demonstrated_reliability(n, failures, confidence)
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    if as_json:
        out = {
            "procval_version": __version__,
            "confidence": confidence,
            "reliability": reliability,
            "failures": failures,
            "n": n,
            "demonstrated_reliability": shown,
        }
        typer.echo(json.dumps(out, indent=2))
        return
    typer.echo(
        f"procval {__version__} plan reliability\n"
        f"test n = {n} units with at most {failures} failure(s) to show reliability "
        f">= {reliability:g} at {confidence:g} confidence\n"
        f"(with exactly {failures} failure(s) in {n}, the exact lower bound is {shown:.5f})"
    )


class SidedOption(StrEnum):
    """One- or two-sided tolerance interval."""

    one = "one"
    two = "two"


@plan_app.command("tolerance")
def plan_tolerance(
    coverage: Annotated[float, typer.Option(help="Population fraction to cover, e.g. 0.99.")],
    confidence: Annotated[float, typer.Option(help="Confidence, e.g. 0.95.")],
    k_max: Annotated[
        float, typer.Option(help="Largest allowed k: (spec - expected mean) / expected sd.")
    ],
    sided: Annotated[SidedOption, typer.Option(help="Interval type.")] = SidedOption.two,
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON.")] = False,
) -> None:
    """Smallest n whose normal tolerance factor k is at most --k-max."""
    try:
        n, k = tolerance_sample_size(coverage, confidence, k_max, sided.value)
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    if as_json:
        out = {
            "procval_version": __version__,
            "coverage": coverage,
            "confidence": confidence,
            "k_max": k_max,
            "sided": sided.value,
            "n": n,
            "k": k,
        }
        typer.echo(json.dumps(out, indent=2))
        return
    typer.echo(
        f"procval {__version__} plan tolerance ({sided.value}-sided normal)\n"
        f"n = {n} gives k = {k:.4f} <= {k_max:g} for {coverage:g} coverage at "
        f"{confidence:g} confidence"
    )


@app.command("report")
def report_command(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Validation YAML.")],
    protocol: Annotated[
        bool, typer.Option("--protocol", help="Write the protocol (criteria, no results).")
    ] = False,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Write Markdown here.")
    ] = None,
) -> None:
    """IQ/OQ/PQ protocol or report as Markdown.

    Exit status: 0 all items pass (or the protocol was written); 1 at least one item failed its
    acceptance criterion (the report is still written); 2 the file could not be read or is
    invalid (YAML syntax, a missing or mistyped rule setting, impossible evidence).
    """
    try:
        plan = load(path)
        if protocol:
            text, failed = render_protocol(plan), False
        else:
            results = evaluate(plan)
            text, failed = render_report(plan, results), not all(r.passed for r in results)
    except (ValueError, OSError, KeyError, TypeError, yaml.YAMLError) as exc:
        raise _fail(str(exc)) from exc
    if output is None:
        typer.echo(text, nl=False)
    else:
        output.write_text(text, encoding="utf-8")
        verdict = "" if protocol else (" (FAIL)" if failed else " (PASS)")
        typer.echo(f"wrote {output}{verdict}")
    if failed:
        raise typer.Exit(code=1)
