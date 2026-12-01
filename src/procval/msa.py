"""Measurement-system analysis: gauge R&R and attribute agreement.

Variables gauge R&R works on a balanced crossed study: ``p`` parts, each measured ``r`` times
by each of ``o`` operators, held as an array ``y[part, operator, trial]``. The model is the
two-way random-effects model

    y_ijk = mu + P_i + O_j + (PO)_ij + e_ijk,

with independent zero-mean normal effects of variances ``sigma2_part``, ``sigma2_operator``,
``sigma2_interaction`` and ``sigma2_repeatability``. Repeatability is ``sigma2_repeatability``;
reproducibility is ``sigma2_operator + sigma2_interaction``; GRR is their sum; total variation
adds ``sigma2_part``. Two estimators are offered:

* :func:`grr_anova`, the ANOVA method (Burdick, Borror and Montgomery, *Design and Analysis of
  Gauge R&R Studies*, ASA-SIAM, 2005), with or without the part-by-operator interaction;
* :func:`grr_average_range`, the average-and-range method, with every range divided by
  ``d2*`` so that each squared estimate is unbiased for the variance of what was ranged
  (:func:`d2_star`).

Summary ratios follow the AIAG *Measurement Systems Analysis* reference manual convention:
study variation is ``6 sigma``; %study variation is ``100 sigma_source / sigma_total``;
%tolerance is ``100 * 6 sigma_source / (USL - LSL)``; the number of distinct categories is
``floor(sqrt(2) sigma_part / sigma_grr)``.

Attribute agreement uses Cohen's kappa for two ratings of the same items and Fleiss' kappa for
any number of ratings per item.

Not regulatory advice. Acceptance limits for %GRR or kappa are a decision for the user's
quality system, not for this library.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import numpy.typing as npt
from scipy import stats

from procval.control.constants import d2, d3

__all__ = [
    "ALPHA_TO_REMOVE",
    "AnovaRow",
    "AppraiserAgreement",
    "AttributeAgreement",
    "GaugeRR",
    "Kappa",
    "attribute_agreement",
    "cohen_kappa",
    "d2_star",
    "fleiss_kappa",
    "grr_anova",
    "grr_array",
    "grr_average_range",
]

FloatArray = npt.NDArray[np.float64]
Interaction = Literal["auto", "include", "exclude"]

ALPHA_TO_REMOVE = 0.25
"""Default significance level above which the part-by-operator interaction is pooled.

With ``interaction="auto"`` the interaction term is kept when its F test gives
``p <= 0.25`` and pooled into repeatability otherwise. The value 0.25 is a convention the
author chose; no fetchable source for it has been checked, so it is not cited. The reasoning
(the author's opinion): a level well above 0.05 keeps an interaction unless the data give
little evidence for it, because pooling a real interaction biases the operator component.
Pass ``alpha_to_remove``, or ``interaction="include"`` or ``"exclude"``, to choose otherwise.
"""


def d2_star(m: int, g: int = 1) -> float:
    """``d2*(m, g) = sqrt(d2(m)**2 + d3(m)**2 / g)``: the root mean square of an average range.

    If ``Rbar`` is the mean of ``g`` independent ranges of ``m`` normal observations with
    standard deviation ``sigma``, then ``E[R] = d2 sigma`` and ``Var(R) = d3**2 sigma**2``, so

        E[Rbar**2] = Var(Rbar) + E[Rbar]**2 = sigma**2 (d3**2 / g + d2**2) = d2*(m, g)**2 sigma**2

    and ``(Rbar / d2*)**2`` is an unbiased estimator of ``sigma**2``. The same quantity appears
    in Patnaik (1950), "The use of mean range as an estimator of variance in statistical tests",
    *Biometrika* 37, 78-87, as the scale of his chi approximation; the identity above is all
    this library relies on. As ``g`` grows ``d2*`` tends to ``d2``.
    """
    if g < 1:
        raise ValueError("g must be at least 1")
    return math.sqrt(d2(m) ** 2 + d3(m) ** 2 / g)


def grr_array(
    parts: Sequence[str], operators: Sequence[str], values: Sequence[float] | FloatArray
) -> tuple[FloatArray, list[str], list[str]]:
    """Arrange long-format rows (part, operator, value) into ``y[part, operator, trial]``.

    Parts and operators are ordered by first appearance; trials by row order within each
    part-operator cell. Every cell must hold the same number of trials (a balanced study).
    """
    vals = np.asarray(values, dtype=np.float64).ravel()
    if not len(parts) == len(operators) == vals.size:
        raise ValueError("parts, operators and values must have the same length")
    part_ids = list(dict.fromkeys(parts))
    op_ids = list(dict.fromkeys(operators))
    cells: dict[tuple[str, str], list[float]] = {}
    for part, op, v in zip(parts, operators, vals, strict=True):
        cells.setdefault((part, op), []).append(float(v))
    counts = {len(cells.get((p, o), [])) for p in part_ids for o in op_ids}
    if len(counts) != 1 or 0 in counts:
        raise ValueError(f"unbalanced study: trials per part-operator cell are {sorted(counts)}")
    y = np.array([[cells[(p, o)] for o in op_ids] for p in part_ids], dtype=np.float64)
    return y, part_ids, op_ids


def _check_study(y: FloatArray | Sequence[Sequence[Sequence[float]]]) -> FloatArray:
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError("expected an array y[part, operator, trial]")
    p, o, r = arr.shape
    if p < 2 or o < 1 or r < 2:
        raise ValueError("need at least 2 parts, 1 operator and 2 trials")
    if not np.all(np.isfinite(arr)):
        raise ValueError("data contains non-finite values")
    if np.ptp(arr) == 0:
        raise ValueError(
            "the study has no variation: every reading is the same, so every variance "
            "component is zero and the percentages are undefined"
        )
    return arr


@dataclass(frozen=True, slots=True)
class AnovaRow:
    """One line of the gauge R&R ANOVA table."""

    source: str
    df: int
    ss: float
    ms: float
    f: float | None
    p_value: float | None


@dataclass(frozen=True, slots=True)
class GaugeRR:
    """Variance components and summary ratios of a gauge R&R study.

    The ``var_*`` fields are the reported components, with negative estimates set to zero;
    ``raw`` holds the estimates before that truncation (useful for checking bias).
    """

    method: str
    n_parts: int
    n_operators: int
    n_trials: int
    var_repeatability: float
    var_operator: float
    var_interaction: float
    var_part: float
    raw: dict[str, float]
    interaction_included: bool
    anova: tuple[AnovaRow, ...] = ()
    tolerance: float | None = None
    study_multiplier: float = 6.0
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def var_reproducibility(self) -> float:
        """Operator plus interaction variance."""
        return self.var_operator + self.var_interaction

    @property
    def var_grr(self) -> float:
        """Repeatability plus reproducibility variance."""
        return self.var_repeatability + self.var_reproducibility

    @property
    def var_total(self) -> float:
        """GRR plus part-to-part variance."""
        return self.var_grr + self.var_part

    def components(self) -> dict[str, float]:
        """Variances by source, in the conventional order."""
        rows = {
            "Total gauge R&R": self.var_grr,
            "Repeatability": self.var_repeatability,
            "Reproducibility": self.var_reproducibility,
            "Operator": self.var_operator,
        }
        if self.interaction_included:
            rows["Operator x part"] = self.var_interaction
        rows["Part-to-part"] = self.var_part
        rows["Total variation"] = self.var_total
        return rows

    def pct_contribution(self) -> dict[str, float]:
        """``100 var_source / var_total`` for each source."""
        total = self.var_total
        return {k: _ratio(100.0 * v, total) for k, v in self.components().items()}

    def pct_study_variation(self) -> dict[str, float]:
        """``100 sigma_source / sigma_total`` for each source (AIAG %study variation)."""
        total = math.sqrt(self.var_total)
        return {k: _ratio(100.0 * math.sqrt(v), total) for k, v in self.components().items()}

    def pct_tolerance(self) -> dict[str, float] | None:
        """``100 * k sigma_source / (USL - LSL)``, ``k`` the study multiplier (6 by default)."""
        if self.tolerance is None:
            return None
        return {
            k: 100.0 * self.study_multiplier * math.sqrt(v) / self.tolerance
            for k, v in self.components().items()
        }

    @property
    def ndc_value(self) -> float:
        """``sqrt(2) sigma_part / sigma_grr`` before truncation (infinite when GRR is zero)."""
        if self.var_grr == 0.0:
            return math.inf
        return math.sqrt(2.0) * math.sqrt(self.var_part) / math.sqrt(self.var_grr)

    @property
    def ndc(self) -> int | None:
        """Number of distinct categories, ``floor(sqrt(2) sigma_part / sigma_grr)``.

        ``sqrt(2) * sigma_part / sigma_grr`` is the AIAG MSA manual's ``1.41 PV / GRR`` with the
        constant written exactly. ``None`` when GRR is zero.
        """
        value = self.ndc_value
        return None if math.isinf(value) else math.floor(value)


def _ratio(num: float, den: float) -> float:
    return num / den if den > 0 else math.nan


def _check_tolerance(tolerance: float | None) -> None:
    if tolerance is not None and not (tolerance > 0 and math.isfinite(tolerance)):
        raise ValueError("tolerance (USL - LSL) must be positive")


def _f_test(ms_num: float, ms_den: float, df_num: int, df_den: int) -> tuple[float, float]:
    if ms_den == 0.0:
        return (math.inf, 0.0) if ms_num > 0 else (math.nan, math.nan)
    f = ms_num / ms_den
    return f, float(stats.f.sf(f, df_num, df_den))


def grr_anova(
    y: FloatArray | Sequence[Sequence[Sequence[float]]],
    tolerance: float | None = None,
    interaction: Interaction = "auto",
    alpha_to_remove: float = ALPHA_TO_REMOVE,
    study_multiplier: float = 6.0,
) -> GaugeRR:
    """Gauge R&R by two-way random-effects ANOVA on ``y[part, operator, trial]``.

    Sums of squares for a balanced crossed design with ``p`` parts, ``o`` operators and ``r``
    trials (dots are means over the dropped index)::

        SS_P  = o r sum_i (ybar_i.. - ybar)**2                       df p - 1
        SS_O  = p r sum_j (ybar_.j. - ybar)**2                       df o - 1
        SS_PO = r sum_ij (ybar_ij. - ybar_i.. - ybar_.j. + ybar)**2  df (p - 1)(o - 1)
        SS_E  = sum_ijk (y_ijk - ybar_ij.)**2                        df p o (r - 1)

    Expected mean squares give the method-of-moments components::

        E[MS_E]  = s2_e                    -> s2_e  = MS_E
        E[MS_PO] = s2_e + r s2_PO          -> s2_PO = (MS_PO - MS_E) / r
        E[MS_O]  = s2_e + r s2_PO + p r s2_O -> s2_O = (MS_O - MS_PO) / (p r)
        E[MS_P]  = s2_e + r s2_PO + o r s2_P -> s2_P = (MS_P - MS_PO) / (o r)

    Without the interaction, ``SS_PO`` and ``SS_E`` are pooled into one error mean square
    ``MS_E' = (SS_PO + SS_E) / (df_PO + df_E)`` and ``s2_O = (MS_O - MS_E') / (p r)``,
    ``s2_P = (MS_P - MS_E') / (o r)``. F tests use ``MS_PO`` as the denominator for parts and
    operators when the interaction is in the model and ``MS_E'`` otherwise.

    ``interaction="auto"`` keeps the interaction when its test ``F = MS_PO / MS_E`` has
    ``p <= alpha_to_remove`` (default :data:`ALPHA_TO_REMOVE` = 0.25) and pools it otherwise;
    ``"include"`` and ``"exclude"`` force the choice. Negative component estimates are reported
    as zero (``raw`` keeps them). Source for the model and the expected mean squares: Burdick,
    Borror and Montgomery (2005), *Design and Analysis of Gauge R&R Studies*; the expected mean
    squares are the standard ones for a balanced two-factor random model and are re-derived in
    ``docs/accuracy.md`` by simulation.
    """
    arr = _check_study(y)
    _check_tolerance(tolerance)
    if not 0.0 < alpha_to_remove < 1.0:
        raise ValueError("alpha_to_remove must be in (0, 1)")
    p, o, r = arr.shape
    if o < 2:
        raise ValueError("the ANOVA method needs at least 2 operators")
    grand = float(arr.mean())
    part_m = arr.mean(axis=(1, 2))
    op_m = arr.mean(axis=(0, 2))
    cell_m = arr.mean(axis=2)
    ss_p = float(o * r * np.sum((part_m - grand) ** 2))
    ss_o = float(p * r * np.sum((op_m - grand) ** 2))
    ss_po = float(r * np.sum((cell_m - part_m[:, None] - op_m[None, :] + grand) ** 2))
    ss_e = float(np.sum((arr - cell_m[:, :, None]) ** 2))
    df_p, df_o, df_po, df_e = p - 1, o - 1, (p - 1) * (o - 1), p * o * (r - 1)
    ms_p, ms_o, ms_po, ms_e = ss_p / df_p, ss_o / df_o, ss_po / df_po, ss_e / df_e
    f_po, p_po = _f_test(ms_po, ms_e, df_po, df_e)

    if interaction == "include":
        keep = True
    elif interaction == "exclude":
        keep = False
    elif interaction == "auto":
        keep = bool(p_po <= alpha_to_remove) if not math.isnan(p_po) else False
    else:
        raise ValueError("interaction must be 'auto', 'include' or 'exclude'")

    notes: list[str] = []
    table: tuple[AnovaRow, ...]
    if keep:
        f_p, p_p = _f_test(ms_p, ms_po, df_p, df_po)
        f_o, p_o = _f_test(ms_o, ms_po, df_o, df_po)
        raw = {
            "repeatability": ms_e,
            "interaction": (ms_po - ms_e) / r,
            "operator": (ms_o - ms_po) / (p * r),
            "part": (ms_p - ms_po) / (o * r),
        }
        table = (
            AnovaRow("Part", df_p, ss_p, ms_p, f_p, p_p),
            AnovaRow("Operator", df_o, ss_o, ms_o, f_o, p_o),
            AnovaRow("Operator x part", df_po, ss_po, ms_po, f_po, p_po),
            AnovaRow("Repeatability", df_e, ss_e, ms_e, None, None),
            AnovaRow("Total", p * o * r - 1, ss_p + ss_o + ss_po + ss_e, math.nan, None, None),
        )
        if interaction == "auto":
            notes.append(f"interaction kept: p = {p_po:.4g} <= alpha to remove {alpha_to_remove:g}")
    else:
        df_pool = df_po + df_e
        ms_pool = (ss_po + ss_e) / df_pool
        f_p, p_p = _f_test(ms_p, ms_pool, df_p, df_pool)
        f_o, p_o = _f_test(ms_o, ms_pool, df_o, df_pool)
        raw = {
            "repeatability": ms_pool,
            "interaction": 0.0,
            "operator": (ms_o - ms_pool) / (p * r),
            "part": (ms_p - ms_pool) / (o * r),
        }
        table = (
            AnovaRow("Part", df_p, ss_p, ms_p, f_p, p_p),
            AnovaRow("Operator", df_o, ss_o, ms_o, f_o, p_o),
            AnovaRow("Repeatability", df_pool, ss_po + ss_e, ms_pool, None, None),
            AnovaRow("Total", p * o * r - 1, ss_p + ss_o + ss_po + ss_e, math.nan, None, None),
        )
        if interaction == "auto":
            notes.append(
                f"interaction pooled into repeatability: p = {p_po:.4g} > alpha to remove "
                f"{alpha_to_remove:g}"
            )
    clipped = {k: max(v, 0.0) for k, v in raw.items()}
    for name, v in raw.items():
        if v < 0:
            notes.append(f"negative {name} estimate {v:.4g} reported as 0")
    return GaugeRR(
        method="anova",
        n_parts=p,
        n_operators=o,
        n_trials=r,
        var_repeatability=clipped["repeatability"],
        var_operator=clipped["operator"],
        var_interaction=clipped["interaction"],
        var_part=clipped["part"],
        raw=raw,
        interaction_included=keep,
        anova=table,
        tolerance=tolerance,
        study_multiplier=study_multiplier,
        notes=tuple(notes),
    )


def grr_average_range(
    y: FloatArray | Sequence[Sequence[Sequence[float]]],
    tolerance: float | None = None,
    study_multiplier: float = 6.0,
) -> GaugeRR:
    """Gauge R&R by the average-and-range method on ``y[part, operator, trial]``.

    With ``p`` parts, ``o`` operators and ``r`` trials::

        EV**2 = (Rbar / d2*(r, p o))**2                     Rbar: mean range over the p o cells
        AV**2 = (X_diff / d2*(o, 1))**2 - EV**2 / (p r)     X_diff: range of the operator means
        PV**2 = (R_p / d2*(p, 1))**2                        R_p: range of the part means

    ``EV`` is repeatability, ``AV`` the operator (reproducibility) component and ``PV`` the
    part variation; the method has no interaction term. This is the AIAG MSA manual's
    average-and-range method, written with ``d2*`` (:func:`d2_star`) for every divisor so that
    each squared range estimate is unbiased for the variance of the quantity ranged. Some
    references use ``d2`` for the repeatability divisor when ``p o`` is large; at ``p o >= 15``
    the two differ by under 1 %. ``PV**2`` estimates ``s2_P + s2_PO / o + s2_e / (o r)``, the
    variance of a part mean, so it slightly overstates the part variance, as in the manual.
    A negative ``AV**2`` is reported as zero (``raw`` keeps it).
    """
    arr = _check_study(y)
    _check_tolerance(tolerance)
    p, o, r = arr.shape
    rbar = float(np.mean(arr.max(axis=2) - arr.min(axis=2)))
    op_m = arr.mean(axis=(0, 2))
    part_m = arr.mean(axis=(1, 2))
    ev2 = (rbar / d2_star(r, p * o)) ** 2
    if o >= 2:
        x_diff = float(op_m.max() - op_m.min())
        av2 = (x_diff / d2_star(o, 1)) ** 2 - ev2 / (p * r)
    else:
        av2 = 0.0
    pv2 = (float(part_m.max() - part_m.min()) / d2_star(p, 1)) ** 2
    raw = {"repeatability": ev2, "operator": av2, "interaction": 0.0, "part": pv2}
    notes = [] if av2 >= 0 else [f"negative operator estimate {av2:.4g} reported as 0"]
    return GaugeRR(
        method="average-and-range",
        n_parts=p,
        n_operators=o,
        n_trials=r,
        var_repeatability=ev2,
        var_operator=max(av2, 0.0),
        var_interaction=0.0,
        var_part=pv2,
        raw=raw,
        interaction_included=False,
        tolerance=tolerance,
        study_multiplier=study_multiplier,
        notes=tuple(notes),
    )


# --------------------------------------------------------------------------- attribute data


@dataclass(frozen=True, slots=True)
class Kappa:
    """A kappa statistic with its observed and chance agreement.

    ``se0``, ``z`` and ``p_value`` test kappa = 0 (no agreement beyond chance), one-sided; they
    are ``None`` where no null standard error is implemented.
    """

    kappa: float
    observed: float
    expected: float
    n_items: int
    se0: float | None = None
    z: float | None = None
    p_value: float | None = None


def cohen_kappa(a: Sequence[object], b: Sequence[object]) -> Kappa:
    """Cohen's kappa for two ratings of the same ``n`` items.

    ``kappa = (p_o - p_e) / (1 - p_e)`` with ``p_o`` the fraction of items rated alike and
    ``p_e = sum_c pa_c pb_c`` the agreement expected from the two raters' own category
    frequencies. Source: Cohen (1960), "A coefficient of agreement for nominal scales",
    *Educational and Psychological Measurement* 20(1), 37-46. Undefined (``ValueError``) when
    ``p_e = 1``, that is when both raters use one and the same category throughout.
    """
    if len(a) != len(b):
        raise ValueError("the two rating lists must have the same length")
    n = len(a)
    if n == 0:
        raise ValueError("no items")
    cats = list(dict.fromkeys([*a, *b]))
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pe = sum((list(a).count(c) / n) * (list(b).count(c) / n) for c in cats)
    if pe >= 1.0:
        raise ValueError("kappa is undefined: chance agreement is 1")
    return Kappa((po - pe) / (1.0 - pe), po, pe, n)


def fleiss_kappa(counts: Sequence[Sequence[int]] | npt.NDArray[np.int_]) -> Kappa:
    """Fleiss' kappa from a table ``counts[item, category]`` of how many ratings fell where.

    Every item must have the same number ``m >= 2`` of ratings. With ``N`` items::

        P_i  = (sum_j n_ij**2 - m) / (m (m - 1))       agreement on item i
        Pbar = mean_i P_i,  p_j = sum_i n_ij / (N m),  P_e = sum_j p_j**2
        kappa = (Pbar - P_e) / (1 - P_e)

    Source: Fleiss (1971), "Measuring nominal scale agreement among many raters",
    *Psychological Bulletin* 76(5), 378-382. The standard error under kappa = 0 is that of
    Fleiss, Nee and Landis (1979), *Psychological Bulletin* 86(5), 974-977::

        se0 = sqrt(2) / (sum_j p_j q_j sqrt(N m (m - 1)))
              * sqrt((sum_j p_j q_j)**2 - sum_j p_j q_j (q_j - p_j)),   q_j = 1 - p_j

    and ``z = kappa / se0`` with a one-sided p-value. With two ratings per item this kappa is
    Scott's pi, which equals Cohen's kappa when the two raters' marginal frequencies agree.
    """
    tab = np.asarray(counts, dtype=np.float64)
    if tab.ndim != 2 or tab.shape[0] < 1 or tab.shape[1] < 1:
        raise ValueError("expected a 2-D table counts[item, category]")
    if np.any(tab < 0):
        raise ValueError("counts must be non-negative")
    per_item = tab.sum(axis=1)
    m = float(per_item[0])
    if not np.all(per_item == m) or m < 2:
        raise ValueError("every item needs the same number (at least 2) of ratings")
    n_items = tab.shape[0]
    p_i = (np.sum(tab**2, axis=1) - m) / (m * (m - 1.0))
    pbar = float(p_i.mean())
    p_j = tab.sum(axis=0) / (n_items * m)
    pe = float(np.sum(p_j**2))
    if pe >= 1.0:
        raise ValueError("kappa is undefined: every rating is in one category")
    kappa = (pbar - pe) / (1.0 - pe)
    q_j = 1.0 - p_j
    spq = float(np.sum(p_j * q_j))
    inner = spq**2 - float(np.sum(p_j * q_j * (q_j - p_j)))
    se0 = math.sqrt(2.0) / (spq * math.sqrt(n_items * m * (m - 1.0))) * math.sqrt(max(inner, 0.0))
    z = kappa / se0 if se0 > 0 else math.nan
    pval = float(stats.norm.sf(z)) if se0 > 0 else math.nan
    return Kappa(kappa, pbar, pe, n_items, se0, z, pval)


def _count_table(rows: Sequence[Sequence[object]], cats: Sequence[object]) -> npt.NDArray[np.int_]:
    index = {c: k for k, c in enumerate(cats)}
    tab = np.zeros((len(rows), len(cats)), dtype=np.int_)
    for i, row in enumerate(rows):
        for v in row:
            tab[i, index[v]] += 1
    return tab


@dataclass(frozen=True, slots=True)
class AppraiserAgreement:
    """Agreement figures for one appraiser.

    ``within`` is the fraction of items on which all of the appraiser's trials agree and
    ``within_kappa`` the Fleiss kappa over those trials (``None`` with a single trial or when
    kappa is undefined). ``vs_reference`` is the fraction of items on which every trial matches
    the reference, and ``vs_reference_kappa`` Cohen's kappa over all (trial, reference) pairs.
    """

    name: str
    within: float | None
    within_kappa: float | None
    vs_reference: float | None
    vs_reference_kappa: float | None


@dataclass(frozen=True, slots=True)
class AttributeAgreement:
    """Result of :func:`attribute_agreement`."""

    n_items: int
    n_trials: int
    categories: tuple[str, ...]
    appraisers: tuple[AppraiserAgreement, ...]
    between: float
    between_kappa: Kappa | None
    all_vs_reference: float | None


def _safe_fleiss(rows: Sequence[Sequence[object]], cats: Sequence[object]) -> Kappa | None:
    try:
        return fleiss_kappa(_count_table(rows, cats))
    except ValueError:
        return None


def attribute_agreement(
    ratings: Mapping[str, Sequence[Sequence[object]]],
    reference: Sequence[object] | None = None,
) -> AttributeAgreement:
    """Attribute agreement analysis: within, between and against a reference.

    ``ratings[appraiser][item][trial]`` holds each appraiser's category for each item on each
    trial; all appraisers rate the same items the same number of times. Reports, per
    appraiser, within-appraiser agreement and agreement with ``reference`` (the known standard,
    optional); across appraisers, the fraction of items on which every rating agrees and the
    Fleiss kappa over all ratings per item (:func:`fleiss_kappa`). Fractions are plain
    proportions; confidence intervals are not computed.
    """
    if not ratings:
        raise ValueError("no appraisers")
    names = list(ratings)
    arrays = {k: [list(item) for item in v] for k, v in ratings.items()}
    n_items = len(arrays[names[0]])
    n_trials = len(arrays[names[0]][0]) if n_items else 0
    if n_items == 0 or n_trials == 0:
        raise ValueError("no ratings")
    for k, v in arrays.items():
        if len(v) != n_items or any(len(item) != n_trials for item in v):
            raise ValueError(f"appraiser {k!r} does not rate every item {n_trials} times")
    if reference is not None and len(reference) != n_items:
        raise ValueError("reference must have one entry per item")
    seen: list[object] = []
    for v in arrays.values():
        for item in v:
            seen.extend(item)
    if reference is not None:
        seen.extend(reference)
    cats = list(dict.fromkeys(seen))

    per: list[AppraiserAgreement] = []
    for name in names:
        items = arrays[name]
        within: float | None = None
        within_k: float | None = None
        if n_trials >= 2:
            within = sum(len(set(it)) == 1 for it in items) / n_items
            fk = _safe_fleiss(items, cats)
            within_k = None if fk is None else fk.kappa
        vs_ref: float | None = None
        vs_ref_k: float | None = None
        if reference is not None:
            hits = sum(all(x == ref for x in it) for it, ref in zip(items, reference, strict=True))
            vs_ref = hits / n_items
            flat = [x for it in items for x in it]
            ref_rep = [ref for ref in reference for _ in range(n_trials)]
            try:
                vs_ref_k = cohen_kappa(flat, ref_rep).kappa
            except ValueError:
                vs_ref_k = None
        per.append(AppraiserAgreement(name, within, within_k, vs_ref, vs_ref_k))

    pooled = [[x for name in names for x in arrays[name][i]] for i in range(n_items)]
    between = sum(len(set(row)) == 1 for row in pooled) / n_items
    all_ref: float | None = None
    if reference is not None:
        hits = sum(all(x == ref for x in row) for row, ref in zip(pooled, reference, strict=True))
        all_ref = hits / n_items
    return AttributeAgreement(
        n_items=n_items,
        n_trials=n_trials,
        categories=tuple(str(c) for c in cats),
        appraisers=tuple(per),
        between=between,
        between_kappa=_safe_fleiss(pooled, cats) if len(pooled[0]) >= 2 else None,
        all_vs_reference=all_ref,
    )
