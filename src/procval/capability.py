"""Process capability and performance indices with confidence intervals.

Notation: ``LSL`` and ``USL`` are the specification limits (either may be absent for a
one-sided specification), ``T`` the target, ``mu`` the process mean and ``sigma`` a process
standard deviation. "Capability" indices (Cp, Cpk) use the within-subgroup sigma; "performance"
indices (Pp, Ppk) use the overall sample standard deviation. This split follows AIAG,
*Statistical Process Control* reference manual, 2nd ed. (2005), and ISO 22514-2.

Not regulatory advice: a capability number is only meaningful for a stable process whose
distribution model fits the data.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
import numpy.typing as npt
from scipy import stats

from procval.control.constants import c4, d2

__all__ = [
    "CapabilityReport",
    "Interval",
    "NormalityResult",
    "PercentileCapability",
    "capability",
    "cp",
    "cp_interval",
    "cpk",
    "cpk_interval",
    "cpm",
    "cpm_interval",
    "normality",
    "percentile_capability",
    "sigma_overall",
    "sigma_within",
]

FloatArray = npt.NDArray[np.float64]
SigmaMethod = Literal["moving-range", "range", "stddev"]


class _Quantile(Protocol):
    def ppf(self, q: float) -> float: ...


@dataclass(frozen=True, slots=True)
class Interval:
    """A two-sided confidence interval ``[lower, upper]`` at confidence ``1 - alpha``."""

    lower: float
    upper: float
    confidence: float
    method: str


def _clean(data: Sequence[float] | FloatArray) -> FloatArray:
    arr = np.asarray(data, dtype=np.float64).ravel()
    if arr.size < 2:
        raise ValueError("at least two observations are needed")
    if not np.all(np.isfinite(arr)):
        raise ValueError("data contains non-finite values")
    return arr


def _check_limits(lsl: float | None, usl: float | None) -> None:
    if lsl is None and usl is None:
        raise ValueError("at least one specification limit is needed")
    if lsl is not None and usl is not None and not usl > lsl:
        raise ValueError("USL must be greater than LSL")


def _check_sigma(sigma: float) -> None:
    if not (sigma > 0 and math.isfinite(sigma)):
        raise ValueError("sigma must be positive and finite")


def _check_alpha(alpha: float) -> None:
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")


def sigma_overall(data: Sequence[float] | FloatArray) -> float:
    """Overall (long-term) sigma: the sample standard deviation with divisor ``n - 1``.

    ``s = sqrt(sum((x_i - xbar)**2) / (n - 1))``. Used for Pp and Ppk (AIAG SPC manual,
    2nd ed.). Not bias-corrected by ``c4``, matching common practice.
    """
    return float(np.std(_clean(data), ddof=1))


def sigma_within(
    data: Sequence[float] | FloatArray,
    subgroup_size: int = 1,
    method: SigmaMethod | None = None,
) -> float:
    """Within-subgroup (short-term) sigma.

    Formulas (Montgomery, *Introduction to Statistical Quality Control*, 8th ed.,
    chapter "Control Charts for Variables"; AIAG SPC manual, 2nd ed.)::

        moving-range (subgroup_size 1): sigma = MRbar / d2(2),  MR_i = |x_i - x_(i-1)|
        range        (subgroup_size n): sigma = Rbar / d2(n)
        stddev       (subgroup_size n): sigma = sbar / c4(n)

    ``data`` is read in order and cut into consecutive subgroups of ``subgroup_size``; its length
    must be a multiple of the subgroup size. The default method is ``moving-range`` for
    individuals and ``range`` for subgroups.
    """
    arr = _clean(data)
    if subgroup_size < 1:
        raise ValueError("subgroup_size must be at least 1")
    if method is None:
        method = "moving-range" if subgroup_size == 1 else "range"
    if method == "moving-range":
        if subgroup_size != 1:
            raise ValueError("the moving-range method needs subgroup_size 1")
        sigma = float(np.mean(np.abs(np.diff(arr)))) / d2(2)
    else:
        if subgroup_size < 2:
            raise ValueError(f"the {method} method needs subgroup_size of at least 2")
        if arr.size % subgroup_size:
            raise ValueError("data length must be a multiple of subgroup_size")
        groups = arr.reshape(-1, subgroup_size)
        if method == "range":
            rbar = float(np.mean(groups.max(axis=1) - groups.min(axis=1)))
            sigma = rbar / d2(subgroup_size)
        else:
            sbar = float(np.mean(groups.std(axis=1, ddof=1)))
            sigma = sbar / c4(subgroup_size)
    if not sigma > 0:
        raise ValueError("estimated sigma is zero; the data has no variation")
    return sigma


def cp(lsl: float, usl: float, sigma: float) -> float:
    """Potential capability ``Cp = (USL - LSL) / (6 sigma)``.

    Source: Montgomery, ISQC, 8th ed., chapter "Process and Measurement System Capability
    Analysis"; ISO 22514-2. Pass the overall sigma to get Pp.
    """
    _check_limits(lsl, usl)
    _check_sigma(sigma)
    return (usl - lsl) / (6.0 * sigma)


def cpk(mean: float, sigma: float, lsl: float | None = None, usl: float | None = None) -> float:
    """Actual capability ``Cpk = min(Cpu, Cpl)``.

    ``Cpu = (USL - mu) / (3 sigma)``, ``Cpl = (mu - LSL) / (3 sigma)``; with a one-sided
    specification Cpk is the one index that exists. Source: Montgomery, ISQC, 8th ed.,
    chapter "Process and Measurement System Capability Analysis"; ISO 22514-2. Pass the
    overall sigma to get Ppk.
    """
    _check_limits(lsl, usl)
    _check_sigma(sigma)
    sides: list[float] = []
    if usl is not None:
        sides.append((usl - mean) / (3.0 * sigma))
    if lsl is not None:
        sides.append((mean - lsl) / (3.0 * sigma))
    return min(sides)


def cpm(lsl: float, usl: float, mean: float, sigma: float, target: float | None = None) -> float:
    """Taguchi capability ``Cpm = (USL - LSL) / (6 sqrt(sigma**2 + (mu - T)**2))``.

    The target must be the midpoint of the limits (the default). This form overstates
    capability when the target is off the midpoint, and procval has not verified the form for
    an asymmetric target against a fetchable source, so another target raises ``ValueError``.
    Sources: Chan, Cheng and Spiring (1988), "A New Measure of Process Capability: Cpm",
    *Journal of Quality Technology* 20(3), 162-175; NIST/SEMATECH e-Handbook of Statistical
    Methods, section 6.1.6, https://www.itl.nist.gov/div898/handbook/pmc/section1/pmc16.htm
    """
    _check_limits(lsl, usl)
    _check_sigma(sigma)
    t = _cpm_target(lsl, usl, target)
    return (usl - lsl) / (6.0 * math.sqrt(sigma**2 + (mean - t) ** 2))


def _cpm_target(lsl: float, usl: float, target: float | None) -> float:
    mid = (lsl + usl) / 2.0
    if target is None:
        return mid
    if not math.isclose(target, mid, rel_tol=1e-12, abs_tol=1e-12 * (usl - lsl)):
        raise ValueError(
            f"Cpm needs the target at the midpoint of the limits ({mid:g}), got {target:g}; "
            "the form for an asymmetric target is not implemented"
        )
    return mid


def cp_interval(estimate: float, n: int, alpha: float = 0.05) -> Interval:
    """Exact chi-square confidence interval for Cp (or Pp) from a sample of ``n``.

    Formula (Montgomery, ISQC, 8th ed., chapter "Process and Measurement System Capability
    Analysis"; Kane (1986), *Journal of Quality Technology* 18(1), 41-52)::

        Cp_hat * sqrt(chi2_{alpha/2, n-1} / (n - 1)) <= Cp
            <= Cp_hat * sqrt(chi2_{1-alpha/2, n-1} / (n - 1))

    where ``chi2_{q, nu}`` is the lower-q quantile. Exact when sigma is the sample standard
    deviation of ``n`` independent normal observations, so it applies to Pp. Do not use it with
    a within sigma (MRbar/d2, Rbar/d2, sbar/c4): those estimators do not have ``n - 1`` degrees
    of freedom and the interval under-covers (docs/accuracy.md).
    """
    _check_alpha(alpha)
    if n < 2:
        raise ValueError("n must be at least 2")
    df = n - 1
    lo = estimate * math.sqrt(float(stats.chi2.ppf(alpha / 2.0, df)) / df)
    hi = estimate * math.sqrt(float(stats.chi2.ppf(1.0 - alpha / 2.0, df)) / df)
    return Interval(lo, hi, 1.0 - alpha, "chi-square (exact under normality)")


def cpk_interval(estimate: float, n: int, alpha: float = 0.05) -> Interval:
    """Bissell's normal-approximation confidence interval for Cpk (or Ppk).

    Formula (Bissell (1990), "How Reliable is Your Capability Index?", *Applied Statistics*
    39(3), 331-340)::

        Cpk_hat -/+ z_{1-alpha/2} * sqrt(1 / (9 n) + Cpk_hat**2 / (2 (n - 1)))

    An approximation; coverage approaches ``1 - alpha`` as ``n`` grows. It assumes the sample
    standard deviation, so it applies to Ppk, not to a Cpk built on a within sigma.
    """
    _check_alpha(alpha)
    if n < 2:
        raise ValueError("n must be at least 2")
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    half = z * math.sqrt(1.0 / (9.0 * n) + estimate**2 / (2.0 * (n - 1)))
    return Interval(estimate - half, estimate + half, 1.0 - alpha, "Bissell (1990) normal approx.")


def cpm_interval(
    estimate: float, n: int, mean: float, sigma: float, target: float, alpha: float = 0.05
) -> Interval:
    """Boyles' chi-square approximation confidence interval for Cpm.

    Formula (Boyles (1991), "The Taguchi Capability Index", *Journal of Quality Technology*
    23(1), 17-26)::

        V  = (xbar - T) / s
        nu = n (1 + V**2)**2 / (1 + 2 V**2)
        Cpm_hat * sqrt(chi2_{alpha/2, nu} / nu) <= Cpm <= Cpm_hat * sqrt(chi2_{1-alpha/2, nu} / nu)
    """
    _check_alpha(alpha)
    _check_sigma(sigma)
    if n < 2:
        raise ValueError("n must be at least 2")
    v = (mean - target) / sigma
    nu = n * (1.0 + v**2) ** 2 / (1.0 + 2.0 * v**2)
    lo = estimate * math.sqrt(float(stats.chi2.ppf(alpha / 2.0, nu)) / nu)
    hi = estimate * math.sqrt(float(stats.chi2.ppf(1.0 - alpha / 2.0, nu)) / nu)
    return Interval(lo, hi, 1.0 - alpha, "Boyles (1991) chi-square approx.")


@dataclass(frozen=True, slots=True)
class NormalityResult:
    """Result of a normality test. ``normal`` is ``p_value >= alpha``: not rejected."""

    method: str
    statistic: float
    p_value: float
    alpha: float
    normal: bool


def normality(data: Sequence[float] | FloatArray, alpha: float = 0.05) -> NormalityResult:
    """Shapiro-Wilk test of normality (``scipy.stats.shapiro``).

    Source: Shapiro and Wilk (1965), *Biometrika* 52(3/4), 591-611, with Royston's (1995)
    algorithm AS R94 for the p-value as implemented by SciPy. Failing to reject is not proof of
    normality; small samples have little power.
    """
    _check_alpha(alpha)
    arr = _clean(data)
    if arr.size < 3:
        raise ValueError("Shapiro-Wilk needs at least three observations")
    result = stats.shapiro(arr)
    p = float(result.pvalue)
    return NormalityResult("Shapiro-Wilk", float(result.statistic), p, alpha, p >= alpha)


@dataclass(frozen=True, slots=True)
class PercentileCapability:
    """Capability by the percentile (quantile) method for non-normal data."""

    pp: float | None
    ppk: float
    p_low: float
    median: float
    p_high: float
    method: str


def percentile_capability(
    data: Sequence[float] | FloatArray | None = None,
    lsl: float | None = None,
    usl: float | None = None,
    dist: _Quantile | None = None,
) -> PercentileCapability:
    """Non-normal capability from the 0.135 %, 50 % and 99.865 % quantiles.

    Formulas (ISO 22514-2, quantile method; Clements (1989), "Process Capability Calculations
    for Non-Normal Distributions", *Quality Progress* 22(9), 95-100)::

        Pp  = (USL - LSL) / (X_99.865 - X_0.135)
        Ppu = (USL - X_50) / (X_99.865 - X_50)
        Ppl = (X_50 - LSL) / (X_50 - X_0.135)
        Ppk = min(Ppu, Ppl)

    The quantiles come from ``dist`` (any object with ``ppf``, such as a fitted frozen SciPy
    distribution) when given, otherwise from the empirical quantiles of ``data``
    (``numpy.quantile``, linear interpolation). Empirical extreme quantiles need large samples;
    with fewer than about 1000 points prefer a fitted distribution. For a normal distribution
    the quantiles are ``mu -/+ 3 sigma`` and the result equals the normal Pp and Ppk.
    """
    _check_limits(lsl, usl)
    lo_q, hi_q = float(stats.norm.cdf(-3.0)), float(stats.norm.cdf(3.0))
    if dist is not None:
        p_low, median, p_high = float(dist.ppf(lo_q)), float(dist.ppf(0.5)), float(dist.ppf(hi_q))
        method = "fitted distribution quantiles"
    else:
        if data is None:
            raise ValueError("give data or a distribution")
        arr = _clean(data)
        p_low, median, p_high = (float(v) for v in np.quantile(arr, [lo_q, 0.5, hi_q]))
        method = "empirical quantiles"
    if not p_low < median < p_high:
        raise ValueError("quantiles are degenerate")
    sides: list[float] = []
    if usl is not None:
        sides.append((usl - median) / (p_high - median))
    if lsl is not None:
        sides.append((median - lsl) / (median - p_low))
    pp = None if lsl is None or usl is None else (usl - lsl) / (p_high - p_low)
    return PercentileCapability(pp, min(sides), p_low, median, p_high, method)


@dataclass(frozen=True, slots=True)
class CapabilityReport:
    """All normal-theory indices for one sample.

    Indices that need both limits are ``None`` for a one-sided specification.
    """

    n: int
    mean: float
    sigma_within: float
    sigma_overall: float
    lsl: float | None
    usl: float | None
    target: float | None
    cp: float | None
    cpk: float
    pp: float | None
    ppk: float
    cpm: float | None
    cp_ci: Interval | None
    cpk_ci: Interval | None
    pp_ci: Interval | None
    ppk_ci: Interval
    cpm_ci: Interval | None
    normality: NormalityResult | None


def capability(
    data: Sequence[float] | FloatArray,
    lsl: float | None = None,
    usl: float | None = None,
    target: float | None = None,
    subgroup_size: int = 1,
    sigma_method: SigmaMethod | None = None,
    alpha: float = 0.05,
) -> CapabilityReport:
    """Compute Cp, Cpk, Pp, Ppk and Cpm with confidence intervals for one sample.

    Within sigma comes from :func:`sigma_within`, overall sigma from :func:`sigma_overall`.
    Intervals are given only for indices built on the overall (sample standard deviation)
    sigma: :func:`cp_interval` for Pp (exact under normality), :func:`cpk_interval` for Ppk
    (Bissell) and :func:`cpm_interval` for Cpm (Boyles). ``cp_ci`` and ``cpk_ci`` are ``None``:
    the within sigma (MRbar/d2, Rbar/d2, sbar/c4) does not have the chi-square distribution with
    ``n - 1`` degrees of freedom those intervals assume, and a seeded Monte Carlo run showed
    coverage of 0.87 to 0.92 at nominal 0.95 (docs/accuracy.md). Cpm uses the overall sigma and
    is reported only with both limits; its target defaults to the midpoint. A Shapiro-Wilk
    check is attached when ``3 <= n <= 5000``.
    """
    arr = _clean(data)
    _check_limits(lsl, usl)
    n = int(arr.size)
    mean = float(arr.mean())
    s_within = sigma_within(arr, subgroup_size, sigma_method)
    s_overall = sigma_overall(arr)
    if not s_overall > 0:
        raise ValueError("the data has no variation")
    two_sided = lsl is not None and usl is not None
    cp_v = cp(lsl, usl, s_within) if lsl is not None and usl is not None else None
    pp_v = cp(lsl, usl, s_overall) if lsl is not None and usl is not None else None
    cpk_v = cpk(mean, s_within, lsl, usl)
    ppk_v = cpk(mean, s_overall, lsl, usl)
    cpm_v: float | None = None
    cpm_ci: Interval | None = None
    tgt = target
    if lsl is not None and usl is not None:
        tgt = _cpm_target(lsl, usl, target)
        cpm_v = cpm(lsl, usl, mean, s_overall, tgt)
        cpm_ci = cpm_interval(cpm_v, n, mean, s_overall, tgt, alpha)
    norm_result = normality(arr, alpha) if 3 <= n <= 5000 else None
    return CapabilityReport(
        n=n,
        mean=mean,
        sigma_within=s_within,
        sigma_overall=s_overall,
        lsl=lsl,
        usl=usl,
        target=tgt,
        cp=cp_v,
        cpk=cpk_v,
        pp=pp_v,
        ppk=ppk_v,
        cpm=cpm_v,
        cp_ci=None,
        cpk_ci=None,
        pp_ci=cp_interval(pp_v, n, alpha) if pp_v is not None and two_sided else None,
        ppk_ci=cpk_interval(ppk_v, n, alpha),
        cpm_ci=cpm_ci,
        normality=norm_result,
    )
