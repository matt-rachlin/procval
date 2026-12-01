"""Shewhart control charts with limits from a baseline (phase I) set of points.

Variables charts: Xbar-R, Xbar-S and individuals with moving range (I-MR). Attributes charts:
p, np, c and u. Formulas follow Montgomery, *Introduction to Statistical Quality Control*
(8th ed., chapters "Control Charts for Variables" and "Control Charts for Attributes") and
ASTM E2587. Limits are three-sigma limits; a lower
limit that would fall below zero is set to zero where the statistic cannot be negative.

``baseline`` is the number of leading subgroups (or points) used to compute the limits; the
limits are then applied to every point. ``None`` means all points form the baseline.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from procval.control.constants import chart_constants, d2

__all__ = [
    "DISPERSION_CHARTS",
    "Chart",
    "c_chart",
    "imr_chart",
    "np_chart",
    "p_chart",
    "u_chart",
    "xbar_r_chart",
    "xbar_s_chart",
]

FloatArray = npt.NDArray[np.float64]

#: Names of the charts that plot a dispersion statistic (range, standard deviation, moving
#: range). Their statistics are skewed, and moving ranges are correlated, so the zone and run
#: rules (tests 2 and up) give many false alarms on them; the command line applies test 1 only
#: to these charts unless asked for more (docs/accuracy.md has the measured rates).
DISPERSION_CHARTS = frozenset({"R", "S", "MR"})


@dataclass(frozen=True, slots=True)
class Chart:
    """One plotted statistic with its limits.

    ``sigma`` is the estimated standard deviation of the plotted statistic at each point, so the
    zones used by the Western Electric and Nelson rules are ``center +/- k * sigma``.
    """

    name: str
    values: FloatArray
    center: FloatArray
    lcl: FloatArray
    ucl: FloatArray
    sigma: FloatArray
    baseline: int

    def out_of_limits(self) -> list[int]:
        """Indices of points strictly above the UCL or strictly below the LCL."""
        mask = (self.values > self.ucl) | (self.values < self.lcl)
        return [int(i) for i in np.flatnonzero(mask)]


def _as_float(values: Sequence[float] | FloatArray, name: str) -> FloatArray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional sequence")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _baseline(baseline: int | None, size: int, minimum: int) -> int:
    k = size if baseline is None else baseline
    if k < minimum or k > size:
        raise ValueError(f"baseline must be between {minimum} and {size}, got {k}")
    return k


def _subgroups(data: Sequence[Sequence[float]] | FloatArray) -> FloatArray:
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 2:
        raise ValueError("subgroup data must be a 2-D array with at least two columns")
    if not np.all(np.isfinite(arr)):
        raise ValueError("subgroup data contains non-finite values")
    return arr


def _full(value: float, size: int) -> FloatArray:
    return np.full(size, value, dtype=np.float64)


def xbar_r_chart(
    data: Sequence[Sequence[float]] | FloatArray, baseline: int | None = None
) -> tuple[Chart, Chart]:
    """Xbar and R charts for subgroups of equal size ``n`` (rows are subgroups).

    Formulas (Montgomery, ISQC, 8th ed., chapter "Control Charts for Variables"; ASTM E2587)::

        Xbar chart: CL = Xbarbar, limits Xbarbar +/- A2 * Rbar, sigma_xbar = Rbar / (d2 sqrt(n))
        R chart:    CL = Rbar, LCL = D3 * Rbar, UCL = D4 * Rbar, sigma_R = d3 * Rbar / d2

    Xbarbar and Rbar are averaged over the first ``baseline`` subgroups.
    """
    arr = _subgroups(data)
    m, n = arr.shape
    k = _baseline(baseline, m, 1)
    const = chart_constants(n)
    means = arr.mean(axis=1)
    ranges = arr.max(axis=1) - arr.min(axis=1)
    grand = float(means[:k].mean())
    rbar = float(ranges[:k].mean())
    xbar = Chart(
        name="Xbar",
        values=means,
        center=_full(grand, m),
        lcl=_full(grand - const.A2 * rbar, m),
        ucl=_full(grand + const.A2 * rbar, m),
        sigma=_full(rbar / (const.d2 * np.sqrt(n)), m),
        baseline=k,
    )
    rchart = Chart(
        name="R",
        values=ranges,
        center=_full(rbar, m),
        lcl=_full(const.D3 * rbar, m),
        ucl=_full(const.D4 * rbar, m),
        sigma=_full(const.d3 * rbar / const.d2, m),
        baseline=k,
    )
    return xbar, rchart


def xbar_s_chart(
    data: Sequence[Sequence[float]] | FloatArray, baseline: int | None = None
) -> tuple[Chart, Chart]:
    """Xbar and S charts for subgroups of equal size ``n`` (rows are subgroups).

    Formulas (Montgomery, ISQC, 8th ed., chapter "Control Charts for Variables"; ASTM E2587)::

        Xbar chart: CL = Xbarbar, limits Xbarbar +/- A3 * Sbar, sigma_xbar = Sbar / (c4 sqrt(n))
        S chart:    CL = Sbar, LCL = B3 * Sbar, UCL = B4 * Sbar,
                    sigma_S = Sbar * sqrt(1 - c4**2) / c4

    ``s`` is the subgroup standard deviation with divisor ``n - 1``.
    """
    arr = _subgroups(data)
    m, n = arr.shape
    k = _baseline(baseline, m, 1)
    const = chart_constants(n)
    means = arr.mean(axis=1)
    sds = arr.std(axis=1, ddof=1)
    grand = float(means[:k].mean())
    sbar = float(sds[:k].mean())
    xbar = Chart(
        name="Xbar",
        values=means,
        center=_full(grand, m),
        lcl=_full(grand - const.A3 * sbar, m),
        ucl=_full(grand + const.A3 * sbar, m),
        sigma=_full(sbar / (const.c4 * np.sqrt(n)), m),
        baseline=k,
    )
    schart = Chart(
        name="S",
        values=sds,
        center=_full(sbar, m),
        lcl=_full(const.B3 * sbar, m),
        ucl=_full(const.B4 * sbar, m),
        sigma=_full(sbar * np.sqrt(1.0 - const.c4**2) / const.c4, m),
        baseline=k,
    )
    return xbar, schart


def imr_chart(
    values: Sequence[float] | FloatArray, baseline: int | None = None
) -> tuple[Chart, Chart]:
    """Individuals (I) and moving range (MR) charts with moving ranges of span 2.

    Formulas (Montgomery, ISQC, 8th ed., chapter "Control Charts for Variables"; ASTM E2587)::

        MR_i = |x_i - x_(i-1)|,  MRbar averaged over the baseline moving ranges
        I chart:  CL = xbar, limits xbar +/- 3 * MRbar / d2(2)   (3 / d2(2) = E2 = 2.660)
        MR chart: CL = MRbar, LCL = 0, UCL = D4(2) * MRbar        (D4(2) = 3.267)

    The MR chart has one fewer point than the I chart; its first value is the range of points
    0 and 1, and its arrays are aligned to the later point of each pair (index 0 of the MR
    chart is individual 1). ``baseline`` counts individual points (at least 2).
    """
    x = _as_float(values, "values")
    if x.size < 2:
        raise ValueError("an individuals chart needs at least two points")
    k = _baseline(baseline, x.size, 2)
    const = chart_constants(2)
    mr = np.abs(np.diff(x))
    mrbar = float(mr[: k - 1].mean())
    center = float(x[:k].mean())
    sigma = mrbar / d2(2)
    ichart = Chart(
        name="I",
        values=x,
        center=_full(center, x.size),
        lcl=_full(center - 3.0 * sigma, x.size),
        ucl=_full(center + 3.0 * sigma, x.size),
        sigma=_full(sigma, x.size),
        baseline=k,
    )
    mrchart = Chart(
        name="MR",
        values=mr,
        center=_full(mrbar, mr.size),
        lcl=_full(const.D3 * mrbar, mr.size),
        ucl=_full(const.D4 * mrbar, mr.size),
        sigma=_full(const.d3 * mrbar / const.d2, mr.size),
        baseline=k - 1,
    )
    return ichart, mrchart


def _counts_and_sizes(
    counts: Sequence[float] | FloatArray, sizes: Sequence[float] | FloatArray | float
) -> tuple[FloatArray, FloatArray]:
    c = _as_float(counts, "counts")
    if np.any(c < 0):
        raise ValueError("counts must be non-negative")
    n = np.broadcast_to(np.asarray(sizes, dtype=np.float64), c.shape).astype(np.float64)
    if np.any(n <= 0) or not np.all(np.isfinite(n)):
        raise ValueError("sample sizes must be positive and finite")
    return c, n


def p_chart(
    defectives: Sequence[float] | FloatArray,
    sizes: Sequence[float] | FloatArray | float,
    baseline: int | None = None,
) -> Chart:
    """Fraction nonconforming (p) chart; sample sizes may vary from point to point.

    Formulas (Montgomery, ISQC, 8th ed., chapter "Control Charts for Attributes")::

        p_i = D_i / n_i,  pbar = sum(D_i) / sum(n_i) over the baseline
        limits_i = pbar +/- 3 * sqrt(pbar * (1 - pbar) / n_i), clipped to [0, 1]
    """
    d, n = _counts_and_sizes(defectives, sizes)
    if np.any(d > n):
        raise ValueError("defectives cannot exceed the sample size")
    k = _baseline(baseline, d.size, 1)
    pbar = float(d[:k].sum() / n[:k].sum())
    sigma = np.sqrt(pbar * (1.0 - pbar) / n)
    return Chart(
        name="p",
        values=d / n,
        center=_full(pbar, d.size),
        lcl=np.clip(pbar - 3.0 * sigma, 0.0, 1.0),
        ucl=np.clip(pbar + 3.0 * sigma, 0.0, 1.0),
        sigma=sigma,
        baseline=k,
    )


def np_chart(
    defectives: Sequence[float] | FloatArray, size: float, baseline: int | None = None
) -> Chart:
    """Number nonconforming (np) chart for a constant sample size ``n``.

    Formulas (Montgomery, ISQC, 8th ed., chapter "Control Charts for Attributes")::

        pbar = mean(D_i) / n over the baseline
        CL = n * pbar, limits n * pbar +/- 3 * sqrt(n * pbar * (1 - pbar)), LCL clipped at 0
    """
    d, n = _counts_and_sizes(defectives, size)
    if np.any(d > n):
        raise ValueError("defectives cannot exceed the sample size")
    k = _baseline(baseline, d.size, 1)
    pbar = float(d[:k].mean() / size)
    center = size * pbar
    sigma = float(np.sqrt(size * pbar * (1.0 - pbar)))
    return Chart(
        name="np",
        values=d,
        center=_full(center, d.size),
        lcl=_full(max(0.0, center - 3.0 * sigma), d.size),
        ucl=_full(center + 3.0 * sigma, d.size),
        sigma=_full(sigma, d.size),
        baseline=k,
    )


def c_chart(counts: Sequence[float] | FloatArray, baseline: int | None = None) -> Chart:
    """Count of nonconformities (c) chart for a constant inspection unit.

    Formulas (Montgomery, ISQC, 8th ed., chapter "Control Charts for Attributes")::

        CL = cbar, limits cbar +/- 3 * sqrt(cbar), LCL clipped at 0
    """
    c = _as_float(counts, "counts")
    if np.any(c < 0):
        raise ValueError("counts must be non-negative")
    k = _baseline(baseline, c.size, 1)
    cbar = float(c[:k].mean())
    sigma = float(np.sqrt(cbar))
    return Chart(
        name="c",
        values=c,
        center=_full(cbar, c.size),
        lcl=_full(max(0.0, cbar - 3.0 * sigma), c.size),
        ucl=_full(cbar + 3.0 * sigma, c.size),
        sigma=_full(sigma, c.size),
        baseline=k,
    )


def u_chart(
    counts: Sequence[float] | FloatArray,
    units: Sequence[float] | FloatArray | float,
    baseline: int | None = None,
) -> Chart:
    """Nonconformities per unit (u) chart; the number of inspection units may vary.

    Formulas (Montgomery, ISQC, 8th ed., chapter "Control Charts for Attributes")::

        u_i = c_i / n_i,  ubar = sum(c_i) / sum(n_i) over the baseline
        limits_i = ubar +/- 3 * sqrt(ubar / n_i), LCL clipped at 0
    """
    c, n = _counts_and_sizes(counts, units)
    k = _baseline(baseline, c.size, 1)
    ubar = float(c[:k].sum() / n[:k].sum())
    sigma = np.sqrt(ubar / n)
    return Chart(
        name="u",
        values=c / n,
        center=_full(ubar, c.size),
        lcl=np.maximum(ubar - 3.0 * sigma, 0.0),
        ucl=ubar + 3.0 * sigma,
        sigma=sigma,
        baseline=k,
    )
