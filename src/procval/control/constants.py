"""Control chart constants computed from first principles.

Nothing here is typed in from a table. Every constant comes from the distribution of the range
or of the sample standard deviation of ``n`` independent standard normal variables, evaluated by
numerical integration (``d2``, ``d3``) or by the gamma function (``c4``). The derived factors
(``A2``, ``D3``, ``D4``, ``A3``, ``B3``, ``B4`` and the rest) follow the definitions in
Montgomery, *Introduction to Statistical Quality Control*, 8th ed., appendix table "Factors
for Constructing Variables Control Charts" and chapter "Control Charts for Variables", and in
ASTM E2587 (Standard Practice for Use of Control Charts in Statistical Process Control). The
tests compare them with the published table values for n = 2 to 10.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache

import numpy as np
import numpy.typing as npt
from scipy import integrate, special, stats

__all__ = [
    "ChartConstants",
    "c4",
    "chart_constants",
    "d2",
    "d3",
]

_MAX_N = 100


def _check_n(n: int) -> None:
    if not isinstance(n, int) or isinstance(n, bool):
        raise TypeError(f"subgroup size must be an int, got {type(n).__name__}")
    if n < 2 or n > _MAX_N:
        raise ValueError(f"subgroup size must be between 2 and {_MAX_N}, got {n}")


@cache
def c4(n: int) -> float:
    r"""Bias-correction constant for the sample standard deviation, ``E[s] = c4 * sigma``.

    Formula::

        c4(n) = sqrt(2 / (n - 1)) * Gamma(n / 2) / Gamma((n - 1) / 2)

    Source: Montgomery, *Introduction to Statistical Quality Control*, 8th ed.,
    chapter "Control Charts for Variables" and its appendix table "Factors for Constructing
    Variables Control Charts"; ASTM E2587. Evaluated with log-gamma for numerical stability.
    """
    _check_n(n)
    log_ratio = special.gammaln(n / 2.0) - special.gammaln((n - 1) / 2.0)
    return math.sqrt(2.0 / (n - 1)) * math.exp(float(log_ratio))


def _range_survival_grid(n: int) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Survival function ``1 - F_W(w)`` of the range of ``n`` iid standard normals on a grid.

    ``F_W(w) = n * integral phi(x) * (Phi(x + w) - Phi(x))**(n - 1) dx`` over the real line
    (Hartley 1942, Biometrika 32, 334-348; David and Nagaraja, *Order Statistics*, 3rd ed.,
    2003). Composite Simpson rule on ``x`` in [-10, 10] with step 0.005 and on ``w`` in
    [0, 14] with step 0.005; the neglected tails are below 1e-20.
    """
    x = np.linspace(-10.0, 10.0, 4001)
    w = np.linspace(0.0, 14.0, 2801)
    phi = stats.norm.pdf(x)
    cdf_x = stats.norm.cdf(x)
    survival = np.empty_like(w)
    for start in range(0, w.size, 256):
        block = w[start : start + 256, None]
        inner = phi * (stats.norm.cdf(x + block) - cdf_x) ** (n - 1)
        survival[start : start + 256] = 1.0 - n * integrate.simpson(inner, x=x, axis=1)
    return w, survival


@cache
def d2(n: int) -> float:
    r"""Mean of the relative range, ``E[R] = d2 * sigma`` for normal subgroups of size ``n``.

    Formula (Tippett 1925, Biometrika 17, 364-387)::

        d2(n) = integral over x of [1 - Phi(x)**n - (1 - Phi(x))**n] dx

    Source for its use: Montgomery, *Introduction to Statistical Quality Control*, 8th ed.,
    chapter "Control Charts for Variables"; ASTM E2587.
    """
    _check_n(n)

    def integrand(x: float) -> float:
        p = float(stats.norm.cdf(x))
        q = float(stats.norm.sf(x))
        return 1.0 - p**n - q**n

    value, _ = integrate.quad(integrand, -12.0, 12.0, epsabs=1e-13, epsrel=1e-12, limit=200)
    return float(value)


@cache
def d3(n: int) -> float:
    r"""Standard deviation of the relative range, ``sd(R) = d3 * sigma``.

    Formula::

        E[W**2] = 2 * integral_0^inf w * (1 - F_W(w)) dw
        d3(n)   = sqrt(E[W**2] - d2(n)**2)

    with ``F_W`` the CDF of the range (Hartley 1942). Source for its use: Montgomery,
    *Introduction to Statistical Quality Control*, 8th ed., chapter "Control Charts for Variables".
    """
    _check_n(n)

    w, survival = _range_survival_grid(n)
    second_moment = float(integrate.simpson(2.0 * w * survival, x=w))
    return math.sqrt(second_moment - d2(n) ** 2)


@dataclass(frozen=True, slots=True)
class ChartConstants:
    """Control chart factors for subgroups of size ``n``.

    Definitions (Montgomery, *Introduction to Statistical Quality Control*, 8th ed.,
    appendix table "Factors for Constructing Variables Control Charts"; ASTM E2587)::

        A  = 3 / sqrt(n)
        A2 = 3 / (d2 * sqrt(n))
        A3 = 3 / (c4 * sqrt(n))
        D1 = max(0, d2 - 3 d3)       D2 = d2 + 3 d3
        D3 = max(0, 1 - 3 d3 / d2)   D4 = 1 + 3 d3 / d2
        B3 = max(0, 1 - 3 sqrt(1 - c4**2) / c4)
        B4 = 1 + 3 sqrt(1 - c4**2) / c4
        B5 = max(0, c4 - 3 sqrt(1 - c4**2))
        B6 = c4 + 3 sqrt(1 - c4**2)
        E2 = 3 / d2                  (individuals chart from moving ranges of span n)
    """

    n: int
    d2: float
    d3: float
    c4: float
    A: float
    A2: float
    A3: float
    D1: float
    D2: float
    D3: float
    D4: float
    B3: float
    B4: float
    B5: float
    B6: float
    E2: float


@cache
def chart_constants(n: int) -> ChartConstants:
    """Return every control chart factor for subgroup size ``n``; see :class:`ChartConstants`."""
    _check_n(n)
    d2_n, d3_n, c4_n = d2(n), d3(n), c4(n)
    root_n = math.sqrt(n)
    s_spread = math.sqrt(1.0 - c4_n**2)
    return ChartConstants(
        n=n,
        d2=d2_n,
        d3=d3_n,
        c4=c4_n,
        A=3.0 / root_n,
        A2=3.0 / (d2_n * root_n),
        A3=3.0 / (c4_n * root_n),
        D1=max(0.0, d2_n - 3.0 * d3_n),
        D2=d2_n + 3.0 * d3_n,
        D3=max(0.0, 1.0 - 3.0 * d3_n / d2_n),
        D4=1.0 + 3.0 * d3_n / d2_n,
        B3=max(0.0, 1.0 - 3.0 * s_spread / c4_n),
        B4=1.0 + 3.0 * s_spread / c4_n,
        B5=max(0.0, c4_n - 3.0 * s_spread),
        B6=c4_n + 3.0 * s_spread,
        E2=3.0 / d2_n,
    )
