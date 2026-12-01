"""Acceptance sampling and sample-size justification, computed from the distributions.

Nothing here is read from a published table: operating characteristics come from the binomial
and hypergeometric distributions, plans from a search over them, and tolerance factors from the
noncentral t distribution (one-sided) and from numerical integration (two-sided). Results can
be compared with standard tables, but the tables are not reproduced.

Notation: ``n`` sample size, ``c`` acceptance number (accept the lot when at most ``c``
nonconforming items are found), ``p`` fraction nonconforming, ``Pa`` probability of acceptance,
``C`` confidence, ``R`` reliability (fraction conforming, ``1 - p``).

Not regulatory advice. The choice of AQL, RQL, confidence and reliability is a risk decision
for the user's quality system.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal, overload

import numpy as np
import numpy.typing as npt
from scipy import integrate, optimize, stats

__all__ = [
    "SamplingPlan",
    "demonstrated_reliability",
    "k_one_sided",
    "k_two_sided",
    "lot_defectives",
    "oc_binomial",
    "oc_hypergeometric",
    "reliability_sample_size",
    "single_sampling_plan",
    "success_run_confidence",
    "success_run_reliability",
    "success_run_sample_size",
    "tolerance_sample_size",
]

FloatArray = npt.NDArray[np.float64]
Sided = Literal["one", "two"]
_MAX_N = 1_000_000


def _check_prob(name: str, value: float, *, open_low: bool = True) -> None:
    ok = (0.0 < value < 1.0) if open_low else (0.0 <= value < 1.0)
    if not ok:
        raise ValueError(f"{name} must be in {'(0, 1)' if open_low else '[0, 1)'}, got {value}")


def _check_nc(n: int, c: int) -> None:
    if n < 1:
        raise ValueError("n must be at least 1")
    if not 0 <= c < n:
        raise ValueError("c must satisfy 0 <= c < n")


@overload
def oc_binomial(n: int, c: int, p: float) -> float: ...
@overload
def oc_binomial(n: int, c: int, p: FloatArray) -> FloatArray: ...
def oc_binomial(n: int, c: int, p: float | FloatArray) -> float | FloatArray:
    """Probability of acceptance for an infinite lot (type B OC curve).

    ``Pa(p) = sum_{d=0}^{c} C(n, d) p**d (1 - p)**(n - d)``, the binomial CDF at ``c``: the
    probability that a random sample of ``n`` from a process running at fraction
    nonconforming ``p`` holds at most ``c`` nonconforming items.
    """
    _check_nc(n, c)
    out = stats.binom.cdf(c, n, p)
    return float(out) if np.ndim(out) == 0 else np.asarray(out, dtype=np.float64)


@overload
def oc_hypergeometric(lot_size: int, n: int, c: int, defectives: int) -> float: ...
@overload
def oc_hypergeometric(
    lot_size: int, n: int, c: int, defectives: npt.NDArray[np.int_]
) -> FloatArray: ...
def oc_hypergeometric(
    lot_size: int, n: int, c: int, defectives: int | npt.NDArray[np.int_]
) -> float | FloatArray:
    """Probability of acceptance for a finite lot (type A OC curve).

    The lot holds ``N`` items of which ``D`` are nonconforming; the sample is drawn without
    replacement.

    ``Pa(D) = sum_{d=0}^{c} C(D, d) C(N - D, n - d) / C(N, n)``, the hypergeometric CDF at ``c``.
    """
    _check_nc(n, c)
    if n > lot_size:
        raise ValueError("sample size cannot exceed the lot size")
    d = np.asarray(defectives)
    if np.any(d < 0) or np.any(d > lot_size):
        raise ValueError("defectives must be between 0 and the lot size")
    out = stats.hypergeom.cdf(c, lot_size, d, n)
    return float(out) if np.ndim(out) == 0 else np.asarray(out, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class SamplingPlan:
    """A single sampling plan ``(n, c)`` with its achieved risks.

    ``producer_risk = 1 - Pa(AQL)`` and ``consumer_risk = Pa(RQL)``.
    """

    n: int
    c: int
    aql: float
    rql: float
    pa_aql: float
    pa_rql: float
    model: str
    lot_size: int | None = None
    d_aql: int | None = None
    d_rql: int | None = None

    @property
    def producer_risk(self) -> float:
        """``1 - Pa(AQL)``: the chance of rejecting a lot at the AQL."""
        return 1.0 - self.pa_aql

    @property
    def consumer_risk(self) -> float:
        """``Pa(RQL)``: the chance of accepting a lot at the RQL."""
        return self.pa_rql


def lot_defectives(p: float, lot_size: int) -> int:
    """Nonconforming items in a lot of ``N`` at fraction ``p``: ``D = floor(p N + 1/2)``.

    Round half up, computed on the decimal value of ``p`` as written (``Fraction(repr(p))``),
    so ``0.025 * 100`` gives 3 and ``0.005 * 100`` gives 1. Python's ``round`` rounds half to
    even and would give 2 and 0.
    """
    if lot_size < 1:
        raise ValueError("lot_size must be at least 1")
    _check_prob("p", p, open_low=False)
    exact = Fraction(repr(p)) * lot_size
    return math.floor(exact + Fraction(1, 2))


def single_sampling_plan(
    aql: float,
    rql: float,
    alpha: float = 0.05,
    beta: float = 0.10,
    lot_size: int | None = None,
    max_n: int = 100_000,
) -> SamplingPlan:
    """Smallest single sampling plan with ``Pa(AQL) >= 1 - alpha`` and ``Pa(RQL) <= beta``.

    Without ``lot_size`` the binomial (type B) model is used. With a lot size the
    hypergeometric (type A) model is used, with ``D = floor(p N + 1/2)`` nonconforming items at
    each quality level (:func:`lot_defectives`, round half up); the plan records them as
    ``d_aql`` and ``d_rql``. When ``d_aql`` is 0, ``Pa(AQL)`` is 1 for every plan and the
    producer's risk is not tested: the plan is set by the RQL alone.

    Search: for ``c = 0, 1, 2, ...`` find the smallest ``n`` with ``Pa(RQL) <= beta`` (``Pa``
    falls as ``n`` grows, so bisection applies) and accept the first ``c`` whose ``n`` also
    meets ``Pa(AQL) >= 1 - alpha``. This gives the smallest feasible ``n``: for a smaller ``c``
    no ``n`` meets both conditions (a larger ``n`` only lowers ``Pa(AQL)``), and a larger
    ``c`` needs at least as large an ``n`` to meet the consumer condition (``Pa`` rises with
    ``c``). This is the usual two-point design of a single plan, solved exactly here rather
    than read from a nomograph or table.
    """
    _check_prob("aql", aql)
    _check_prob("rql", rql)
    _check_prob("alpha", alpha)
    _check_prob("beta", beta)
    if not rql > aql:
        raise ValueError("rql must be greater than aql")
    if lot_size is not None:
        if lot_size < 2:
            raise ValueError("lot_size must be at least 2")
        d_aql, d_rql = lot_defectives(aql, lot_size), lot_defectives(rql, lot_size)
        if d_rql <= d_aql:
            raise ValueError("the lot is too small to tell the AQL from the RQL")
        upper = lot_size

        def pa(n: int, c: int, q: float) -> float:
            d = d_aql if q == aql else d_rql
            return oc_hypergeometric(lot_size, n, c, d)

        model = "hypergeometric"
    else:
        upper = max_n

        def pa(n: int, c: int, q: float) -> float:
            return oc_binomial(n, c, q)

        model = "binomial"

    for c in range(upper):
        lo = c + 1
        if lo > upper or pa(upper, c, rql) > beta:
            break
        hi = upper
        while lo < hi:
            mid = (lo + hi) // 2
            if pa(mid, c, rql) <= beta:
                hi = mid
            else:
                lo = mid + 1
        n = lo
        pa_aql = pa(n, c, aql)
        if pa_aql >= 1.0 - alpha:
            if lot_size is None:
                return SamplingPlan(n, c, aql, rql, pa_aql, pa(n, c, rql), model)
            return SamplingPlan(
                n, c, aql, rql, pa_aql, pa(n, c, rql), model, lot_size, d_aql, d_rql
            )
    raise ValueError(f"no plan with n <= {upper} meets both risks")


def success_run_sample_size(confidence: float, reliability: float) -> int:
    """Success-run theorem: the smallest ``n`` with ``R**n <= 1 - C``.

    If ``n`` items are tested and none fails, reliability ``R`` is demonstrated at confidence
    ``C`` when ``1 - R**n >= C``, so ``n = ceil(ln(1 - C) / ln(R))``. This is the binomial
    zero-failure case of :func:`reliability_sample_size` and also the sample size for a
    one-sided nonparametric tolerance bound at the sample extreme.
    """
    return reliability_sample_size(confidence, reliability, 0)


def success_run_reliability(n: int, confidence: float) -> float:
    """Reliability demonstrated by ``n`` passes and no failures: ``R = (1 - C)**(1 / n)``."""
    _check_prob("confidence", confidence)
    if n < 1:
        raise ValueError("n must be at least 1")
    return float((1.0 - confidence) ** (1.0 / n))


def success_run_confidence(n: int, reliability: float) -> float:
    """Confidence that reliability is at least ``R`` after ``n`` passes: ``C = 1 - R**n``."""
    _check_prob("reliability", reliability)
    if n < 1:
        raise ValueError("n must be at least 1")
    return float(1.0 - reliability**n)


def reliability_sample_size(confidence: float, reliability: float, failures: int = 0) -> int:
    """Smallest ``n`` that demonstrates reliability ``R`` at confidence ``C`` with ``f`` failures.

    This is an attribute plan with acceptance number ``f``.

    ``n`` is the smallest integer with ``P(X <= f) <= 1 - C`` for ``X ~ Binomial(n, 1 - R)``:
    if the true reliability were only ``R``, a result this good would occur with probability
    at most ``1 - C``. With ``f = 0`` this is the success-run theorem. Solved by exact search
    over ``n``, not by a table.
    """
    _check_prob("confidence", confidence)
    _check_prob("reliability", reliability)
    if failures < 0:
        raise ValueError("failures must be non-negative")
    target = 1.0 - confidence

    def ok(n: int) -> bool:
        return bool(stats.binom.cdf(failures, n, 1.0 - reliability) <= target * (1 + 1e-12))

    hi = max(failures + 1, 1)
    while not ok(hi):
        hi *= 2
        if hi > _MAX_N:
            raise ValueError("sample size exceeds 1 000 000")
    lo = max(failures + 1, 1)
    while lo < hi:
        mid = (lo + hi) // 2
        if ok(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def demonstrated_reliability(n: int, failures: int, confidence: float) -> float:
    """Lower confidence bound on reliability after ``f`` failures in ``n`` trials.

    The exact (Clopper-Pearson) one-sided bound: ``R_L = 1 - p_U`` with ``p_U`` the upper
    ``C`` quantile of ``Beta(f + 1, n - f)``, equivalently the ``p`` with
    ``P(X <= f) = 1 - C`` for ``X ~ Binomial(n, p)``. Source: Clopper and Pearson (1934),
    *Biometrika* 26(4), 404-413. With ``f = 0`` this equals :func:`success_run_reliability`.
    """
    _check_prob("confidence", confidence)
    if not 0 <= failures < n:
        raise ValueError("failures must satisfy 0 <= failures < n")
    p_upper = float(stats.beta.ppf(confidence, failures + 1, n - failures))
    return 1.0 - p_upper


def k_one_sided(n: int, coverage: float, confidence: float) -> float:
    """Exact one-sided normal tolerance factor ``k1``.

    ``xbar + k1 s`` (or ``xbar - k1 s``) bounds at least a fraction ``coverage`` of the
    population with confidence ``confidence``.

    ``k1 = t'_{C}(n - 1, delta) / sqrt(n)`` with ``t'_C`` the ``C`` quantile of the noncentral
    t distribution with ``n - 1`` degrees of freedom and noncentrality ``delta = z_p sqrt(n)``.
    Derivation: the bound covers ``p`` when ``xbar + k s >= mu + z_p sigma``, that is when
    ``sqrt(n) (mu + z_p sigma - xbar) / s <= k sqrt(n)``, and the left side is noncentral t.
    Source: NIST/SEMATECH e-Handbook of Statistical Methods, Section 7.2.6.3, "Tolerance
    intervals for a normal distribution"
    (https://www.itl.nist.gov/div898/handbook/prc/section2/prc263.htm), which gives
    ``k1 = t_{alpha, N-1, delta} / sqrt(N)`` with ``delta = z_p sqrt(N)``.
    """
    _check_tol_args(n, coverage, confidence)
    zp = float(stats.norm.ppf(coverage))
    return float(stats.nct.ppf(confidence, n - 1, zp * math.sqrt(n))) / math.sqrt(n)


def _check_tol_args(n: int, coverage: float, confidence: float) -> None:
    if n < 2:
        raise ValueError("n must be at least 2")
    _check_prob("coverage", coverage)
    _check_prob("confidence", confidence)


def _two_sided_confidence(n: int, coverage: float, k: float) -> float:
    """Confidence that ``xbar +- k s`` covers at least ``coverage`` (see :func:`k_two_sided`)."""
    df = n - 1

    def r_of(x: float) -> float:
        # Phi(x + r) - Phi(x - r) = p  <=>  P(chi'^2_1(x^2) <= r^2) = p.
        if x == 0.0:
            return math.sqrt(float(stats.chi2.ppf(coverage, 1)))
        return math.sqrt(float(stats.ncx2.ppf(coverage, 1, x * x)))

    def integrand(x: float) -> float:
        r = r_of(x)
        return math.exp(-n * x * x / 2.0) * float(stats.chi2.sf(df * r * r / (k * k), df))

    upper = 10.0 / math.sqrt(n)
    value, _ = integrate.quad(integrand, 0.0, upper, epsabs=1e-12, epsrel=1e-10, limit=200)
    return math.sqrt(2.0 * n / math.pi) * value


def k_two_sided(n: int, coverage: float, confidence: float) -> float:
    """Exact two-sided normal tolerance factor ``k2``.

    ``xbar +- k2 s`` contains at least a fraction ``coverage`` of the population with
    confidence ``confidence``. With ``xbar - mu = x sigma`` (``x ~ N(0, 1/n)``) the interval
    covers ``p`` exactly when ``k s >= r(x) sigma``, where ``Phi(x + r) - Phi(x - r) = p``.
    Since ``(n - 1) s**2 / sigma**2`` is chi-square with ``n - 1`` degrees of freedom and
    independent of ``xbar``::

        C(k) = sqrt(2 n / pi) * integral_0^inf exp(-n x**2 / 2)
                                  P(chi2_{n-1} >= (n - 1) r(x)**2 / k**2) dx

    and ``k2`` solves ``C(k) = confidence`` (bracketing root search). ``r(x)**2`` is the ``p``
    quantile of a noncentral chi-square with 1 degree of freedom and noncentrality ``x**2``.
    The integral is truncated at ``x = 10 / sqrt(n)`` (ten standard deviations of ``xbar``).
    The derivation is given above in full; the tests check it against seeded Monte Carlo
    coverage and against Howe's (1969) approximation as printed in the NIST/SEMATECH
    e-Handbook, Section 7.2.6.3, which NIST describes as approximate.
    """
    _check_tol_args(n, coverage, confidence)

    def gap(k: float) -> float:
        return _two_sided_confidence(n, coverage, k) - confidence

    lo = float(stats.norm.ppf((1.0 + coverage) / 2.0)) * 0.5
    hi = 2.0 * lo + 1.0
    while gap(hi) < 0:
        hi *= 2.0
        if hi > 1e6:
            raise ValueError("tolerance factor exceeds 1e6")
    return float(optimize.brentq(gap, lo, hi, xtol=1e-12, rtol=1e-12))


def tolerance_sample_size(
    coverage: float, confidence: float, k_max: float, sided: Sided = "two"
) -> tuple[int, float]:
    """Smallest ``n`` whose normal tolerance factor is at most ``k_max``; returns ``(n, k)``.

    Use: if the spec limits sit ``k_max`` sample standard deviations from the expected mean
    (for example ``k_max = (USL - mean) / s`` from a pilot run), a sample of ``n`` gives a
    tolerance interval inside the specification with that coverage and confidence. ``k``
    falls as ``n`` grows towards ``z_p`` (one-sided) or ``z_{(1+p)/2}`` (two-sided), so
    ``k_max`` must exceed that limit.
    """
    _check_prob("coverage", coverage)
    _check_prob("confidence", confidence)
    factor: Callable[[int, float, float], float]
    if sided == "one":
        floor = float(stats.norm.ppf(coverage))
        factor = k_one_sided
    elif sided == "two":
        floor = float(stats.norm.ppf((1.0 + coverage) / 2.0))
        factor = k_two_sided
    else:
        raise ValueError("sided must be 'one' or 'two'")
    if not k_max > floor:
        raise ValueError(f"k_max must exceed the large-sample limit {floor:.4f}")
    hi = 2
    while factor(hi, coverage, confidence) > k_max:
        hi *= 2
        if hi > _MAX_N:
            raise ValueError("sample size exceeds 1 000 000")
    lo = max(2, hi // 2)
    while lo < hi:
        mid = (lo + hi) // 2
        if factor(mid, coverage, confidence) <= k_max:
            hi = mid
        else:
            lo = mid + 1
    return lo, factor(lo, coverage, confidence)
