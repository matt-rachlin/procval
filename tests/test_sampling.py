"""Acceptance sampling and sample sizes against closed forms, brute-force search, a fetchable
approximation and seeded Monte Carlo coverage.

Every expected value names where it comes from. No standard sampling table is reproduced.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats

from procval.sampling import (
    demonstrated_reliability,
    k_one_sided,
    k_two_sided,
    lot_defectives,
    oc_binomial,
    oc_hypergeometric,
    reliability_sample_size,
    single_sampling_plan,
    success_run_confidence,
    success_run_reliability,
    success_run_sample_size,
    tolerance_sample_size,
)


def test_oc_binomial_closed_form() -> None:
    """n = 10, c = 1, p = 0.1 (closed form): 0.9**10 + 10 * 0.1 * 0.9**9 = 1.9 * 0.9**9.
    c = 0: (1 - p)**n."""
    assert oc_binomial(10, 1, 0.1) == pytest.approx(1.9 * 0.9**9, rel=1e-12)
    assert oc_binomial(20, 0, 0.05) == pytest.approx(0.95**20, rel=1e-12)
    curve = oc_binomial(10, 1, np.array([0.0, 0.1, 1.0]))
    assert curve.tolist() == pytest.approx([1.0, 1.9 * 0.9**9, 0.0])


def test_oc_hypergeometric_closed_form() -> None:
    """N = 10, n = 2, c = 0, D = 2 (closed form): C(8, 2) / C(10, 2) = 28 / 45.
    c = 1: 1 - C(2, 2) C(8, 0) / C(10, 2) = 1 - 1/45."""
    assert oc_hypergeometric(10, 2, 0, 2) == pytest.approx(28 / 45, rel=1e-12)
    assert oc_hypergeometric(10, 2, 1, 2) == pytest.approx(44 / 45, rel=1e-12)
    with pytest.raises(ValueError):
        oc_hypergeometric(5, 6, 0, 1)


def test_hypergeometric_tends_to_binomial() -> None:
    """For a lot much larger than the sample, sampling without replacement approaches the
    binomial (limit of the hypergeometric). N = 10**6, D = 2 * 10**4 (p = 0.02), n = 50, c = 2:
    the two agree to 1e-3."""
    assert oc_hypergeometric(10**6, 50, 2, 20_000) == pytest.approx(
        oc_binomial(50, 2, 0.02), abs=1e-3
    )


@settings(max_examples=100, deadline=None)
@given(st.integers(2, 300), st.data())
def test_oc_curve_decreasing(n: int, data: st.DataObject) -> None:
    """Property: Pa falls as p rises, rises with c and falls with n."""
    c = data.draw(st.integers(0, n - 1))
    ps = np.linspace(0.0, 1.0, 41)
    pa = oc_binomial(n, c, ps)
    assert np.all(np.diff(pa) <= 1e-12)
    if c + 1 < n:
        assert np.all(oc_binomial(n, c + 1, ps) >= pa - 1e-12)
    assert np.all(oc_binomial(n + 1, c, ps) <= pa + 1e-12)


def _brute_force(aql: float, rql: float, alpha: float, beta: float) -> tuple[int, int]:
    for n in range(1, 2000):
        for c in range(n):
            if stats.binom.cdf(c, n, aql) >= 1 - alpha and stats.binom.cdf(c, n, rql) <= beta:
                return n, c
    raise AssertionError("no plan")


@pytest.mark.parametrize(
    ("aql", "rql", "alpha", "beta"),
    [(0.01, 0.05, 0.05, 0.10), (0.02, 0.10, 0.05, 0.10), (0.005, 0.04, 0.05, 0.05)],
)
def test_plan_search_matches_brute_force(aql: float, rql: float, alpha: float, beta: float) -> None:
    """Independent computation: exhaustive search over every (n, c) with n < 2000 using
    scipy.stats.binom directly; the smallest n (and smallest c at that n) must agree."""
    plan = single_sampling_plan(aql, rql, alpha, beta)
    assert (plan.n, plan.c) == _brute_force(aql, rql, alpha, beta)
    assert plan.producer_risk <= alpha
    assert plan.consumer_risk <= beta


def test_zero_acceptance_plan_closed_form() -> None:
    """With AQL so small that c = 0 meets the producer risk, the plan is c = 0 and
    n = ceil(ln(beta) / ln(1 - RQL)) (closed form): ln(0.1) / ln(0.9) = 21.85, so n = 22;
    then Pa(AQL) = 0.999**22 = 0.978 >= 0.95."""
    plan = single_sampling_plan(0.001, 0.10, 0.05, 0.10)
    assert (plan.n, plan.c) == (22, 0)
    assert plan.pa_aql == pytest.approx(0.999**22)


def test_hypergeometric_plan() -> None:
    """Lot of 500 at AQL 1 % (D = 5) and RQL 8 % (D = 40): the plan must meet both risks under
    the hypergeometric model. Observed on 2026-12-01: the hypergeometric plan is n = 63, c = 2
    and the binomial plan n = 65, c = 2; the test asserts only that the finite-lot plan is not
    larger here."""
    plan = single_sampling_plan(0.01, 0.08, lot_size=500)
    assert plan.model == "hypergeometric"
    assert oc_hypergeometric(500, plan.n, plan.c, 5) >= 0.95
    assert oc_hypergeometric(500, plan.n, plan.c, 40) <= 0.10
    assert plan.n <= single_sampling_plan(0.01, 0.08).n


def test_success_run_closed_form() -> None:
    """Success-run theorem (closed form): n = ceil(ln(1 - C) / ln R).

    C = R = 0.95: ln 0.05 / ln 0.95 = 58.40 -> 59. C = R = 0.90: 21.85 -> 22.
    C = 0.75, R = 0.5: ln 0.25 / ln 0.5 = 2 exactly -> 2 (no rounding up from float error).
    Inverses: R = 0.05**(1/59), C = 1 - 0.95**59.
    """
    assert success_run_sample_size(0.95, 0.95) == 59
    assert success_run_sample_size(0.90, 0.90) == 22
    assert success_run_sample_size(0.75, 0.5) == 2
    assert success_run_reliability(59, 0.95) == pytest.approx(0.05 ** (1 / 59))
    assert success_run_confidence(59, 0.95) == pytest.approx(1 - 0.95**59)
    assert success_run_confidence(59, 0.95) >= 0.95
    assert success_run_confidence(58, 0.95) < 0.95


def test_reliability_with_failures_matches_definition() -> None:
    """f = 1, C = R = 0.95 (definition): n is the smallest with
    0.95**n + n * 0.05 * 0.95**(n - 1) <= 0.05, found here by a plain loop."""
    n = 1
    while 0.95**n + n * 0.05 * 0.95 ** (n - 1) > 0.05:
        n += 1
    assert reliability_sample_size(0.95, 0.95, 1) == n


def test_demonstrated_reliability_consistent() -> None:
    """With f = 0 the Clopper-Pearson bound is (1 - C)**(1/n) (closed form: Beta(1, n) has
    CDF 1 - (1 - x)**n). With f = 1, n = 93, C = 0.95, the binomial CDF at the bound equals
    1 - C (definition)."""
    assert demonstrated_reliability(59, 0, 0.95) == pytest.approx(0.05 ** (1 / 59), rel=1e-10)
    r = demonstrated_reliability(93, 1, 0.95)
    assert stats.binom.cdf(1, 93, 1 - r) == pytest.approx(0.05, rel=1e-8)


@settings(max_examples=60, deadline=None)
@given(st.floats(0.5, 0.995), st.floats(0.5, 0.999), st.integers(0, 3))
def test_sample_size_monotone(conf: float, rel: float, failures: int) -> None:
    """Properties: n rises with confidence, with reliability and with allowed failures."""
    n = reliability_sample_size(conf, rel, failures)
    assert reliability_sample_size(min(conf + 0.004, 0.999), rel, failures) >= n
    assert reliability_sample_size(conf, min(rel + 0.0005, 0.9995), failures) >= n
    assert reliability_sample_size(conf, rel, failures + 1) > n


def test_k_one_sided_large_n_limit() -> None:
    """As n grows k1 tends to z_p (definition): at n = 100 000, p = 0.99, C = 0.95 the
    difference is about z_C sqrt(1/n + z_p**2 / (2n)) = 0.0099 (normal approximation to the
    noncentral t), so tolerance 0.015."""
    assert k_one_sided(100_000, 0.99, 0.95) == pytest.approx(float(stats.norm.ppf(0.99)), abs=0.015)


def test_k_two_sided_against_howe() -> None:
    """Howe's (1969) approximation as printed in the NIST/SEMATECH e-Handbook, Section
    7.2.6.3 (https://www.itl.nist.gov/div898/handbook/prc/section2/prc263.htm):
    k2 ~ z_{(1+p)/2} sqrt(nu (1 + 1/N) / chi2_{1-alpha, nu}), nu = N - 1, chi2 the lower
    alpha quantile. NIST calls it approximate. Tolerance 1.5 %; the largest relative
    difference observed over these twelve cases is 0.97 % (run of 2026-12-01, the smallest N
    with the highest confidence), smaller elsewhere."""
    for n in (10, 20, 50, 200):
        for p, c in ((0.95, 0.95), (0.99, 0.95), (0.90, 0.99)):
            howe = float(stats.norm.ppf((1 + p) / 2)) * math.sqrt(
                (n - 1) * (1 + 1 / n) / float(stats.chi2.ppf(1 - c, n - 1))
            )
            assert k_two_sided(n, p, c) == pytest.approx(howe, rel=0.015), (n, p, c)


@pytest.mark.parametrize("n", [5, 12])
def test_tolerance_factor_coverage_monte_carlo(n: int) -> None:
    """Seeded Monte Carlo (seed 2026): 100 000 normal samples of size n. The fraction of
    samples whose interval xbar +- k2 s (or bound xbar + k1 s) actually contains at least 95 %
    of N(0, 1) must be 0.95; standard error 0.0007, tolerance 0.003."""
    rng = np.random.default_rng(2026)
    x = rng.standard_normal((100_000, n))
    m, s = x.mean(axis=1), x.std(axis=1, ddof=1)
    k2 = k_two_sided(n, 0.95, 0.95)
    content = stats.norm.cdf(m + k2 * s) - stats.norm.cdf(m - k2 * s)
    assert float(np.mean(content >= 0.95)) == pytest.approx(0.95, abs=0.003)
    k1 = k_one_sided(n, 0.95, 0.95)
    assert float(np.mean(stats.norm.cdf(m + k1 * s) >= 0.95)) == pytest.approx(0.95, abs=0.003)


def test_tolerance_sample_size_is_smallest() -> None:
    """Definition: k(n) <= k_max and k(n - 1) > k_max."""
    for sided, f in (("two", k_two_sided), ("one", k_one_sided)):
        n, k = tolerance_sample_size(0.99, 0.95, 3.5, sided)  # type: ignore[arg-type]
        assert k <= 3.5 < f(n - 1, 0.99, 0.95)
        assert k == pytest.approx(f(n, 0.99, 0.95))
    with pytest.raises(ValueError):
        tolerance_sample_size(0.99, 0.95, 2.0, "two")


@settings(max_examples=20, deadline=None)
@given(st.integers(3, 60), st.floats(0.8, 0.99), st.floats(0.8, 0.99))
def test_tolerance_factor_properties(n: int, p: float, c: float) -> None:
    """Properties: k2 exceeds z_{(1+p)/2}, k1 exceeds z_p, and both shrink as n grows."""
    k1, k2 = k_one_sided(n, p, c), k_two_sided(n, p, c)
    assert k2 > float(stats.norm.ppf((1 + p) / 2))
    assert k1 > float(stats.norm.ppf(p))
    assert k_two_sided(n + 5, p, c) < k2
    assert k_one_sided(n + 5, p, c) < k1


@pytest.mark.parametrize(
    ("p", "lot", "expected"),
    [(0.005, 100, 1), (0.015, 100, 2), (0.025, 100, 3), (0.004, 100, 0), (0.1, 7, 1)],
)
def test_lot_defectives_rounds_half_up(p: float, lot: int, expected: int) -> None:
    """D = floor(p N + 1/2) on the decimal value of p (round half up). Python's round() would
    give 0 for 0.5 and 2 for 2.5 (round half to even); closed form by hand."""
    assert lot_defectives(p, lot) == expected


def test_hypergeometric_plan_reports_lot_defectives() -> None:
    plan = single_sampling_plan(0.01, 0.05, lot_size=500)
    assert (plan.d_aql, plan.d_rql) == (5, 25)
    assert single_sampling_plan(0.01, 0.05).d_aql is None
