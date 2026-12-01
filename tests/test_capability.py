"""Capability indices and intervals against closed forms and seeded Monte Carlo.

Every expected value names where it comes from. "Closed form" means the number is derived in
the test's docstring by hand from the defining formula, not by calling the code under test.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from scipy import stats

from procval.capability import (
    capability,
    cp,
    cp_interval,
    cpk,
    cpk_interval,
    cpm,
    cpm_interval,
    normality,
    percentile_capability,
    sigma_overall,
    sigma_within,
)

Z975 = 1.959963984540054  # standard normal 97.5 % quantile (closed-form constant)


def test_cp_from_range_estimate_closed_form() -> None:
    """Range-based Cp with subgroups of two (closed form, replaces an unverified textbook quote).

    Subgroups (0, 1), (0, 3), (0, 2), (0, 2): Rbar = 2. For n = 2, d2 = E|Z1 - Z2| = 2 / sqrt(pi),
    so sigma_within = Rbar / d2 = sqrt(pi) = 1.7724539. With LSL 0 and USL 6 * sqrt(pi),
    Cp = 6 sqrt(pi) / (6 sqrt(pi)) = 1 exactly; with USL 12, Cp = 2 / sqrt(pi) = 1.1283792.
    """
    data = [0.0, 1.0, 0.0, 3.0, 0.0, 2.0, 0.0, 2.0]
    sigma = sigma_within(data, 2)
    assert sigma == pytest.approx(math.sqrt(math.pi), rel=1e-10)
    assert cp(0.0, 6.0 * math.sqrt(math.pi), sigma) == pytest.approx(1.0, rel=1e-10)
    assert cp(0.0, 12.0, sigma) == pytest.approx(2.0 / math.sqrt(math.pi), rel=1e-10)
    rep = capability(data, lsl=0.0, usl=12.0, subgroup_size=2)
    assert rep.cp == pytest.approx(2.0 / math.sqrt(math.pi), rel=1e-10)


def test_indices_closed_form() -> None:
    """LSL 9.7, USL 10.4, mu 10.0, sigma 0.1 (closed form).

    Cp = 0.7 / 0.6 = 1.1667; Cpu = 0.4 / 0.3 = 1.3333; Cpl = 0.3 / 0.3 = 1.0; Cpk = 1.0.
    Cpm with T = 10.05 (midpoint): 0.7 / (6 sqrt(0.01 + 0.0025)) = 0.7 / (6 * 0.111803) = 1.04350.
    With mu = T = 10.05 the deviation term is zero and Cpm = Cp = 1.1667.
    """
    assert cp(9.7, 10.4, 0.1) == pytest.approx(7.0 / 6.0)
    assert cpk(10.0, 0.1, 9.7, 10.4) == pytest.approx(1.0)
    assert cpk(10.0, 0.1, usl=10.4) == pytest.approx(4.0 / 3.0)
    assert cpk(10.0, 0.1, lsl=9.7) == pytest.approx(1.0)
    assert cpm(9.7, 10.4, 10.0, 0.1) == pytest.approx(0.7 / (6.0 * math.sqrt(0.0125)))
    assert cpm(9.7, 10.4, 10.05, 0.1, target=10.05) == pytest.approx(7.0 / 6.0)


def test_sigma_estimators_closed_form() -> None:
    """Values 1, 3, 2, 4 (closed form).

    Overall: mean 2.5, sum of squares 5, s = sqrt(5 / 3).
    Moving range: MRbar = 5/3, sigma = (5/3) / d2(2) = (5/3) sqrt(pi) / 2.
    Range, subgroups (1,3) and (2,4): Rbar = 2, sigma = 2 / d2(2) = sqrt(pi).
    Stddev, same subgroups: s = sqrt(2) each, sigma = sqrt(2) / c4(2) = sqrt(pi).
    """
    data = [1.0, 3.0, 2.0, 4.0]
    assert sigma_overall(data) == pytest.approx(math.sqrt(5.0 / 3.0))
    assert sigma_within(data) == pytest.approx((5.0 / 3.0) * math.sqrt(math.pi) / 2.0)
    assert sigma_within(data, 2) == pytest.approx(math.sqrt(math.pi))
    assert sigma_within(data, 2, "stddev") == pytest.approx(math.sqrt(math.pi))
    with pytest.raises(ValueError):
        sigma_within([1.0, 2.0, 3.0], 2)
    with pytest.raises(ValueError):
        sigma_within(data, 2, "moving-range")


def test_cp_interval_closed_form_df2() -> None:
    """n = 3 (df = 2): the chi-square(2) quantile is -2 ln(1 - q) (closed form).

    The 95 % interval for Cp_hat = 1 is [sqrt(-ln(0.975)), sqrt(-ln(0.025))].
    """
    ci = cp_interval(1.0, 3, 0.05)
    assert ci.lower == pytest.approx(math.sqrt(-math.log(0.975)), rel=1e-9)
    assert ci.upper == pytest.approx(math.sqrt(-math.log(0.025)), rel=1e-9)


def test_cpk_interval_closed_form() -> None:
    """Bissell (1990): Cpk_hat = 1.33, n = 50 gives half width
    1.959964 * sqrt(1/450 + 1.7689/98) = 0.278805 (hand arithmetic)."""
    ci = cpk_interval(1.33, 50, 0.05)
    half = Z975 * math.sqrt(1.0 / 450.0 + 1.7689 / 98.0)
    assert ci.lower == pytest.approx(1.33 - half, rel=1e-9)
    assert ci.upper == pytest.approx(1.33 + half, rel=1e-9)


def test_cpm_interval_on_target_reduces_to_chi_square_n() -> None:
    """Boyles (1991): with xbar = T, V = 0 and nu = n, so the interval is
    Cpm_hat * sqrt(chi2_q(n) / n). For n = 2 the chi-square(2) quantile is -2 ln(1 - q)."""
    ci = cpm_interval(1.0, 2, 5.0, 1.0, 5.0, 0.05)
    assert ci.lower == pytest.approx(math.sqrt(-math.log(0.975)), rel=1e-9)
    assert ci.upper == pytest.approx(math.sqrt(-math.log(0.025)), rel=1e-9)


def _coverage(n: int, reps: int, seed: int) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    lsl, usl, mu, sigma = -3.0, 4.5, 0.5, 1.0
    true_cp = (usl - lsl) / 6.0
    true_cpk = min(usl - mu, mu - lsl) / 3.0
    true_cpm = (usl - lsl) / (6.0 * math.sqrt(sigma**2 + (mu - 0.75) ** 2))
    hit_cp = hit_cpk = hit_cpm = 0
    for _ in range(reps):
        x = rng.normal(mu, sigma, n)
        m, s = float(x.mean()), float(x.std(ddof=1))
        c = cp_interval(cp(lsl, usl, s), n)
        k = cpk_interval(cpk(m, s, lsl, usl), n)
        est = cpm(lsl, usl, m, s, 0.75)
        t = cpm_interval(est, n, m, s, 0.75)
        hit_cp += c.lower <= true_cp <= c.upper
        hit_cpk += k.lower <= true_cpk <= k.upper
        hit_cpm += t.lower <= true_cpm <= t.upper
    return hit_cp / reps, hit_cpk / reps, hit_cpm / reps


def test_interval_coverage_monte_carlo() -> None:
    """Seeded Monte Carlo (seed 2024, 4000 samples of n = 60 from N(0.5, 1), specs -3..4.5).

    The chi-square interval for Cp is exact, so coverage is 0.95 with binomial standard error
    0.0034; tolerance 0.015 (over four standard errors). Bissell's and Boyles' intervals are
    approximations; at n = 60 a tolerance of 0.02 is allowed (the run printed in
    docs/accuracy.md shows the observed values).
    """
    cov_cp, cov_cpk, cov_cpm = _coverage(60, 4000, 2024)
    assert cov_cp == pytest.approx(0.95, abs=0.015)
    assert cov_cpk == pytest.approx(0.95, abs=0.02)
    assert cov_cpm == pytest.approx(0.95, abs=0.02)


def test_percentile_method_equals_normal_for_normal_quantiles() -> None:
    """For N(10, 0.1) the 0.135 % and 99.865 % quantiles are 10 -/+ 0.3 exactly (closed form),
    so Pp = 0.7 / 0.6 and Ppk = min(0.4 / 0.3, 0.3 / 0.3) = 1 (ISO 22514-2 quantile method)."""
    res = percentile_capability(lsl=9.7, usl=10.4, dist=stats.norm(10.0, 0.1))
    assert res.pp == pytest.approx(7.0 / 6.0, rel=1e-9)
    assert res.ppk == pytest.approx(1.0, rel=1e-9)


def test_percentile_method_lognormal_closed_form() -> None:
    """Lognormal with log-sd 0.5 and median 1: quantiles exp(-/+1.5) and 1 (closed form).

    Upper-only spec USL = 5: Ppk = (5 - 1) / (exp(1.5) - 1) = 4 / 3.481689 = 1.148868.
    """
    res = percentile_capability(usl=5.0, dist=stats.lognorm(s=0.5, scale=1.0))
    assert res.pp is None
    assert res.ppk == pytest.approx(4.0 / (math.exp(1.5) - 1.0), rel=1e-9)


def test_percentile_method_empirical_converges() -> None:
    """Seeded Monte Carlo (seed 5): 2 000 000 draws from N(0, 1), specs -4..4.

    Exact Pp = 8 / 6 = 1.3333; the empirical extreme quantiles have small error at this size,
    tolerance 0.01.
    """
    x = np.random.default_rng(5).standard_normal(2_000_000)
    res = percentile_capability(x, lsl=-4.0, usl=4.0)
    assert res.pp == pytest.approx(4.0 / 3.0, abs=0.01)
    assert res.method == "empirical quantiles"


def test_normality_check() -> None:
    """Seeded samples: N(0,1) with n = 100 (seed 3) is not rejected at 0.05; Exp(1) with
    n = 200 (seed 3) is rejected with p < 1e-6 (both observed values, reproducible by seed)."""
    rng = np.random.default_rng(3)
    assert normality(rng.standard_normal(100)).normal
    skewed = normality(rng.exponential(1.0, 200))
    assert not skewed.normal
    assert skewed.p_value < 1e-6


def test_capability_report_two_and_one_sided() -> None:
    """Values 1, 3, 2, 4 with LSL 0, USL 6 (closed form): s = sqrt(5/3) = 1.290994,
    Pp = 6 / (6 s) = 0.774597; Ppk = min(3.5, 2.5) / (3 s) = 0.645497."""
    rep = capability([1.0, 3.0, 2.0, 4.0], lsl=0.0, usl=6.0)
    s = math.sqrt(5.0 / 3.0)
    assert rep.pp == pytest.approx(1.0 / s)
    assert rep.ppk == pytest.approx(2.5 / (3.0 * s))
    assert rep.target == pytest.approx(3.0)
    assert rep.pp_ci is not None and rep.cpm_ci is not None
    one = capability([1.0, 3.0, 2.0, 4.0], usl=6.0)
    assert one.cp is None and one.pp is None and one.cpm is None
    assert one.ppk == pytest.approx(3.5 / (3.0 * s))
    with pytest.raises(ValueError):
        capability([1.0, 2.0], lsl=3.0, usl=2.0)
    with pytest.raises(ValueError):
        capability([1.0, 2.0])


finite = st.floats(-1e3, 1e3, allow_nan=False, allow_infinity=False)


@settings(max_examples=200)
@given(
    st.lists(finite, min_size=4, max_size=50),
    finite,
    st.floats(0.01, 100.0),
)
def test_capability_invariants(data: list[float], lsl: float, width: float) -> None:
    """Properties: Cpk <= Cp, Ppk <= Pp, Cpm <= Pp, and intervals bracket their estimates."""
    arr = np.asarray(data)
    assume(float(np.std(arr)) > 1e-6 and float(np.mean(np.abs(np.diff(arr)))) > 1e-6)
    usl = lsl + width
    rep = capability(arr, lsl=lsl, usl=usl)
    assert rep.cp is not None and rep.pp is not None and rep.cpm is not None
    assert rep.cpk <= rep.cp + 1e-12
    assert rep.ppk <= rep.pp + 1e-12
    assert rep.cpm <= rep.pp + 1e-12
    for est, ci in ((rep.pp, rep.pp_ci), (rep.ppk, rep.ppk_ci), (rep.cpm, rep.cpm_ci)):
        assert ci is not None
        assert ci.lower <= est <= ci.upper


@given(st.floats(0.1, 3.0), st.integers(5, 500))
def test_intervals_widen_with_confidence(estimate: float, n: int) -> None:
    """Property: a 99 % interval contains the 90 % one; a larger n narrows the interval."""
    for f in (cp_interval, cpk_interval):
        narrow, wide = f(estimate, n, 0.10), f(estimate, n, 0.01)
        assert wide.lower <= narrow.lower and narrow.upper <= wide.upper
        more = f(estimate, n + 50, 0.05)
        base = f(estimate, n, 0.05)
        assert more.upper - more.lower < base.upper - base.lower


@given(finite, st.floats(0.01, 100.0), st.floats(0.001, 10.0))
def test_centered_process_has_cpk_equal_cp(lsl: float, width: float, sigma: float) -> None:
    """Property: Cpk = Cp when the mean is at the midpoint, and Cpm = Cp on target."""
    usl = lsl + width
    mid = (lsl + usl) / 2.0
    assert cpk(mid, sigma, lsl, usl) == pytest.approx(cp(lsl, usl, sigma), rel=1e-9)
    assert cpm(lsl, usl, mid, sigma) == pytest.approx(cp(lsl, usl, sigma), rel=1e-9)


def test_within_sigma_indices_have_no_interval() -> None:
    """Cp and Cpk use a within sigma (MRbar/d2, Rbar/d2 or sbar/c4). The chi-square and
    Bissell intervals assume the sample standard deviation with n - 1 degrees of freedom, so
    they are not offered for these indices (the point estimate is still reported)."""
    x = np.random.default_rng(11).normal(10.0, 0.1, 125)
    for sub in (1, 5):
        rep = capability(x, lsl=9.7, usl=10.4, subgroup_size=sub)
        assert rep.cp is not None and rep.cp_ci is None
        assert rep.cpk_ci is None
        assert rep.pp_ci is not None and rep.ppk_ci is not None and rep.cpm_ci is not None


def test_within_sigma_chi_square_interval_undercovers() -> None:
    """Why the within-sigma intervals were withdrawn. Seeded Monte Carlo (seed 7, 4000 samples
    of n = 30 from N(0, 1), specs -3..4, true Cp 7/6): the chi-square interval at nominal 0.95
    built on MRbar/d2 covers about 0.88 (binomial standard error 0.005); the same interval on
    the sample standard deviation covers 0.95. The test asserts below 0.92 and within 0.015
    of 0.95 respectively. The full 20000-run table is in docs/accuracy.md."""
    rng = np.random.default_rng(7)
    true_cp = 7.0 / 6.0
    within = overall = 0
    reps = 4000
    for _ in range(reps):
        y = rng.standard_normal(30)
        a = cp_interval(cp(-3.0, 4.0, sigma_within(y)), 30)
        b = cp_interval(cp(-3.0, 4.0, sigma_overall(y)), 30)
        within += a.lower <= true_cp <= a.upper
        overall += b.lower <= true_cp <= b.upper
    assert within / reps < 0.92
    assert overall / reps == pytest.approx(0.95, abs=0.015)


def test_cpm_refuses_a_target_off_the_midpoint() -> None:
    """Review case: specs [0, 10], mean 9, sigma 1, target 9. The (USL - LSL) / (6 tau) form
    gives 10 / 6 = 1.667 although only 1 unit separates the target from the USL. The form for
    an asymmetric target could not be verified from a fetchable source (the NIST/SEMATECH
    e-Handbook, section 6.1.6, gives only the symmetric form), so procval refuses it."""
    with pytest.raises(ValueError, match="midpoint"):
        cpm(0.0, 10.0, 9.0, 1.0, target=9.0)
    with pytest.raises(ValueError, match="midpoint"):
        capability([8.0, 9.0, 10.0, 9.5], lsl=0.0, usl=10.0, target=9.0)
    assert cpm(0.0, 10.0, 5.0, 1.0, target=5.0) == pytest.approx(10.0 / 6.0)
