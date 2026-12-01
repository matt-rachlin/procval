"""Control chart constants against closed forms, the published tables and a Monte Carlo run.

Table source: Montgomery, *Introduction to Statistical Quality Control*, Appendix VI
("Factors for Constructing Variables Control Charts"), which reproduces the ASTM factors
(ASTM Manual on Presentation of Data and Control Chart Analysis, STP 15D). The tables print
three decimals (four for c4); a computed value must round to the printed one, so the tolerance
is half a unit in the last printed place plus a small allowance (0.6 units) for table entries
that were themselves derived from rounded d2 and d3.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from procval.control.constants import c4, chart_constants, d2, d3

# n: (d2, d3, c4, A2, D3, D4, A3, B3, B4)  -- Montgomery, ISQC, Appendix VI.
TABLE: dict[int, tuple[float, float, float, float, float, float, float, float, float]] = {
    2: (1.128, 0.853, 0.7979, 1.880, 0.000, 3.267, 2.659, 0.000, 3.267),
    3: (1.693, 0.888, 0.8862, 1.023, 0.000, 2.574, 1.954, 0.000, 2.568),
    4: (2.059, 0.880, 0.9213, 0.729, 0.000, 2.282, 1.628, 0.000, 2.266),
    5: (2.326, 0.864, 0.9400, 0.577, 0.000, 2.114, 1.427, 0.000, 2.089),
    6: (2.534, 0.848, 0.9515, 0.483, 0.000, 2.004, 1.287, 0.030, 1.970),
    7: (2.704, 0.833, 0.9594, 0.419, 0.076, 1.924, 1.182, 0.118, 1.882),
    8: (2.847, 0.820, 0.9650, 0.373, 0.136, 1.864, 1.099, 0.185, 1.815),
    9: (2.970, 0.808, 0.9693, 0.337, 0.184, 1.816, 1.032, 0.239, 1.761),
    10: (3.078, 0.797, 0.9727, 0.308, 0.223, 1.777, 0.975, 0.284, 1.716),
}
THREE_DP = 0.0006
FOUR_DP = 0.00006


@pytest.mark.parametrize("n", sorted(TABLE))
def test_constants_match_published_table(n: int) -> None:
    """Source: Montgomery, ISQC, Appendix VI, rows n = 2..10."""
    d2_t, d3_t, c4_t, a2_t, D3_t, D4_t, a3_t, B3_t, B4_t = TABLE[n]
    k = chart_constants(n)
    assert k.d2 == pytest.approx(d2_t, abs=THREE_DP)
    assert k.d3 == pytest.approx(d3_t, abs=THREE_DP)
    assert k.c4 == pytest.approx(c4_t, abs=FOUR_DP)
    assert k.A2 == pytest.approx(a2_t, abs=THREE_DP)
    assert k.D3 == pytest.approx(D3_t, abs=THREE_DP)
    assert k.D4 == pytest.approx(D4_t, abs=THREE_DP)
    assert k.A3 == pytest.approx(a3_t, abs=THREE_DP)
    assert k.B3 == pytest.approx(B3_t, abs=THREE_DP)
    assert k.B4 == pytest.approx(B4_t, abs=THREE_DP)


def test_closed_forms_for_small_n() -> None:
    """Closed forms derived here, independent of the integration code.

    n = 2: W = |X1 - X2| = sqrt(2) |Z|, so E[W] = 2 / sqrt(pi) and E[W^2] = 2, giving
    d2(2) = 2 / sqrt(pi) and d3(2) = sqrt(2 - 4 / pi). c4(2) = sqrt(2 / pi) since
    Gamma(1) / Gamma(1/2) = 1 / sqrt(pi).
    n = 3: E[range] = 3 / sqrt(pi) (Tippett 1925; also David and Nagaraja, Order Statistics,
    Section 4.2, E[X_(3)] = 3 / (2 sqrt(pi)) for the normal maximum of three).
    """
    assert d2(2) == pytest.approx(2.0 / math.sqrt(math.pi), rel=1e-10)
    assert d3(2) == pytest.approx(math.sqrt(2.0 - 4.0 / math.pi), rel=1e-7)
    assert c4(2) == pytest.approx(math.sqrt(2.0 / math.pi), rel=1e-12)
    assert d2(3) == pytest.approx(3.0 / math.sqrt(math.pi), rel=1e-10)


def test_individuals_factors() -> None:
    """E2 = 2.660 and D4(2) = 3.267 as printed for the I-MR chart (Montgomery, ISQC, Ch. 6).

    The printed 2.660 is 3 / 1.128, from the rounded d2. The exact 3 / d2(2) = 3 sqrt(pi) / 2
    = 2.6587 (closed form), so the comparison with the printed value allows 0.0015.
    """
    k = chart_constants(2)
    assert k.E2 == pytest.approx(3.0 * math.sqrt(math.pi) / 2.0, rel=1e-10)
    assert k.E2 == pytest.approx(2.660, abs=0.0015)
    assert k.D4 == pytest.approx(3.267, abs=THREE_DP)


def test_monte_carlo_range_and_stddev() -> None:
    """Seeded Monte Carlo, 400 000 subgroups of n = 5 standard normals (seed 20261201).

    Standard errors: sd(R) / sqrt(N) = 0.864 / 632 = 0.0014, so a tolerance of 0.006 on the
    mean and sd of R and 0.002 on the mean of s is above four standard errors.
    """
    rng = np.random.default_rng(20261201)
    x = rng.standard_normal((400_000, 5))
    r = x.max(axis=1) - x.min(axis=1)
    s = x.std(axis=1, ddof=1)
    assert float(r.mean()) == pytest.approx(d2(5), abs=0.006)
    assert float(r.std()) == pytest.approx(d3(5), abs=0.006)
    assert float(s.mean()) == pytest.approx(c4(5), abs=0.002)


def test_rejects_bad_n() -> None:
    with pytest.raises(ValueError):
        d2(1)
    with pytest.raises(ValueError):
        c4(101)
    with pytest.raises(TypeError):
        not_an_int: Any = 2.0
        c4(not_an_int)


@settings(deadline=None, max_examples=30)
@given(st.integers(min_value=2, max_value=25))
def test_constant_monotonicity(n: int) -> None:
    """Properties: d2 grows with n, c4 grows towards 1, A2 and A3 shrink, D3 <= 1 <= D4."""
    a, b = chart_constants(n), chart_constants(n + 1)
    assert b.d2 > a.d2
    assert a.c4 < b.c4 < 1.0
    assert b.A2 < a.A2
    assert b.A3 < a.A3
    assert 0.0 <= a.D3 <= 1.0 <= a.D4
    assert 0.0 <= a.B3 <= 1.0 <= a.B4
