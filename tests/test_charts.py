"""Control chart limits against closed forms and a seeded Monte Carlo run.

Expected values are derived in each docstring from the chart formulas in Montgomery,
*Introduction to Statistical Quality Control* (8th ed., chapters "Control Charts for Variables"
and "Control Charts for Attributes"), using closed forms of the
constants (d2(2) = 2 / sqrt(pi), d2(3) = 3 / sqrt(pi), c4(2) = sqrt(2 / pi)) so the expected
numbers do not pass through the integration code.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from procval.control import (
    c_chart,
    imr_chart,
    np_chart,
    p_chart,
    u_chart,
    xbar_r_chart,
    xbar_s_chart,
)

SQRT_PI = math.sqrt(math.pi)


def test_xbar_r_closed_form() -> None:
    """Subgroups (1,2,3), (2,3,4), (3,4,5): Xbarbar = 3, Rbar = 2.

    A2(3) = 3 / (d2(3) sqrt(3)) = sqrt(pi) / sqrt(3); limits 3 -/+ 2 sqrt(pi / 3).
    D3(3) = 0 and D4(3) = 1 + 3 d3(3) / d2(3) (from the computed d3; table 2.574).
    """
    xbar, r = xbar_r_chart([[1, 2, 3], [2, 3, 4], [3, 4, 5]])
    half = 2.0 * math.sqrt(math.pi / 3.0)
    assert xbar.center[0] == pytest.approx(3.0)
    assert xbar.ucl[0] == pytest.approx(3.0 + half, rel=1e-9)
    assert xbar.lcl[0] == pytest.approx(3.0 - half, rel=1e-9)
    assert xbar.sigma[0] == pytest.approx(half / 3.0, rel=1e-9)
    assert r.center[0] == pytest.approx(2.0)
    assert r.lcl[0] == 0.0
    assert r.ucl[0] == pytest.approx(2.0 * 2.574, abs=2 * 0.0006)
    assert xbar.out_of_limits() == []


def test_xbar_s_closed_form() -> None:
    """Subgroups (0,2), (1,3): Xbarbar = 1.5, s = sqrt(2) each, Sbar = sqrt(2).

    A3(2) = 3 / (c4(2) sqrt(2)) = 3 sqrt(pi) / 2, so the half width is 3 sqrt(2 pi) / 2.
    B4(2) = 1 + 3 sqrt(1 - 2/pi) / sqrt(2/pi); B3(2) = 0.
    """
    xbar, s = xbar_s_chart([[0.0, 2.0], [1.0, 3.0]])
    half = 3.0 * math.sqrt(2.0 * math.pi) / 2.0
    assert xbar.center[0] == pytest.approx(1.5)
    assert xbar.ucl[0] == pytest.approx(1.5 + half, rel=1e-12)
    b4 = 1.0 + 3.0 * math.sqrt(1.0 - 2.0 / math.pi) / math.sqrt(2.0 / math.pi)
    assert s.center[0] == pytest.approx(math.sqrt(2.0))
    assert s.ucl[0] == pytest.approx(b4 * math.sqrt(2.0), rel=1e-12)
    assert s.lcl[0] == 0.0


def test_imr_closed_form() -> None:
    """Values 1, 3, 2, 4: MR = 2, 1, 2, MRbar = 5/3, mean 2.5.

    sigma = MRbar / d2(2) = (5/3) sqrt(pi) / 2; I limits 2.5 -/+ 3 sigma; MR UCL = D4(2) MRbar
    with D4(2) = 1 + 3 sqrt(pi/2 - 1) (d3(2) / d2(2) = sqrt(2 - 4/pi) sqrt(pi) / 2).
    """
    i, mr = imr_chart([1.0, 3.0, 2.0, 4.0])
    sigma = (5.0 / 3.0) * SQRT_PI / 2.0
    assert i.center[0] == pytest.approx(2.5)
    assert i.ucl[0] == pytest.approx(2.5 + 3.0 * sigma, rel=1e-9)
    assert i.lcl[0] == pytest.approx(2.5 - 3.0 * sigma, rel=1e-9)
    assert list(mr.values) == [2.0, 1.0, 2.0]
    d4 = 1.0 + 3.0 * math.sqrt(math.pi / 2.0 - 1.0)
    assert mr.ucl[0] == pytest.approx(d4 * 5.0 / 3.0, rel=1e-6)
    assert mr.lcl[0] == 0.0


def test_baseline_limits_apply_to_later_points() -> None:
    """Limits from the first 4 points only; the later shifted points are judged against them."""
    values = [10.0, 10.2, 9.8, 10.0, 15.0, 15.0]
    i, _ = imr_chart(values, baseline=4)
    assert i.center[0] == pytest.approx(10.0)
    assert i.baseline == 4
    assert i.out_of_limits() == [4, 5]
    with pytest.raises(ValueError):
        imr_chart(values, baseline=1)


def test_p_chart_variable_sizes() -> None:
    """D = 1, 2, 3 in n = 10, 20, 30: pbar = 6/60 = 0.1, sigma_i = sqrt(0.09 / n_i).

    LCL = max(0, 0.1 - 3 sigma_i) is 0 for every n here (Montgomery, ISQC, 8th ed., chapter
    "Control Charts for Attributes").
    """
    chart = p_chart([1, 2, 3], [10, 20, 30])
    assert chart.center[0] == pytest.approx(0.1)
    for k, n in enumerate((10, 20, 30)):
        assert chart.ucl[k] == pytest.approx(0.1 + 3.0 * math.sqrt(0.09 / n))
        assert chart.lcl[k] == 0.0
    assert list(chart.values) == pytest.approx([0.1, 0.1, 0.1])


def test_np_chart_closed_form() -> None:
    """D = 5, 10, 15 in n = 100: pbar = 0.1, CL = 10, limits 10 -/+ 3 sqrt(9) = 1 and 19."""
    chart = np_chart([5, 10, 15], 100)
    assert chart.center[0] == pytest.approx(10.0)
    assert chart.ucl[0] == pytest.approx(19.0)
    assert chart.lcl[0] == pytest.approx(1.0)


def test_c_chart_closed_form() -> None:
    """Counts 4, 4, 4, 20 with baseline 3: cbar = 4, UCL = 4 + 3 * 2 = 10, LCL = 0."""
    chart = c_chart([4, 4, 4, 20], baseline=3)
    assert chart.ucl[0] == pytest.approx(10.0)
    assert chart.lcl[0] == 0.0
    assert chart.out_of_limits() == [3]


def test_u_chart_closed_form() -> None:
    """c = 2, 8 in n = 1, 4 units: ubar = 10/5 = 2, UCL_i = 2 + 3 sqrt(2 / n_i)."""
    chart = u_chart([2, 8], [1, 4])
    assert chart.center[0] == pytest.approx(2.0)
    assert chart.ucl[0] == pytest.approx(2.0 + 3.0 * math.sqrt(2.0))
    assert chart.ucl[1] == pytest.approx(2.0 + 3.0 * math.sqrt(0.5))
    assert list(chart.values) == pytest.approx([2.0, 2.0])


def test_monte_carlo_false_alarm_rate() -> None:
    """Seeded Monte Carlo (seed 7): 200 000 in-control subgroups of 5 standard normals.

    With limits estimated from all of them, the Xbar false-alarm rate approaches
    2 * (1 - Phi(3)) = 0.0026998 (closed form). Binomial standard error is 0.000116; the
    tolerance 0.0006 is about five standard errors.
    """
    rng = np.random.default_rng(7)
    xbar, _ = xbar_r_chart(rng.standard_normal((200_000, 5)))
    rate = len(xbar.out_of_limits()) / 200_000
    assert rate == pytest.approx(0.0026998, abs=0.0006)
    assert xbar.sigma[0] * math.sqrt(5) == pytest.approx(1.0, abs=0.005)


def test_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        xbar_r_chart([[1.0], [2.0]])
    with pytest.raises(ValueError):
        p_chart([5], [3])
    with pytest.raises(ValueError):
        c_chart([-1, 2])
    with pytest.raises(ValueError):
        imr_chart([float("nan"), 1.0])


@settings(deadline=None, max_examples=60)
@given(
    arrays(
        np.float64,
        st.tuples(st.integers(2, 20), st.integers(2, 8)),
        elements=st.floats(-1e3, 1e3, allow_nan=False),
    )
)
def test_limits_bracket_center(data: npt.NDArray[np.float64]) -> None:
    """Property: LCL <= CL <= UCL on both charts of Xbar-R and Xbar-S."""
    for pair in (xbar_r_chart(data), xbar_s_chart(data)):
        for chart in pair:
            assert np.all(chart.lcl <= chart.center + 1e-9)
            assert np.all(chart.center <= chart.ucl + 1e-9)
