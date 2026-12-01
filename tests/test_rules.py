"""Western Electric and Nelson rules on hand-built sequences with known violations.

Expected indices follow from the rule definitions: Western Electric Company, *Statistical
Quality Control Handbook* (1956), and Nelson (1984), *Journal of Quality Technology* 16(4),
237-239, with this library's convention that a rule signals at the point that completes the
pattern (see ``procval.control.rules``). Sequences are in sigma units around center 0.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy import stats

from procval.control import (
    NELSON_RULES,
    WESTERN_ELECTRIC_RULES,
    apply_rules,
    nelson_1,
    nelson_2,
    nelson_3,
    nelson_4,
    nelson_5,
    nelson_6,
    nelson_7,
    nelson_8,
    western_electric_1,
    western_electric_2,
    western_electric_3,
    western_electric_4,
)
from procval.control.rules import Rule


def run(rule: Rule, z: list[float]) -> list[int]:
    return rule(z, 0.0, 1.0)


def test_beyond_three_sigma() -> None:
    z = [0.0, 3.0, -3.01, 3.5, 2.99]
    assert run(western_electric_1, z) == [2, 3]  # 3.0 is not beyond (strict)
    assert run(nelson_1, z) == [2, 3]


def test_two_of_three_beyond_two_sigma() -> None:
    # i=2: window (2.5, 0, 2.1) has two above +2 and point 2 is one of them.
    # i=4: window (2.1, 0, -2.2): one above, one below, no signal.
    # i=5: window (0, -2.2, -2.5): two below -2, signal.
    z = [2.5, 0.0, 2.1, 0.0, -2.2, -2.5, 0.0]
    assert run(western_electric_2, z) == [2, 5]
    assert run(nelson_5, z) == [2, 5]


def test_completing_point_must_be_in_zone() -> None:
    z = [2.5, 2.5, 0.0]
    assert run(western_electric_2, z) == [1]


def test_four_of_five_beyond_one_sigma() -> None:
    z = [1.5, 1.5, 0.0, 1.5, 1.5, 0.0, -1.2]
    assert run(western_electric_3, z) == [4]
    assert run(nelson_6, z) == [4]
    assert run(western_electric_3, [1.5, 1.5, 0.0, 1.5, -1.5]) == []


def test_runs_on_one_side() -> None:
    z = [0.1] * 9 + [-0.1]
    assert run(western_electric_4, z) == [7, 8]
    assert run(nelson_2, z) == [8]
    # A point exactly on the center line breaks the run.
    assert run(western_electric_4, [0.1] * 4 + [0.0] + [0.1] * 4) == []


def test_trend_of_six() -> None:
    z = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0, -0.1]
    # 0..5 rising (six points) -> signal at 5; 5..10 falling -> 10, 5..11 -> 11.
    assert run(nelson_3, z) == [5, 10, 11]
    # Five rising points are not enough; a tie breaks the trend.
    assert run(nelson_3, [0.0, 0.1, 0.2, 0.3, 0.4]) == []
    assert run(nelson_3, [0.0, 0.1, 0.2, 0.2, 0.3, 0.4, 0.5]) == []


def test_alternating_fourteen() -> None:
    z = [(-1.0) ** k * 0.5 for k in range(15)]
    assert run(nelson_4, z) == [13, 14]
    assert run(nelson_4, z[:13]) == []
    broken = [*z[:7], z[6], *z[7:]]
    assert run(nelson_4, broken) == []


def test_fifteen_within_one_sigma() -> None:
    z = [0.5] * 15 + [1.5]
    assert run(nelson_7, z) == [14]
    assert run(nelson_7, [0.5] * 14) == []


def test_eight_beyond_one_sigma_either_side() -> None:
    z = [1.5, -1.5] * 4 + [0.5]
    assert run(nelson_8, z) == [7]


def test_per_point_sigma_and_apply_rules() -> None:
    """Variable sigma per point (as in a p chart): x = 0.4 with sigma 0.1 is z = 4."""
    x = np.array([0.0, 0.4, 0.4])
    sigma = np.array([0.1, 0.1, 0.2])
    assert western_electric_1(x, 0.0, sigma) == [1]
    result = apply_rules(WESTERN_ELECTRIC_RULES, x, 0.0, sigma)
    assert set(result) == {"WE1", "WE2", "WE3", "WE4"}
    assert set(apply_rules(NELSON_RULES, x, 0.0, sigma)) == {f"N{k}" for k in range(1, 9)}
    with pytest.raises(ValueError):
        western_electric_1(x, 0.0, 0.0)


def test_monte_carlo_rule_one_rate() -> None:
    """Seeded Monte Carlo (seed 11): 1 000 000 iid standard normal points.

    P(|Z| > 3) = 2 (1 - Phi(3)) = 0.0026998 (closed form); standard error 0.000052, tolerance
    0.00026 (five standard errors). P(run of 8 same side ends at i) = 2 * 0.5**8 = 0.0078 once
    past the start (closed form for iid continuous data); standard error about 0.00009 ignoring
    overlap, tolerance 0.0008.
    """
    rng = np.random.default_rng(11)
    z = rng.standard_normal(1_000_000)
    rate1 = len(western_electric_1(z, 0.0, 1.0)) / z.size
    assert rate1 == pytest.approx(2 * stats.norm.sf(3.0), abs=0.00026)
    rate4 = len(western_electric_4(z, 0.0, 1.0)) / z.size
    assert rate4 == pytest.approx(2 * 0.5**8, abs=0.0008)


@given(st.lists(st.floats(-10, 10, allow_nan=False), min_size=1, max_size=60))
def test_indices_are_valid(z: list[float]) -> None:
    """Property: every rule returns sorted, unique, in-range indices, and Nelson 1 = WE 1."""
    for rule in (*WESTERN_ELECTRIC_RULES.values(), *NELSON_RULES.values()):
        idx = rule(z, 0.0, 1.0)
        assert idx == sorted(set(idx))
        assert all(0 <= i < len(z) for i in idx)
    assert nelson_1(z, 0.0, 1.0) == western_electric_1(z, 0.0, 1.0)
    assert nelson_5(z, 0.0, 1.0) == western_electric_2(z, 0.0, 1.0)
