"""Run rules for Shewhart charts: Western Electric and Nelson, one function per rule.

Each rule takes the plotted values, the center line and the sigma of the plotted statistic
(scalars or per-point arrays, so variable-size p and u charts work) and returns the sorted list
of indices at which the rule signals.

Convention: a rule signals at the index of the point that completes the pattern. For the
"k of m" zone rules (2 of 3 beyond 2 sigma, 4 of 5 beyond 1 sigma) the completing point must
itself lie in the zone, on the same side as the others; near the start the window is the
points available, so two qualifying points at indices 0 and 1 signal at 1. A run of length L
that continues past L points signals again at every further point. A point exactly on the
center line breaks a same-side run; equal neighbours break a trend and an alternation. Zone
boundaries are strict: "beyond 2 sigma" means ``|z| > 2``.

Sources:

- Western Electric Company, *Statistical Quality Control Handbook* (1956),
  the four tests for unnatural patterns. Also Montgomery, *Introduction to Statistical Quality
  Control*, 8th ed., chapter "Methods and Philosophy of Statistical Process Control"
  (sensitizing rules for control charts).
- Nelson, L. S. (1984), "The Shewhart Control Chart - Tests for Special Causes",
  *Journal of Quality Technology* 16(4), 237-239, tests 1 to 8.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt

__all__ = [
    "NELSON_RULES",
    "WESTERN_ELECTRIC_RULES",
    "apply_rules",
    "nelson_1",
    "nelson_2",
    "nelson_3",
    "nelson_4",
    "nelson_5",
    "nelson_6",
    "nelson_7",
    "nelson_8",
    "western_electric_1",
    "western_electric_2",
    "western_electric_3",
    "western_electric_4",
    "z_scores",
]

FloatArray = npt.NDArray[np.float64]
ArrayLike = Sequence[float] | FloatArray | float
Rule = Callable[[ArrayLike, ArrayLike, ArrayLike], list[int]]


def z_scores(values: ArrayLike, center: ArrayLike, sigma: ArrayLike) -> FloatArray:
    """Standardise points: ``z_i = (x_i - center_i) / sigma_i``."""
    x = np.atleast_1d(np.asarray(values, dtype=np.float64))
    if x.ndim != 1:
        raise ValueError("values must be one-dimensional")
    c = np.broadcast_to(np.asarray(center, dtype=np.float64), x.shape)
    s = np.broadcast_to(np.asarray(sigma, dtype=np.float64), x.shape)
    if np.any(s <= 0) or not np.all(np.isfinite(s)):
        raise ValueError("sigma must be positive and finite")
    return np.asarray((x - c) / s, dtype=np.float64)


def _indices(mask: npt.NDArray[np.bool_]) -> list[int]:
    return [int(i) for i in np.flatnonzero(mask)]


def _beyond(z: FloatArray, k: float) -> list[int]:
    return _indices(np.abs(z) > k)


def _k_of_m(z: FloatArray, k: int, m: int, limit: float) -> list[int]:
    """Signal at i when i and k of the m points ending at i are beyond ``limit``, same side."""
    hits: list[int] = []
    for side in (1.0, -1.0):
        zone = side * z > limit
        for i in range(z.size):
            if zone[i] and int(zone[max(0, i - m + 1) : i + 1].sum()) >= k:
                hits.append(i)
    return sorted(set(hits))


def _run_same_side(z: FloatArray, length: int) -> list[int]:
    sign = np.sign(z)
    hits: list[int] = []
    run = 0
    for i in range(z.size):
        if sign[i] != 0 and i > 0 and sign[i] == sign[i - 1]:
            run += 1
        else:
            run = 1 if sign[i] != 0 else 0
        if run >= length:
            hits.append(i)
    return hits


def _run_where(mask: npt.NDArray[np.bool_], length: int) -> list[int]:
    hits: list[int] = []
    run = 0
    for i, flag in enumerate(mask):
        run = run + 1 if flag else 0
        if run >= length:
            hits.append(i)
    return hits


def western_electric_1(values: ArrayLike, center: ArrayLike, sigma: ArrayLike) -> list[int]:
    """WE test 1: one point beyond 3 sigma, ``|z_i| > 3`` (Western Electric Handbook, 1956)."""
    return _beyond(z_scores(values, center, sigma), 3.0)


def western_electric_2(values: ArrayLike, center: ArrayLike, sigma: ArrayLike) -> list[int]:
    """WE test 2: two of three successive points beyond 2 sigma, same side (WE Handbook, 1956)."""
    return _k_of_m(z_scores(values, center, sigma), 2, 3, 2.0)


def western_electric_3(values: ArrayLike, center: ArrayLike, sigma: ArrayLike) -> list[int]:
    """WE test 3: four of five successive points beyond 1 sigma, same side (WE Handbook, 1956)."""
    return _k_of_m(z_scores(values, center, sigma), 4, 5, 1.0)


def western_electric_4(values: ArrayLike, center: ArrayLike, sigma: ArrayLike) -> list[int]:
    """WE test 4: eight successive points on the same side of the center line (WE Handbook)."""
    return _run_same_side(z_scores(values, center, sigma), 8)


def nelson_1(values: ArrayLike, center: ArrayLike, sigma: ArrayLike) -> list[int]:
    """Nelson test 1: one point beyond 3 sigma, ``|z_i| > 3`` (Nelson 1984, JQT 16(4))."""
    return _beyond(z_scores(values, center, sigma), 3.0)


def nelson_2(values: ArrayLike, center: ArrayLike, sigma: ArrayLike) -> list[int]:
    """Nelson test 2: nine points in a row on the same side of the center line (Nelson 1984)."""
    return _run_same_side(z_scores(values, center, sigma), 9)


def nelson_3(values: ArrayLike, center: ArrayLike, sigma: ArrayLike) -> list[int]:
    """Nelson test 3: six points in a row steadily increasing or decreasing (Nelson 1984).

    Six points means five successive differences of the same strict sign.
    """
    z = z_scores(values, center, sigma)
    diff = np.sign(np.diff(z))
    hits = set(_run_where(diff > 0, 5)) | set(_run_where(diff < 0, 5))
    return sorted(i + 1 for i in hits)


def nelson_4(values: ArrayLike, center: ArrayLike, sigma: ArrayLike) -> list[int]:
    """Nelson test 4: fourteen points in a row alternating up and down (Nelson 1984).

    Fourteen points means thirteen successive differences, each of opposite strict sign to the
    one before.
    """
    z = z_scores(values, center, sigma)
    diff = np.sign(np.diff(z))
    hits: list[int] = []
    run = 0
    for j in range(diff.size):
        if diff[j] == 0:
            run = 0
        elif j > 0 and diff[j] * diff[j - 1] < 0:
            run += 1
        else:
            run = 1
        if run >= 13:
            hits.append(j + 1)
    return hits


def nelson_5(values: ArrayLike, center: ArrayLike, sigma: ArrayLike) -> list[int]:
    """Nelson test 5: two of three points in a row beyond 2 sigma, same side (Nelson 1984)."""
    return _k_of_m(z_scores(values, center, sigma), 2, 3, 2.0)


def nelson_6(values: ArrayLike, center: ArrayLike, sigma: ArrayLike) -> list[int]:
    """Nelson test 6: four of five points in a row beyond 1 sigma, same side (Nelson 1984)."""
    return _k_of_m(z_scores(values, center, sigma), 4, 5, 1.0)


def nelson_7(values: ArrayLike, center: ArrayLike, sigma: ArrayLike) -> list[int]:
    """Nelson test 7: fifteen points in a row within 1 sigma, either side, ``|z| < 1``."""
    return _run_where(np.abs(z_scores(values, center, sigma)) < 1.0, 15)


def nelson_8(values: ArrayLike, center: ArrayLike, sigma: ArrayLike) -> list[int]:
    """Nelson test 8: eight points in a row beyond 1 sigma, either side, ``|z| > 1``."""
    return _run_where(np.abs(z_scores(values, center, sigma)) > 1.0, 8)


WESTERN_ELECTRIC_RULES: dict[str, Rule] = {
    "WE1": western_electric_1,
    "WE2": western_electric_2,
    "WE3": western_electric_3,
    "WE4": western_electric_4,
}

NELSON_RULES: dict[str, Rule] = {
    "N1": nelson_1,
    "N2": nelson_2,
    "N3": nelson_3,
    "N4": nelson_4,
    "N5": nelson_5,
    "N6": nelson_6,
    "N7": nelson_7,
    "N8": nelson_8,
}


def apply_rules(
    rules: dict[str, Rule], values: ArrayLike, center: ArrayLike, sigma: ArrayLike
) -> dict[str, list[int]]:
    """Run each rule in ``rules`` and return ``{rule name: violation indices}``."""
    return {name: rule(values, center, sigma) for name, rule in rules.items()}
