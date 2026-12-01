"""Gauge R&R and attribute agreement against hand-derived closed forms, an independent
least-squares computation and seeded Monte Carlo recovery of known variance components.

Every expected value names where it comes from. "Closed form" means derived by hand in the
docstring from the defining formula, not by calling the code under test.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats

from procval.control.constants import d2
from procval.msa import (
    ALPHA_TO_REMOVE,
    attribute_agreement,
    cohen_kappa,
    d2_star,
    fleiss_kappa,
    grr_anova,
    grr_array,
    grr_average_range,
)

# y[part, operator, trial]; hand worked in test_anova_closed_form.
SMALL = [[[1.0, 3.0], [2.0, 4.0]], [[5.0, 7.0], [8.0, 10.0]]]


def test_d2_star_closed_form_and_limit() -> None:
    """m = 2, g = 1: d2**2 + d3**2 = E[W**2] = E[(X1 - X2)**2] = 2 (closed form), so
    d2*(2, 1) = sqrt(2). As g grows d2* tends to d2 (definition)."""
    assert d2_star(2, 1) == pytest.approx(math.sqrt(2.0), rel=1e-7)
    assert d2_star(5, 10**9) == pytest.approx(d2(5), rel=1e-9)
    with pytest.raises(ValueError):
        d2_star(3, 0)


def test_d2_star_monte_carlo() -> None:
    """Seeded Monte Carlo (seed 11): 200 000 sets of g = 4 ranges of m = 3 standard normals.

    E[Rbar**2] = d2*(3, 4)**2 by the identity in the docstring. sd(Rbar**2) is about 2, so the
    standard error is 0.0045; tolerance 0.02.
    """
    rng = np.random.default_rng(11)
    x = rng.standard_normal((200_000, 4, 3))
    rbar = (x.max(axis=2) - x.min(axis=2)).mean(axis=1)
    assert float(np.mean(rbar**2)) == pytest.approx(d2_star(3, 4) ** 2, abs=0.02)


def test_anova_closed_form() -> None:
    """SMALL, p = o = r = 2 (closed form).

    Grand mean 5; part means 2.5, 7.5; operator means 4, 6; cell means 2, 3, 6, 9.
    SS_P = 4 (6.25 + 6.25) = 50; SS_O = 4 (1 + 1) = 8; interaction residuals +-0.5, so
    SS_PO = 2 * 1 = 2; every cell is (m - 1, m + 1), so SS_E = 4 * 2 = 8; total 68.
    df 1, 1, 1, 4; MS 50, 8, 2, 2. F_PO = 1 with p = P(F(1, 4) > 1).
    With the interaction: s2_e = 2, s2_PO = 0, s2_O = (8 - 2) / 4 = 1.5, s2_P = (50 - 2) / 4 = 12.
    Pooled: MS_E' = 10 / 5 = 2, the same components.
    """
    res = grr_anova(SMALL, interaction="include")
    ss = {row.source: row.ss for row in res.anova}
    assert ss == pytest.approx(
        {"Part": 50, "Operator": 8, "Operator x part": 2, "Repeatability": 8, "Total": 68}
    )
    po = next(row for row in res.anova if row.source == "Operator x part")
    assert po.f == pytest.approx(1.0)
    assert po.p_value == pytest.approx(float(stats.f.sf(1.0, 1, 4)))
    assert res.var_repeatability == pytest.approx(2.0)
    assert res.var_interaction == pytest.approx(0.0)
    assert res.var_operator == pytest.approx(1.5)
    assert res.var_part == pytest.approx(12.0)

    auto = grr_anova(SMALL)
    assert po.p_value is not None and po.p_value > ALPHA_TO_REMOVE
    assert not auto.interaction_included
    assert auto.var_repeatability == pytest.approx(2.0)
    assert auto.var_operator == pytest.approx(1.5)
    assert auto.var_part == pytest.approx(12.0)
    assert "pooled" in auto.notes[0]


def test_summary_ratios_closed_form() -> None:
    """From test_anova_closed_form: GRR = 3.5, part 12, total 15.5 (closed form).

    %SV GRR = 100 sqrt(3.5 / 15.5) = 47.519; %tolerance (tolerance 30) = 100 * 6 sqrt(3.5) / 30
    = 37.417; %contribution GRR = 100 * 3.5 / 15.5 = 22.581;
    ndc = floor(sqrt(2) sqrt(12 / 3.5)) = floor(2.6186) = 2.
    """
    res = grr_anova(SMALL, tolerance=30.0, interaction="include")
    assert res.pct_study_variation()["Total gauge R&R"] == pytest.approx(
        100 * math.sqrt(3.5 / 15.5)
    )
    tol = res.pct_tolerance()
    assert tol is not None
    assert tol["Total gauge R&R"] == pytest.approx(100 * 6 * math.sqrt(3.5) / 30)
    assert res.pct_contribution()["Total gauge R&R"] == pytest.approx(100 * 3.5 / 15.5)
    assert res.ndc_value == pytest.approx(math.sqrt(2 * 12 / 3.5))
    assert res.ndc == 2
    assert res.pct_study_variation()["Total variation"] == pytest.approx(100.0)


def test_average_range_closed_form() -> None:
    """SMALL by average and range (closed form).

    Every cell range is 2, so Rbar = 2 and d2*(2, 4)**2 = d2**2 + d3**2 / 4 with d2(2)**2 = 4/pi
    and d3(2)**2 = 2 - 4/pi, giving 3/pi + 1/2; EV**2 = 4 / (3/pi + 1/2).
    X_diff = 6 - 4 = 2 and d2*(2, 1)**2 = 2, so AV**2 = 4/2 - EV**2 / (2 * 2).
    R_p = 7.5 - 2.5 = 5, so PV**2 = 25 / 2.
    """
    res = grr_average_range(SMALL, tolerance=30.0)
    ev2 = 4.0 / (3.0 / math.pi + 0.5)
    assert res.var_repeatability == pytest.approx(ev2, rel=1e-7)
    assert res.var_operator == pytest.approx(2.0 - ev2 / 4.0, rel=1e-7)
    assert res.var_part == pytest.approx(12.5, rel=1e-7)
    assert res.var_interaction == 0.0
    assert res.method == "average-and-range"


def _design(p: int, o: int, r: int) -> tuple[npt.NDArray[np.float64], ...]:
    rows = [(i, j) for i in range(p) for j in range(o) for _ in range(r)]
    part = np.zeros((len(rows), p))
    op = np.zeros((len(rows), o))
    cell = np.zeros((len(rows), p * o))
    for k, (i, j) in enumerate(rows):
        part[k, i] = 1.0
        op[k, j] = 1.0
        cell[k, i * o + j] = 1.0
    return part, op, cell


def _rss(x: npt.NDArray[np.float64], y: npt.NDArray[np.float64]) -> float:
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    return float(np.sum((y - x @ beta) ** 2))


def test_anova_matches_least_squares() -> None:
    """Independent computation: sums of squares as differences of residual sums of squares
    from least-squares fits of nested dummy-variable models (numpy.linalg.lstsq), for a seeded
    random balanced study (seed 7, 6 parts x 3 operators x 4 trials). In a balanced design
    SS_P = RSS(mean + O) - RSS(mean + P + O), SS_O = RSS(mean + P) - RSS(mean + P + O),
    SS_PO = RSS(mean + P + O) - RSS(cells), SS_E = RSS(cells)."""
    p, o, r = 6, 3, 4
    y3 = np.random.default_rng(7).normal(0.0, 1.0, (p, o, r))
    y3 += np.arange(p)[:, None, None] * 0.7 + np.array([0.0, 0.3, -0.2])[None, :, None]
    y = y3.reshape(-1)
    part, op, cell = _design(p, o, r)
    one = np.ones((y.size, 1))
    rss_add = _rss(np.hstack([one, part, op]), y)
    expected = {
        "Part": _rss(np.hstack([one, op]), y) - rss_add,
        "Operator": _rss(np.hstack([one, part]), y) - rss_add,
        "Operator x part": rss_add - _rss(cell, y),
        "Repeatability": _rss(cell, y),
    }
    res = grr_anova(y3, interaction="include")
    got = {row.source: row.ss for row in res.anova if row.source in expected}
    for key, value in expected.items():
        assert got[key] == pytest.approx(value, rel=1e-9, abs=1e-9), key


TRUTH = {"part": 1.0, "operator": 0.09, "interaction": 0.0225, "repeatability": 0.04}


def _simulate(rng: np.random.Generator, p: int, o: int, r: int) -> npt.NDArray[np.float64]:
    sd = {k: math.sqrt(v) for k, v in TRUTH.items()}
    return (
        rng.normal(0, sd["part"], (p, 1, 1))
        + rng.normal(0, sd["operator"], (1, o, 1))
        + rng.normal(0, sd["interaction"], (p, o, 1))
        + rng.normal(0, sd["repeatability"], (p, o, r))
    )


def test_anova_recovers_known_components_monte_carlo() -> None:
    """Seeded Monte Carlo (seed 20261201): 3000 studies of 10 parts x 3 operators x 3 trials
    from the random-effects model with variances part 1.0, operator 0.09, interaction 0.0225,
    repeatability 0.04 (TRUTH).

    The ANOVA estimators (interaction included) are unbiased before truncation, so the mean of
    each ``raw`` estimate must equal the truth. Tolerance: four standard errors of the mean,
    computed from the simulated spread (the operator component, from 2 degrees of freedom, is
    the noisiest). The truncated, reported components are also checked: their median %GRR
    (study variation) must be within 3 points of the true 100 sqrt(0.1525 / 1.1525) = 36.38.
    """
    rng = np.random.default_rng(20261201)
    reps = 3000
    raw = {k: np.empty(reps) for k in TRUTH}
    pct = np.empty(reps)
    for k in range(reps):
        res = grr_anova(_simulate(rng, 10, 3, 3), interaction="include")
        for name in TRUTH:
            raw[name][k] = res.raw[name]
        pct[k] = res.pct_study_variation()["Total gauge R&R"]
    for name, true in TRUTH.items():
        se = float(raw[name].std(ddof=1)) / math.sqrt(reps)
        assert float(raw[name].mean()) == pytest.approx(true, abs=4 * se), name
    true_pct = 100 * math.sqrt(0.1525 / 1.1525)
    assert float(np.median(pct)) == pytest.approx(true_pct, abs=3.0)


def test_average_range_expectations_monte_carlo() -> None:
    """Seeded Monte Carlo (seed 99): 3000 studies, 10 x 3 x 3, TRUTH variances.

    Expected values (derived from the model; the common operator or part term cancels in a
    range): E[EV**2] = s2_e; E[raw AV**2] = s2_O + s2_PO / p; E[PV**2] = s2_P + s2_PO / o +
    s2_e / (o r). Tolerance four standard errors from the simulated spread.
    """
    p, o, r = 10, 3, 3
    rng = np.random.default_rng(99)
    reps = 3000
    out = {k: np.empty(reps) for k in ("repeatability", "operator", "part")}
    for k in range(reps):
        res = grr_average_range(_simulate(rng, p, o, r))
        for name in out:
            out[name][k] = res.raw[name]
    t = TRUTH
    expected = {
        "repeatability": t["repeatability"],
        "operator": t["operator"] + t["interaction"] / p,
        "part": t["part"] + t["interaction"] / o + t["repeatability"] / (o * r),
    }
    for name, value in expected.items():
        se = float(out[name].std(ddof=1)) / math.sqrt(reps)
        assert float(out[name].mean()) == pytest.approx(value, abs=4 * se), name


def test_interaction_auto_detects_strong_interaction() -> None:
    """Seeded (seed 3): interaction variance 1.0 against repeatability 0.01 gives an F test
    with p far below 0.25, so ``auto`` keeps the term (observed, reproducible by seed)."""
    rng = np.random.default_rng(3)
    y = rng.normal(0, 1, (8, 3, 1)) + rng.normal(0, 0.1, (8, 3, 3))
    res = grr_anova(y)
    assert res.interaction_included
    assert res.var_interaction > 0
    assert "kept" in res.notes[0]


def test_grr_array_from_long_format() -> None:
    parts = ["A", "A", "A", "A", "B", "B", "B", "B"]
    ops = ["x", "x", "y", "y", "x", "x", "y", "y"]
    y, pid, oid = grr_array(parts, ops, [1, 3, 2, 4, 5, 7, 8, 10])
    assert pid == ["A", "B"] and oid == ["x", "y"]
    assert y.tolist() == SMALL
    with pytest.raises(ValueError):
        grr_array(parts[:-1], ops[:-1], [1, 3, 2, 4, 5, 7, 8])


@settings(max_examples=60, deadline=None)
@given(st.integers(0, 10_000), st.floats(0.1, 10.0), st.floats(-50, 50))
def test_grr_invariant_to_location_and_scale(seed: int, scale: float, shift: float) -> None:
    """Properties: shifting data leaves components unchanged; scaling by c scales variances by
    c**2; percentages are unchanged; GRR + part = total."""
    y = np.random.default_rng(seed).normal(0, 1, (5, 3, 2))
    a = grr_anova(y, interaction="include")
    b = grr_anova(y * scale + shift, interaction="include")
    assert b.var_grr == pytest.approx(a.var_grr * scale**2, rel=1e-8, abs=1e-12)
    assert b.var_part == pytest.approx(a.var_part * scale**2, rel=1e-8, abs=1e-12)
    assert a.var_total == pytest.approx(a.var_grr + a.var_part)
    for key, value in a.pct_contribution().items():
        assert b.pct_contribution()[key] == pytest.approx(value, rel=1e-7, abs=1e-9)


# ---------------------------------------------------------------- attribute agreement


def test_cohen_kappa_closed_form() -> None:
    """a = y y n n, b = y n n n (closed form): p_o = 3/4; a has 1/2 'y', b has 1/4 'y', so
    p_e = 1/2 * 1/4 + 1/2 * 3/4 = 1/2 and kappa = (3/4 - 1/2) / (1/2) = 1/2."""
    k = cohen_kappa(list("yynn"), list("ynnn"))
    assert k.kappa == pytest.approx(0.5)
    assert k.observed == pytest.approx(0.75)
    assert k.expected == pytest.approx(0.5)
    assert cohen_kappa(list("abc"), list("abc")).kappa == pytest.approx(1.0)
    with pytest.raises(ValueError):
        cohen_kappa(list("aa"), list("aa"))


def test_fleiss_kappa_closed_form() -> None:
    """counts [[3,0],[0,3],[2,1]], m = 3 (closed form).

    P_i = 1, 1, (4 + 1 - 3) / 6 = 1/3, so Pbar = 7/9; p = (5/9, 4/9), P_e = 41/81;
    kappa = (63/81 - 41/81) / (40/81) = 22/40 = 0.55.
    """
    k = fleiss_kappa([[3, 0], [0, 3], [2, 1]])
    assert k.kappa == pytest.approx(0.55)
    assert k.observed == pytest.approx(7 / 9)
    assert k.expected == pytest.approx(41 / 81)
    with pytest.raises(ValueError):
        fleiss_kappa([[2, 0], [1, 2]])


def test_fleiss_equals_cohen_with_equal_marginals() -> None:
    """Fleiss' kappa with two ratings per item is Scott's pi, which equals Cohen's kappa when
    the two raters use each category equally often (Scott 1955 and Cohen 1960 differ only in
    p_e; with equal marginals the two p_e coincide). Here both raters use a 2x, b 2x, c 1x."""
    a = list("aabbc")
    b = ["a", "b", "a", "b", "c"]
    counts = [[(x == c) + (y == c) for c in "abc"] for x, y in zip(a, b, strict=True)]
    assert fleiss_kappa(counts).kappa == pytest.approx(cohen_kappa(a, b).kappa)


def test_fleiss_null_standard_error_monte_carlo() -> None:
    """Seeded Monte Carlo (seed 5): 4000 tables of 60 items rated by 4 raters at random with
    category probabilities (0.5, 0.3, 0.2), so true kappa = 0. The spread of kappa across
    tables must match the Fleiss-Nee-Landis null standard error within 5 % (the standard error
    of a standard deviation from 4000 draws is about 1.1 %), and the mean must be near 0."""
    rng = np.random.default_rng(5)
    probs = np.array([0.5, 0.3, 0.2])
    kappas, ses = [], []
    for _ in range(4000):
        counts = rng.multinomial(4, probs, size=60)
        k = fleiss_kappa(counts)
        assert k.se0 is not None
        kappas.append(k.kappa)
        ses.append(k.se0)
    assert float(np.std(kappas, ddof=1)) == pytest.approx(float(np.mean(ses)), rel=0.05)
    assert abs(float(np.mean(kappas))) < 0.01


def test_attribute_agreement_closed_form() -> None:
    """Two appraisers, three items, two trials, reference G G N (closed form).

    Ann: (G,G), (G,N), (N,N): within 2/3; every trial matches the reference on items 1 and 3:
    2/3. Bob: (G,G), (G,G), (N,N): within 1,
    vs reference 3/3. Between: items 1 and 3 agree for all four ratings, item 2 does not: 2/3;
    all vs reference also 2/3.
    Ann vs reference Cohen: pairs (G,G)(G,G)(G,G)(N,G)(N,N)(N,N): p_o = 5/6; Ann G 3/6,
    reference G 4/6: p_e = 1/2 * 2/3 + 1/2 * 1/3 = 1/2; kappa = (5/6 - 1/2) / (1/2) = 2/3.
    """
    res = attribute_agreement(
        {"Ann": [["G", "G"], ["G", "N"], ["N", "N"]], "Bob": [["G", "G"], ["G", "G"], ["N", "N"]]},
        reference=["G", "G", "N"],
    )
    ann, bob = res.appraisers
    assert ann.within == pytest.approx(2 / 3)
    assert ann.vs_reference == pytest.approx(2 / 3)
    assert ann.vs_reference_kappa == pytest.approx(2 / 3)
    assert bob.within == pytest.approx(1.0)
    assert bob.vs_reference == pytest.approx(1.0)
    assert res.between == pytest.approx(2 / 3)
    assert res.all_vs_reference == pytest.approx(2 / 3)
    assert res.between_kappa is not None
