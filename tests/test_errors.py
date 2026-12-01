"""Input checks: every public function refuses impossible arguments with a ValueError whose
message names the problem. Expected messages are the ones each check states."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from procval.capability import (
    capability,
    cp_interval,
    cpk_interval,
    cpm,
    cpm_interval,
    normality,
    percentile_capability,
    sigma_within,
)
from procval.msa import (
    attribute_agreement,
    cohen_kappa,
    fleiss_kappa,
    grr_anova,
    grr_array,
    grr_average_range,
)
from procval.sampling import (
    demonstrated_reliability,
    lot_defectives,
    oc_binomial,
    oc_hypergeometric,
    reliability_sample_size,
    single_sampling_plan,
    success_run_reliability,
    tolerance_sample_size,
)

STUDY = np.arange(12, dtype=float).reshape(3, 2, 2)

CASES: list[tuple[Callable[..., Any], tuple[Any, ...], str]] = [
    (capability, ([1.0], 0.0, 2.0), "at least two"),
    (capability, ([1.0, float("nan")], 0.0, 2.0), "non-finite"),
    (capability, ([1.0, 2.0, 3.0], 0.0, 5.0, None, 1, None, 1.5), "alpha"),
    (cpm, (0.0, 1.0, 0.5, 0.0), "sigma"),
    (sigma_within, ([1.0, 2.0, 3.0], 0), "subgroup_size"),
    (sigma_within, ([1.0, 2.0, 3.0], 1, "range"), "at least 2"),
    (sigma_within, ([2.0, 2.0, 3.0, 3.0], 2, "range"), "no variation"),
    (cp_interval, (1.0, 1), "at least 2"),
    (cpk_interval, (1.0, 1), "at least 2"),
    (cpm_interval, (1.0, 1, 0.0, 1.0, 0.0), "at least 2"),
    (normality, ([1.0, 2.0],), "three"),
    (percentile_capability, (None, 0.0, 1.0), "data or a distribution"),
    (percentile_capability, ([1.0, 1.0, 1.0], 0.0, 2.0), "degenerate"),
    (oc_binomial, (0, 0, 0.1), "n must"),
    (oc_binomial, (5, 5, 0.1), "c must"),
    (oc_hypergeometric, (10, 2, 0, 11), "defectives"),
    (lot_defectives, (0.1, 0), "lot_size"),
    (lot_defectives, (1.5, 10), "p must"),
    (single_sampling_plan, (0.01, 0.05, 0.05, 0.1, 1), "lot_size"),
    (single_sampling_plan, (0.01, 0.02, 0.05, 0.1, 10), "too small"),
    (single_sampling_plan, (0.01, 0.011, 0.05, 0.1, None, 50), "no plan"),
    (success_run_reliability, (0, 0.95), "n must"),
    (reliability_sample_size, (0.95, 0.95, -1), "non-negative"),
    (demonstrated_reliability, (5, 5, 0.95), "failures"),
    (tolerance_sample_size, (0.99, 0.95, 3.0, "three"), "sided"),
    (grr_array, (["a"], ["x", "y"], [1.0]), "same length"),
    (grr_anova, (np.zeros((3, 2)),), "y\\[part, operator, trial\\]"),
    (grr_anova, (np.zeros((1, 2, 2)),), "at least 2 parts"),
    (grr_anova, (np.full((3, 2, 2), np.nan),), "non-finite"),
    (grr_anova, (STUDY, 0.0), "tolerance"),
    (grr_anova, (STUDY, None, "auto", 1.5), "alpha_to_remove"),
    (grr_anova, (STUDY[:, :1, :],), "at least 2 operators"),
    (grr_anova, (STUDY, None, "sometimes"), "interaction must"),
    (cohen_kappa, (["a"], ["a", "b"]), "same length"),
    (cohen_kappa, ([], []), "no items"),
    (fleiss_kappa, ([1, 2],), "2-D"),
    (fleiss_kappa, ([[1, -1]],), "non-negative"),
    (fleiss_kappa, ([[3, 0], [3, 0]],), "one category"),
    (attribute_agreement, ({},), "no appraisers"),
]


@pytest.mark.parametrize(("func", "args", "message"), CASES)
def test_bad_arguments_raise(func: Callable[..., Any], args: tuple[Any, ...], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        func(*args)


@pytest.mark.parametrize("method", [grr_anova, grr_average_range])
def test_constant_gauge_data_is_refused(method: Callable[..., Any]) -> None:
    """Every reading equal: all variance components are zero and every percentage is 0/0.
    The review found nan tables; the study is now refused with a clear message."""
    with pytest.raises(ValueError, match="no variation"):
        method(np.full((3, 2, 2), 5.0))
