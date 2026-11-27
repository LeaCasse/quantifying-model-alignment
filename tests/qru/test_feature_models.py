from __future__ import annotations

import numpy as np
import pytest

from qru_registerization.feature_models import (
    fixed_generator_readout_and_jacobian,
    functional_jacobian_diagnostics,
    observed_fourier_bandwidth,
    upload_mask,
)


def test_upload_masks_preserve_depth_and_distribute_data_gates() -> None:
    assert np.array_equal(upload_mask(4, 1), np.array([1.0, 0.0, 0.0, 0.0]))
    assert np.array_equal(upload_mask(4, 2), np.array([1.0, 0.0, 0.0, 1.0]))
    assert np.array_equal(upload_mask(4, 3), np.array([1.0, 1.0, 0.0, 1.0]))
    assert np.array_equal(upload_mask(4, 4), np.ones(4))
    with pytest.raises(ValueError):
        upload_mask(4, 0)
    with pytest.raises(ValueError):
        upload_mask(4, 5)


def test_fixed_generator_jacobian_matches_finite_differences() -> None:
    rng = np.random.default_rng(91)
    params = rng.normal(scale=0.4, size=(4, 3))
    xs = np.linspace(-1.1, 1.2, 9)
    mask = upload_mask(4, 3)
    values, jacobian = fixed_generator_readout_and_jacobian(params, xs, mask)
    assert values.shape == (len(xs),)
    assert jacobian.shape == (len(xs), params.size)

    epsilon = 2e-7
    numerical = np.empty_like(jacobian)
    for index in range(params.size):
        plus = params.copy().reshape(-1)
        minus = params.copy().reshape(-1)
        plus[index] += epsilon
        minus[index] -= epsilon
        plus_values, _ = fixed_generator_readout_and_jacobian(plus.reshape(params.shape), xs, mask)
        minus_values, _ = fixed_generator_readout_and_jacobian(
            minus.reshape(params.shape), xs, mask
        )
        numerical[:, index] = (plus_values - minus_values) / (2.0 * epsilon)
    assert np.allclose(jacobian, numerical, atol=2e-7, rtol=2e-6)


def test_upload_count_controls_functional_rank_and_fourier_support() -> None:
    rng = np.random.default_rng(2026)
    params = rng.normal(scale=0.7, size=(4, 3))
    xs = np.linspace(-np.pi, np.pi, 512, endpoint=False)
    ranks = []
    dimensions = []
    bandwidths = []
    for uploads in range(1, 5):
        values, jacobian = fixed_generator_readout_and_jacobian(params, xs, upload_mask(4, uploads))
        diagnostics = functional_jacobian_diagnostics(jacobian)
        ranks.append(diagnostics["rank"])
        dimensions.append(diagnostics["effective_dimension"])
        bandwidths.append(observed_fourier_bandwidth(values))
    assert ranks == [2, 4, 6, 8]
    assert bandwidths == [1, 2, 3, 4]
    assert np.all(np.diff(dimensions) > 0.0)
