from __future__ import annotations

import numpy as np

from qru_registerization.gauge_regularization import (
    gauge_gauss_newton_matrix,
    horizontalize_qru_lift,
    normalized_trapezoid_weights,
    projective_velocity_distortion,
    qru_gauge_action,
)
from qru_registerization.qru import (
    evaluate_trajectory,
    qru_state_differentials,
    random_qru_params,
)
from qru_registerization.readout_geometry import lift_velocity


def test_vertical_velocity_parameter_jacobian_matches_finite_differences() -> None:
    params = random_qru_params(depth=2, seed=141, scale=0.45)
    xs = np.linspace(-0.8, 0.9, 9)
    analytic = qru_state_differentials(params, xs)
    numerical = np.empty_like(analytic.vertical_velocity_dparams)
    epsilon = 1e-6

    for parameter_index in range(params.size):
        plus = params.copy().reshape(-1)
        minus = params.copy().reshape(-1)
        plus[parameter_index] += epsilon
        minus[parameter_index] -= epsilon
        plus_velocity = qru_state_differentials(plus.reshape(params.shape), xs).vertical_velocity
        minus_velocity = qru_state_differentials(minus.reshape(params.shape), xs).vertical_velocity
        numerical[:, parameter_index] = (plus_velocity - minus_velocity) / (2.0 * epsilon)

    assert np.allclose(
        analytic.vertical_velocity_dparams,
        numerical,
        atol=2e-6,
        rtol=2e-6,
    )


def test_horizontal_lift_preserves_rays_and_removes_vertical_action() -> None:
    params = random_qru_params(depth=4, seed=77, scale=0.65)
    xs = np.linspace(-np.pi, np.pi, 1001)
    original = evaluate_trajectory(params, xs)
    horizontal, phase, original_action = horizontalize_qru_lift(params, xs)
    horizontal_velocity = lift_velocity(horizontal, xs)
    weights = normalized_trapezoid_weights(xs)

    overlaps = np.einsum(
        "ni,ni->n",
        np.conj(original.states),
        horizontal[:, :, 0],
    )
    maximum_ray_infidelity = np.max(1.0 - np.abs(overlaps) ** 2)
    horizontal_vertical_action = float(weights @ horizontal_velocity.vertical_density)

    assert np.ptp(phase) > 0.0
    assert maximum_ray_infidelity < 2e-12
    assert horizontal_vertical_action < 2e-7
    assert np.isclose(
        original_action.raw,
        original_action.horizontal + original_action.vertical,
        atol=1e-12,
        rtol=1e-12,
    )


def test_gauge_gauss_newton_increment_is_positive_semidefinite() -> None:
    params = random_qru_params(depth=3, seed=19, scale=0.5)
    xs = np.linspace(-1.2, 1.3, 31)
    differentials = qru_state_differentials(params, xs)
    action = qru_gauge_action(params, xs)
    increment = gauge_gauss_newton_matrix(differentials, xs, action.horizontal)
    eigenvalues = np.linalg.eigvalsh(increment)

    assert eigenvalues.min() > -1e-12
    assert eigenvalues.max() > 1e-6
    assert np.trace(increment) > 0.0


def test_projective_velocity_distortion_is_normalized_and_nonnegative() -> None:
    params = random_qru_params(depth=3, seed=33, scale=0.4)
    xs = np.linspace(-1.0, 1.0, 41)
    derivative = qru_state_differentials(params, xs).bloch_dx

    assert projective_velocity_distortion(derivative, derivative, xs) == 0.0
    perturbed = derivative.copy()
    perturbed[:, 0] += 0.01 * np.cos(xs)
    value = projective_velocity_distortion(derivative, perturbed, xs)
    assert np.isfinite(value)
    assert value > 0.0
