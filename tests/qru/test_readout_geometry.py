from __future__ import annotations

import numpy as np
import pytest

from qru_registerization.qru import evaluate_trajectory, random_qru_params
from qru_registerization.quaternion_geometry import su2_to_quaternion
from qru_registerization.readout_geometry import (
    axis_angle,
    canonical_axis,
    gauge_steering_profile,
    lift_velocity,
    projective_speed_density,
    quotient_weights,
    right_fibre_lift,
    select_axis,
    select_quotient_axis,
    select_raw_lift_axis,
    tangent_covariance,
    tangent_energy,
)


def test_canonical_axis_is_sign_invariant() -> None:
    axis = np.array([-0.2, 0.9, -0.3])
    assert np.allclose(canonical_axis(axis), canonical_axis(-axis))
    with pytest.raises(ValueError):
        canonical_axis(np.zeros(3))


def test_degenerate_covariance_is_rejected() -> None:
    xs = np.linspace(0.0, 2.0 * np.pi, 801)
    path = np.column_stack([np.cos(xs), np.sin(xs), np.zeros_like(xs)])
    result = select_axis(
        path,
        weights=np.ones(len(xs) - 1),
        xs=xs,
        method="test",
        eigengap_tol=1e-3,
    )
    assert result.axis is None
    assert not result.identifiable


def test_tangent_covariance_is_positive_semidefinite() -> None:
    xs = np.linspace(-1.0, 1.0, 101) ** 3
    xs.sort()
    path = np.column_stack(
        [
            np.sqrt(1.0 - 0.2**2) * np.cos(xs),
            np.sqrt(1.0 - 0.2**2) * np.sin(xs),
            np.full_like(xs, 0.2),
        ]
    )
    covariance = tangent_covariance(path, xs=xs)
    assert np.allclose(covariance, covariance.T, atol=1e-12)
    assert np.min(np.linalg.eigvalsh(covariance)) >= -1e-12


def test_gauge_steering_profile_targets_resolved_interior_motion() -> None:
    xs = np.linspace(-np.pi, np.pi, 401)
    trajectory = evaluate_trajectory(random_qru_params(depth=5, seed=13, scale=0.9), xs)
    quotient = select_quotient_axis(trajectory.bloch, trajectory.states, xs, eigengap_tol=-1.0)
    assert quotient.axis is not None
    profile, center, alignment = gauge_steering_profile(xs, trajectory.bloch, quotient.axis)
    assert profile.shape == xs.shape
    assert np.all(np.diff(profile) >= 0.0)
    assert xs[0] < center < xs[-1]
    assert 0.0 <= alignment <= 1.0


def test_right_fibre_lift_preserves_quotient_axis() -> None:
    xs = np.linspace(-1.4, 1.2, 321)
    trajectory = evaluate_trajectory(random_qru_params(depth=3, seed=7, scale=0.8), xs)
    phases = 2.3 * np.tanh((xs - 0.15) / 0.27)
    lifted = right_fibre_lift(trajectory.unitaries, phases)
    ket0 = np.array([1.0, 0.0], dtype=complex)
    lifted_states = np.einsum("nij,j->ni", lifted, ket0)
    expected = trajectory.states * np.exp(-0.5j * phases)[:, None]
    assert np.max(np.linalg.norm(lifted_states - expected, axis=1)) < 1e-12

    base = select_quotient_axis(trajectory.bloch, trajectory.states, xs, eigengap_tol=-1.0)
    transformed = select_quotient_axis(trajectory.bloch, lifted_states, xs, eigengap_tol=-1.0)
    assert base.axis is not None and transformed.axis is not None
    assert axis_angle(base.axis, transformed.axis) < 1e-8


def test_raw_lift_axis_can_be_changed_without_changing_states() -> None:
    xs = np.linspace(-np.pi, np.pi, 401)
    trajectory = evaluate_trajectory(random_qru_params(depth=5, seed=13, scale=0.9), xs)
    quotient = select_quotient_axis(trajectory.bloch, trajectory.states, xs, eigengap_tol=-1.0)
    lifted = right_fibre_lift(trajectory.unitaries, 3.0 * np.tanh((xs - 0.2) / 0.32))
    raw = select_raw_lift_axis(
        trajectory.bloch,
        np.asarray([su2_to_quaternion(unitary) for unitary in lifted]),
        xs,
        eigengap_tol=-1.0,
    )
    assert quotient.axis is not None and raw.axis is not None
    assert np.degrees(axis_angle(quotient.axis, raw.axis)) > 10.0


def test_horizontal_velocity_matches_projective_speed() -> None:
    xs = np.linspace(-1.2, 1.2, 501)
    trajectory = evaluate_trajectory(random_qru_params(depth=2, seed=11, scale=0.7), xs)
    decomposition = lift_velocity(trajectory.unitaries, xs)
    projective = projective_speed_density(trajectory.states, xs)
    assert np.max(np.abs(decomposition.horizontal_density[4:-4] - projective[4:-4])) < 5e-4


def test_quotient_axis_maximizes_weighted_tangent_energy() -> None:
    xs = np.linspace(-np.pi, np.pi, 201)
    trajectory = evaluate_trajectory(random_qru_params(depth=5, seed=13, scale=0.9), xs)
    result = select_quotient_axis(trajectory.bloch, trajectory.states, xs)
    assert result.axis is not None
    weights = quotient_weights(trajectory.states, xs)
    optimum = tangent_energy(trajectory.bloch, result.axis, weights=weights, xs=xs)
    for axis in np.eye(3):
        assert optimum + 1e-12 >= tangent_energy(trajectory.bloch, axis, weights=weights, xs=xs)
