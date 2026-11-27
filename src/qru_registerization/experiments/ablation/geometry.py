from __future__ import annotations

import numpy as np

from ...qru import evaluate_trajectory, random_qru_params
from ...quaternion_geometry import (
    bloch_from_quaternion,
    fubini_study_distance,
    quotient_quaternion_path_distances,
    su2_to_quaternion,
)
from ...readout_geometry import (
    axis_angle,
    gauge_steering_profile,
    orient_axis_to_target,
    readout_values,
    right_fibre_lift,
    select_quaternion_quotient_axis,
    select_quotient_axis,
    select_raw_lift_axis,
)
from .config import AblationConfig


def _smooth_random_gauge_profile(
    xs: np.ndarray,
    *,
    seed: int,
    harmonics: int = 4,
) -> np.ndarray:
    """Return a smooth, non-adversarial fibre phase with unit peak amplitude."""
    grid = np.asarray(xs, dtype=float).reshape(-1)
    if grid.size < 3 or np.any(np.diff(grid) <= 0.0):
        raise ValueError("xs must be a strictly increasing grid")
    if harmonics <= 0:
        raise ValueError("harmonics must be positive")
    normalized = 2.0 * np.pi * (grid - grid[0]) / np.ptp(grid)
    rng = np.random.default_rng(seed)
    profile = np.zeros_like(normalized)
    for frequency in range(1, harmonics + 1):
        scale = 1.0 / frequency
        profile += scale * (
            rng.normal() * np.sin(frequency * normalized)
            + rng.normal() * np.cos(frequency * normalized)
        )
    profile -= np.mean(profile)
    peak = float(np.max(np.abs(profile)))
    if peak <= 1e-12:
        raise RuntimeError("random gauge profile is numerically zero")
    return profile / peak


def geometry_task(
    task: int,
    config: AblationConfig,
) -> list[dict[str, object]]:
    xs = np.linspace(-np.pi, np.pi, config.geometry_points)
    params = random_qru_params(
        config.geometry_depth,
        seed=52000 + task,
        scale=0.75,
    )
    trajectory = evaluate_trajectory(params, xs)
    train_indices = np.arange(0, len(xs), 2)
    test_indices = np.arange(1, len(xs), 2)
    reference_selection = select_quotient_axis(
        trajectory.bloch[train_indices],
        trajectory.states[train_indices],
        xs[train_indices],
        eigengap_tol=-1.0,
    )
    if reference_selection.axis is None:
        raise RuntimeError(f"geometry task {task} has no reference axis")
    reference_axis = reference_selection.axis
    reference_train = readout_values(trajectory.bloch[train_indices], reference_axis)
    reference_test = readout_values(trajectory.bloch[test_indices], reference_axis)
    adversarial, _, _ = gauge_steering_profile(
        xs,
        trajectory.bloch,
        reference_axis,
    )
    adversarial /= max(float(np.max(np.abs(adversarial))), 1e-12)
    profiles = {
        "adversarial": adversarial,
        "smooth_random": _smooth_random_gauge_profile(xs, seed=62000 + task),
    }

    rows: list[dict[str, object]] = []
    for profile_name in config.gauge_profiles:
        profile = profiles[profile_name]
        for amplitude in config.gauge_amplitudes:
            gauged = right_fibre_lift(trajectory.unitaries, amplitude * profile)
            gauged_states = gauged[:, :, 0]
            gauged_quaternions = np.asarray([su2_to_quaternion(unitary) for unitary in gauged])
            train_states = gauged_states[train_indices]
            train_quaternions = gauged_quaternions[train_indices]
            state_distances = np.asarray(
                [
                    fubini_study_distance(train_states[index], train_states[index + 1])
                    for index in range(len(train_states) - 1)
                ]
            )
            quaternion_distances = quotient_quaternion_path_distances(train_quaternions)
            distance_error = float(np.max(np.abs(state_distances - quaternion_distances)))
            reconstructed_bloch = np.asarray(
                [bloch_from_quaternion(value) for value in train_quaternions]
            )
            bloch_error = float(
                np.max(
                    np.linalg.norm(reconstructed_bloch - trajectory.bloch[train_indices], axis=1)
                )
            )
            methods = {
                "state_quotient": select_quotient_axis(
                    trajectory.bloch[train_indices],
                    train_states,
                    xs[train_indices],
                    eigengap_tol=-1.0,
                ),
                "quaternion_quotient": select_quaternion_quotient_axis(
                    trajectory.bloch[train_indices],
                    train_quaternions,
                    xs[train_indices],
                    eigengap_tol=-1.0,
                ),
                "raw_quaternion_lift": select_raw_lift_axis(
                    trajectory.bloch[train_indices],
                    train_quaternions,
                    xs[train_indices],
                    eigengap_tol=-1.0,
                ),
            }
            for method, selection in methods.items():
                if selection.axis is None:
                    raise RuntimeError(f"geometry task {task} failed for {method}")
                axis, _ = orient_axis_to_target(
                    selection.axis,
                    trajectory.bloch[train_indices],
                    reference_train,
                )
                prediction = trajectory.bloch[test_indices] @ axis
                residual = prediction - reference_test
                rows.append(
                    {
                        "task": task,
                        "gauge_profile": profile_name,
                        "gauge_amplitude": amplitude,
                        "method": method,
                        "axis_drift_deg": float(np.degrees(axis_angle(axis, reference_axis))),
                        "coordinate_rmse": float(np.sqrt(np.mean(residual**2))),
                        "downstream_infidelity": float(
                            np.mean(np.sin(config.gamma * residual) ** 2)
                        ),
                        "eigengap": selection.eigengap,
                        "state_quaternion_distance_max_error": distance_error,
                        "quaternion_bloch_reconstruction_max_error": bloch_error,
                    }
                )
    return rows
