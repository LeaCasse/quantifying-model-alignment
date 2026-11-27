from __future__ import annotations

import numpy as np

from ...gauge_regularization import qru_gauge_action
from ...interface import analytic_qae_phase_distribution, phase_index_to_signed_code
from ...qru import evaluate_trajectory
from ...readout_geometry import (
    axis_angle,
    orient_axis_to_target,
    readout_values,
    select_quotient_axis,
)
from ...training import (
    interlaced_grid,
    refine_state_teacher_with_gauge,
    state_infidelity,
)
from ...validation.protocol import config_fingerprint
from ..runtime import (
    REGULARIZATION_SELECTED_CSV,
    benchmark_checkpoint,
    read_csv,
    read_json,
)
from .config import (
    PROTOCOL_VERSION,
    RegisterConfig,
)


def _decoded_values(phase_bits: int, magnitude_bits: int) -> np.ndarray:
    return np.asarray(
        [
            phase_index_to_signed_code(index, phase_bits, magnitude_bits)[2]
            for index in range(2**phase_bits)
        ],
        dtype=float,
    )


def _point_statistics(
    probability: float,
    exact_signed: float,
    teacher_signed: float,
    decoded_values: np.ndarray,
    phase_bits: int,
    gamma: float,
) -> dict[str, float]:
    distribution_map = analytic_qae_phase_distribution(probability, phase_bits)
    distribution = np.asarray(
        [distribution_map[index] for index in range(2**phase_bits)],
        dtype=float,
    )
    internal_delta = decoded_values - exact_signed
    teacher_delta = decoded_values - teacher_signed
    expected_signed = float(distribution @ decoded_values)
    coherent_overlap = float(distribution @ np.cos(gamma * teacher_delta))
    return {
        "expected_signed": expected_signed,
        "internal_abs_error": float(distribution @ np.abs(internal_delta)),
        "teacher_abs_error": float(distribution @ np.abs(teacher_delta)),
        "teacher_sq_error": float(distribution @ (teacher_delta**2)),
        "teacher_bias": abs(expected_signed - teacher_signed),
        "coherent_infidelity": max(0.0, 1.0 - coherent_overlap**2),
    }


def _variant_rows(
    *,
    task: int,
    regularization: str,
    axis_type: str,
    trajectory_train,
    trajectory_test,
    teacher_axis: np.ndarray,
    teacher_train_target: np.ndarray,
    teacher_test_target: np.ndarray,
    config: RegisterConfig,
) -> list[dict[str, object]]:
    if axis_type == "quotient":
        selection = select_quotient_axis(
            trajectory_train.bloch,
            trajectory_train.states,
            trajectory_train.xs,
            eigengap_tol=-1.0,
        )
        if selection.axis is None:
            raise RuntimeError(f"task {task} has no quotient axis")
        candidate_axis = selection.axis
        eigengap = float(selection.eigengap)
    elif axis_type == "fixed_z":
        candidate_axis = np.array([0.0, 0.0, 1.0])
        eigengap = float("nan")
    else:
        raise ValueError("axis_type must be 'quotient' or 'fixed_z'")

    axis, orientation = orient_axis_to_target(
        candidate_axis,
        trajectory_train.bloch,
        teacher_train_target,
    )
    exact_signed = readout_values(trajectory_test.bloch, axis)
    probabilities = np.clip(0.5 * (1.0 + exact_signed), 0.0, 1.0)
    state_axis_mae = float(np.mean(np.abs(exact_signed - teacher_test_target)))
    state_axis_rmse = float(np.sqrt(np.mean((exact_signed - teacher_test_target) ** 2)))

    rows: list[dict[str, object]] = []
    for phase_bits, magnitude_bits in config.precisions:
        decoded = _decoded_values(phase_bits, magnitude_bits)
        point_values = [
            _point_statistics(
                float(probability),
                float(signed_value),
                float(target_value),
                decoded,
                phase_bits,
                config.gamma,
            )
            for probability, signed_value, target_value in zip(
                probabilities,
                exact_signed,
                teacher_test_target,
                strict=True,
            )
        ]
        rows.append(
            {
                "task": task,
                "axis_type": axis_type,
                "regularization": regularization,
                "phase_bits": phase_bits,
                "magnitude_bits": magnitude_bits,
                "axis_orientation": orientation,
                "axis_angle_to_teacher_deg": float(np.degrees(axis_angle(axis, teacher_axis))),
                "axis_eigengap": eigengap,
                "state_axis_mae": state_axis_mae,
                "state_axis_rmse": state_axis_rmse,
                "register_internal_abs_error": float(
                    np.mean([item["internal_abs_error"] for item in point_values])
                ),
                "expected_teacher_abs_error": float(
                    np.mean([item["teacher_abs_error"] for item in point_values])
                ),
                "expected_teacher_rmse": float(
                    np.sqrt(np.mean([item["teacher_sq_error"] for item in point_values]))
                ),
                "expected_teacher_bias": float(
                    np.mean([item["teacher_bias"] for item in point_values])
                ),
                "coherent_infidelity": float(
                    np.mean([item["coherent_infidelity"] for item in point_values])
                ),
                "downstream_error_bound": float(
                    config.gamma * np.mean([item["teacher_abs_error"] for item in point_values])
                ),
            }
        )
    return rows


def run_task(arguments):
    task, selected_lambda, config, validation_config, current_fingerprint = arguments
    benchmark = read_json(benchmark_checkpoint(task))
    if benchmark.get("config_fingerprint") != config_fingerprint(validation_config):
        raise RuntimeError(f"benchmark task {task} has a stale fingerprint")

    split = interlaced_grid(validation_config.n_per_split)
    initial_params = np.asarray(benchmark["student_params"], dtype=float)
    teacher_params = np.asarray(benchmark["teacher_params"], dtype=float)
    teacher_train = evaluate_trajectory(teacher_params, split.train)
    teacher_validation = evaluate_trajectory(teacher_params, split.validation)
    teacher_test = evaluate_trajectory(teacher_params, split.test)
    gauge_scale = qru_gauge_action(teacher_params, split.train).horizontal

    control_fit = refine_state_teacher_with_gauge(
        initial_params=initial_params,
        train_x=split.train,
        validation_x=split.validation,
        teacher_train=teacher_train.bloch,
        teacher_validation=teacher_validation.bloch,
        gauge_lambda=0.0,
        gauge_scale=gauge_scale,
        max_nfev=config.max_nfev,
    )
    regularized_fit = refine_state_teacher_with_gauge(
        initial_params=initial_params,
        train_x=split.train,
        validation_x=split.validation,
        teacher_train=teacher_train.bloch,
        teacher_validation=teacher_validation.bloch,
        gauge_lambda=selected_lambda,
        gauge_scale=gauge_scale,
        max_nfev=config.max_nfev,
    )

    control_train = evaluate_trajectory(control_fit.params, split.train)
    control_test = evaluate_trajectory(control_fit.params, split.test)
    regularized_train = evaluate_trajectory(regularized_fit.params, split.train)
    regularized_test = evaluate_trajectory(regularized_fit.params, split.test)

    teacher_selection = select_quotient_axis(
        teacher_train.bloch,
        teacher_train.states,
        teacher_train.xs,
        eigengap_tol=-1.0,
    )
    if teacher_selection.axis is None:
        raise RuntimeError(f"teacher task {task} has no quotient axis")
    teacher_axis = teacher_selection.axis
    teacher_train_target = readout_values(teacher_train.bloch, teacher_axis)
    teacher_test_target = readout_values(teacher_test.bloch, teacher_axis)

    metrics: list[dict[str, object]] = []
    for regularization, train_trajectory, test_trajectory in (
        ("control", control_train, control_test),
        ("regularized", regularized_train, regularized_test),
    ):
        for axis_type in ("quotient", "fixed_z"):
            metrics.extend(
                _variant_rows(
                    task=task,
                    regularization=regularization,
                    axis_type=axis_type,
                    trajectory_train=train_trajectory,
                    trajectory_test=test_trajectory,
                    teacher_axis=teacher_axis,
                    teacher_train_target=teacher_train_target,
                    teacher_test_target=teacher_test_target,
                    config=config,
                )
            )

    selected_rows = read_csv(REGULARIZATION_SELECTED_CSV)
    committed = next(row for row in selected_rows if int(float(row["task"])) == task)
    control_action = qru_gauge_action(control_fit.params, split.test)
    regularized_action = qru_gauge_action(regularized_fit.params, split.test)
    reproduction = {
        "control_test_infidelity_abs_delta": abs(
            state_infidelity(control_test.bloch, teacher_test.bloch)
            - float(committed["control_test_infidelity"])
        ),
        "regularized_test_infidelity_abs_delta": abs(
            state_infidelity(regularized_test.bloch, teacher_test.bloch)
            - float(committed["selected_test_infidelity"])
        ),
        "control_vertical_action_abs_delta": abs(
            control_action.vertical - float(committed["control_test_vertical_action"])
        ),
        "regularized_vertical_action_abs_delta": abs(
            regularized_action.vertical - float(committed["selected_test_vertical_action"])
        ),
    }
    return task, {
        "protocol_version": PROTOCOL_VERSION,
        "fingerprint": current_fingerprint,
        "task": task,
        "selected_lambda": selected_lambda,
        "control_success": bool(control_fit.success),
        "regularized_success": bool(regularized_fit.success),
        "reproduction": reproduction,
        "metrics": metrics,
    }
