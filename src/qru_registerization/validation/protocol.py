from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np

from ..qru import QRUTrajectory, evaluate_trajectory, random_qru_params
from ..readout_geometry import (
    AxisSelection,
    axis_angle,
    gauge_steering_profile,
    quotient_weights,
    raw_unitary_weights,
    readout_values,
    right_fibre_lift,
    select_axis,
    select_best_pauli_axis,
    tangent_energy,
)
from ..training import (
    InterlacedGrid,
    evaluate_state_model,
    fit_state_teacher,
    interlaced_grid,
)

PROTOCOL_VERSION = 2
METHODS = (
    "fixed_z",
    "best_pauli",
    "quotient",
    "raw_lift",
    "raw_lift_gauged",
)
THRESHOLDED_METHODS = ("quotient", "raw_lift", "raw_lift_gauged")


@dataclass(frozen=True)
class ValidationConfig:
    n_tasks: int = 24
    teacher_depth: int = 6
    teacher_scale: float = 0.65
    candidate_depths: tuple[int, ...] = (4,)
    restarts: int = 2
    n_per_split: int = 41
    max_nfev: int = 220
    gauge_amplitude: float = 3.0
    gauge_width: float = 0.32
    validation_target_q90_deg: float = 20.0
    minimum_identified_coverage: float = 0.60


def config_fingerprint(config: ValidationConfig) -> str:
    payload = {
        "protocol_version": PROTOCOL_VERSION,
        "configuration": asdict(config),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()[:16]


def _teacher_trajectories(
    seed: int,
    split: InterlacedGrid,
    config: ValidationConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    params = random_qru_params(
        depth=config.teacher_depth,
        seed=seed,
        scale=config.teacher_scale,
    )
    return (
        params,
        evaluate_trajectory(params, split.train).bloch,
        evaluate_trajectory(params, split.validation).bloch,
        evaluate_trajectory(params, split.test).bloch,
    )


def _select_axis(trajectory: QRUTrajectory, method: str) -> AxisSelection:
    weights = (
        quotient_weights(trajectory.states, trajectory.xs)
        if method == "quotient"
        else raw_unitary_weights(trajectory.unitaries, trajectory.xs)
    )
    return select_axis(
        trajectory.bloch,
        weights=weights,
        xs=trajectory.xs,
        method=method,
        energy_tol=1e-12,
        eigengap_tol=-1.0,
    )


def _select_gauged_axis(
    trajectory: QRUTrajectory,
    phases: np.ndarray,
    method: str,
) -> tuple[AxisSelection, float]:
    lifted = right_fibre_lift(trajectory.unitaries, phases)
    lifted_states = lifted[:, :, 0]
    expected = trajectory.states * np.exp(-0.5j * phases)[:, None]
    state_error = float(np.max(np.linalg.norm(lifted_states - expected, axis=1)))
    weights = (
        quotient_weights(lifted_states, trajectory.xs)
        if method == "quotient"
        else raw_unitary_weights(lifted, trajectory.xs)
    )
    return (
        select_axis(
            trajectory.bloch,
            weights=weights,
            xs=trajectory.xs,
            method=method,
            energy_tol=1e-12,
            eigengap_tol=-1.0,
        ),
        state_error,
    )


def _test_metrics(
    student: QRUTrajectory,
    teacher_bloch: np.ndarray,
    axis: np.ndarray,
) -> dict[str, float]:
    weights = quotient_weights(student.states, student.xs)
    energy = tangent_energy(student.bloch, axis, weights=weights, xs=student.xs)
    oracle = select_axis(
        student.bloch,
        weights=weights,
        xs=student.xs,
        method="test_oracle",
        eigengap_tol=-1.0,
    )
    student_readout = readout_values(student.bloch, axis)
    teacher_readout = readout_values(teacher_bloch, axis)
    mse = float(np.mean((student_readout - teacher_readout) ** 2))
    return {
        "test_energy": float(energy),
        "test_efficiency": float(energy / oracle.energy),
        "test_readout_mse": mse,
        "test_readout_nrmse": float(np.sqrt(mse / max(float(np.var(teacher_readout)), 1e-12))),
    }


def _require_axes(*selections: AxisSelection) -> None:
    if any(selection.axis is None for selection in selections):
        raise RuntimeError("trained trajectory has no principal axis")


def train_task(
    task_index: int,
    config: ValidationConfig,
    split: InterlacedGrid | None = None,
) -> dict[str, object]:
    """Fit and select on train/validation, then evaluate once on test."""
    split = interlaced_grid(config.n_per_split) if split is None else split
    teacher_seed = 1000 + task_index
    teacher_params, teacher_train, teacher_validation, teacher_test = _teacher_trajectories(
        teacher_seed, split, config
    )
    best, fits = fit_state_teacher(
        train_x=split.train,
        validation_x=split.validation,
        teacher_train=teacher_train,
        teacher_validation=teacher_validation,
        candidate_depths=config.candidate_depths,
        restarts=config.restarts,
        seed=5000 + task_index,
        max_nfev=config.max_nfev,
    )

    student_train = evaluate_trajectory(best.params, split.train)
    student_validation = evaluate_trajectory(best.params, split.validation)
    student_test = evaluate_trajectory(best.params, split.test)
    test_loss, test_infidelity = evaluate_state_model(
        best.params,
        split.test,
        teacher_test,
    )

    quotient_train = _select_axis(student_train, "quotient")
    quotient_validation = _select_axis(student_validation, "quotient")
    raw_train = _select_axis(student_train, "raw_lift")
    raw_validation = _select_axis(student_validation, "raw_lift")
    _require_axes(quotient_train, quotient_validation, raw_train, raw_validation)

    profile, gauge_center, target_alignment = gauge_steering_profile(
        student_train.xs,
        student_train.bloch,
        quotient_train.axis,
        width=config.gauge_width,
    )
    train_phases = config.gauge_amplitude * profile
    validation_phases = config.gauge_amplitude * np.tanh(
        (student_validation.xs - gauge_center) / config.gauge_width
    )
    raw_gauged_train, train_state_error = _select_gauged_axis(
        student_train,
        train_phases,
        "raw_lift_gauged",
    )
    raw_gauged_validation, validation_state_error = _select_gauged_axis(
        student_validation,
        validation_phases,
        "raw_lift_gauged",
    )
    quotient_gauged_train, _ = _select_gauged_axis(
        student_train,
        train_phases,
        "quotient",
    )
    _require_axes(raw_gauged_train, raw_gauged_validation, quotient_gauged_train)

    pauli = select_best_pauli_axis(
        student_train.bloch,
        weights=quotient_weights(student_train.states, student_train.xs),
        xs=student_train.xs,
    )
    if pauli.axis is None:
        raise RuntimeError("trained trajectory has no Pauli readout")
    best_pauli, pauli_margin = pauli.axis, pauli.eigengap
    z_axis = np.array([0.0, 0.0, 1.0])
    record: dict[str, object] = {
        "protocol_version": PROTOCOL_VERSION,
        "config_fingerprint": config_fingerprint(config),
        "task": task_index,
        "teacher_seed": teacher_seed,
        "selected_depth": best.depth,
        "selected_restart": best.restart,
        "train_state_loss": best.train_loss,
        "validation_state_loss": best.validation_loss,
        "test_state_loss": test_loss,
        "test_infidelity": test_infidelity,
        "validation_minus_train_state_loss": best.validation_loss - best.train_loss,
        "test_minus_validation_state_loss": test_loss - best.validation_loss,
        "nfev": best.nfev,
        "success": best.success,
        "quotient_gamma": float(quotient_train.eigengap),
        "raw_lift_gamma": float(raw_train.eigengap),
        "raw_lift_gauged_gamma": float(raw_gauged_train.eigengap),
        "best_pauli_margin": pauli_margin,
        "quotient_validation_drift_deg": float(
            np.degrees(axis_angle(quotient_train.axis, quotient_validation.axis))
        ),
        "raw_lift_validation_drift_deg": float(
            np.degrees(axis_angle(raw_train.axis, raw_validation.axis))
        ),
        "raw_lift_gauged_validation_drift_deg": float(
            np.degrees(axis_angle(raw_gauged_train.axis, raw_gauged_validation.axis))
        ),
        "quotient_angle_to_z_deg": float(np.degrees(axis_angle(quotient_train.axis, z_axis))),
        "raw_lift_angle_to_z_deg": float(np.degrees(axis_angle(raw_train.axis, z_axis))),
        "raw_lift_gauged_angle_to_z_deg": float(
            np.degrees(axis_angle(raw_gauged_train.axis, z_axis))
        ),
        "best_pauli_angle_to_z_deg": float(np.degrees(axis_angle(best_pauli, z_axis))),
        "gauge_center": gauge_center,
        "gauge_target_alignment": target_alignment,
        "gauge_state_equivalence_error": max(
            train_state_error,
            validation_state_error,
        ),
        "quotient_gauge_axis_drift_deg": float(
            np.degrees(axis_angle(quotient_train.axis, quotient_gauged_train.axis))
        ),
        "raw_gauge_axis_drift_deg": float(
            np.degrees(axis_angle(raw_train.axis, raw_gauged_train.axis))
        ),
        "student_params": best.params.tolist(),
        "teacher_params": teacher_params.tolist(),
        "quotient_axis": quotient_train.axis.tolist(),
        "raw_lift_axis": raw_train.axis.tolist(),
        "raw_lift_gauged_axis": raw_gauged_train.axis.tolist(),
        "best_pauli_axis": best_pauli.tolist(),
        "quotient_eigenvalues": quotient_train.eigenvalues.tolist(),
        "raw_lift_eigenvalues": raw_train.eigenvalues.tolist(),
        "raw_lift_gauged_eigenvalues": raw_gauged_train.eigenvalues.tolist(),
        "candidate_fits": [asdict(fit) | {"params": fit.params.tolist()} for fit in fits],
    }

    axes = {
        "fixed_z": z_axis,
        "best_pauli": best_pauli,
        "quotient": quotient_train.axis,
        "raw_lift": raw_train.axis,
        "raw_lift_gauged": raw_gauged_train.axis,
    }
    for method, axis in axes.items():
        record.update(
            {
                f"{method}_{key}": value
                for key, value in _test_metrics(student_test, teacher_test, axis).items()
            }
        )
    return record
