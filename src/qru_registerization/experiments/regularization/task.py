from __future__ import annotations

import numpy as np

from ...gauge_regularization import (
    gauge_action_from_differentials,
    projective_velocity_distortion,
    qru_gauge_action,
)
from ...qru import qru_state_differentials
from ...training import interlaced_grid, refine_state_teacher_with_gauge, state_loss
from ...validation.protocol import ValidationConfig
from ..benchmark import benchmark_fingerprint
from ..runtime import (
    benchmark_checkpoint,
    read_json,
    regularization_checkpoint,
)
from .config import (
    PROTOCOL_VERSION,
    SPLIT_NAMES,
    implementation_fingerprint,
    optimization_fingerprint,
    result_fingerprint,
)


def _benchmark_record(task: int, validation_config: ValidationConfig) -> dict[str, object]:
    record = read_json(benchmark_checkpoint(task))
    expected = benchmark_fingerprint(validation_config)
    if record.get("benchmark_fingerprint") != expected:
        raise RuntimeError(
            f"benchmark checkpoint {task} has fingerprint "
            f"{record.get('benchmark_fingerprint')!r}, expected {expected!r}"
        )
    return record


def _teacher_differentials(record: dict[str, object], split):
    teacher_params = np.asarray(record["teacher_params"], dtype=float)
    return teacher_params, {
        "train": qru_state_differentials(teacher_params, split.train),
        "validation": qru_state_differentials(teacher_params, split.validation),
        "test": qru_state_differentials(teacher_params, split.test),
    }


def _split_items(split):
    return tuple((name, getattr(split, name)) for name in SPLIT_NAMES)


def _metrics(
    params: np.ndarray,
    xs: np.ndarray,
    teacher,
    control,
) -> dict[str, float]:
    differentials = qru_state_differentials(params, xs)
    action = gauge_action_from_differentials(differentials, xs)
    teacher_action = gauge_action_from_differentials(teacher, xs)
    loss = state_loss(differentials.bloch, teacher.bloch)
    control_loss = state_loss(differentials.bloch, control.bloch)
    return {
        "state_loss": loss,
        "infidelity": 0.25 * loss,
        "raw_action": action.raw,
        "horizontal_action": action.horizontal,
        "vertical_action": action.vertical,
        "waste_fraction": action.waste_fraction,
        "vertical_to_horizontal": action.vertical_to_horizontal,
        "control_state_infidelity": 0.25 * control_loss,
        "control_velocity_distortion": projective_velocity_distortion(
            control.bloch_dx,
            differentials.bloch_dx,
            xs,
        ),
        "teacher_velocity_distortion": projective_velocity_distortion(
            teacher.bloch_dx,
            differentials.bloch_dx,
            xs,
        ),
        "teacher_horizontal_action_ratio": action.horizontal
        / max(teacher_action.horizontal, 1e-15),
        "action_residual": action.raw - action.horizontal - action.vertical,
    }


def _evaluate_splits(
    params: np.ndarray,
    split,
    teacher: dict[str, object],
    control: dict[str, object],
) -> dict[str, float]:
    values: dict[str, float] = {}
    for name, xs in _split_items(split):
        values.update(
            {
                f"{name}_{key}": value
                for key, value in _metrics(params, xs, teacher[name], control[name]).items()
            }
        )
    return values


def _candidate_is_finite(candidate: dict[str, object]) -> bool:
    ignored = {"params", "message"}
    return all(
        np.isfinite(float(value))
        for key, value in candidate.items()
        if key not in ignored and isinstance(value, int | float | np.integer | np.floating)
    )


def run_task(arguments):
    task, config, validation_config, force_recompute = arguments
    benchmark = _benchmark_record(task, validation_config)
    initial_params = np.asarray(benchmark["student_params"], dtype=float)
    split = interlaced_grid(validation_config.n_per_split)
    teacher_params, teacher = _teacher_differentials(benchmark, split)
    gauge_scale = qru_gauge_action(teacher_params, split.train).horizontal

    optimization_id = optimization_fingerprint(config, validation_config)
    cached_candidates: dict[float, dict[str, object]] = {}
    checkpoint_path = regularization_checkpoint(task)
    if checkpoint_path.is_file() and not force_recompute:
        try:
            cached_record = read_json(checkpoint_path)
        except (OSError, ValueError):
            cached_record = {}
        if cached_record.get("optimization_fingerprint") == optimization_id:
            cached_candidates = {
                float(candidate["gauge_lambda"]): candidate
                for candidate in cached_record.get("candidates", [])
                if "params" in candidate
            }

    optimized: list[dict[str, object]] = []
    optimization_keys = (
        "task",
        "gauge_lambda",
        "gauge_scale",
        "params",
        "nfev",
        "njev",
        "optimality",
        "success",
        "status",
        "message",
    )
    for gauge_lambda in config.lambdas:
        cached = cached_candidates.get(float(gauge_lambda))
        if cached is not None:
            optimized.append({key: cached[key] for key in optimization_keys})
            continue
        fit = refine_state_teacher_with_gauge(
            initial_params=initial_params,
            train_x=split.train,
            validation_x=split.validation,
            teacher_train=teacher["train"].bloch,
            teacher_validation=teacher["validation"].bloch,
            gauge_lambda=gauge_lambda,
            gauge_scale=gauge_scale,
            max_nfev=config.max_nfev,
        )
        optimized.append(
            {
                "task": task,
                "gauge_lambda": float(gauge_lambda),
                "gauge_scale": float(gauge_scale),
                "params": fit.params.tolist(),
                "nfev": fit.nfev,
                "njev": fit.njev if fit.njev is not None else -1,
                "optimality": fit.optimality,
                "success": fit.success,
                "status": fit.status,
                "message": fit.message,
            }
        )

    control_row = next(row for row in optimized if float(row["gauge_lambda"]) == 0.0)
    control_row["accepted"] = bool(
        bool(control_row["success"])
        or float(control_row["optimality"]) <= config.optimality_tolerance
    )
    if not bool(control_row["accepted"]):
        raise RuntimeError(
            f"matched lambda=0 control is not stationary enough for task {task}: "
            f"optimality={control_row['optimality']}"
        )
    control_params = np.asarray(control_row["params"], dtype=float)
    control = {
        name: qru_state_differentials(control_params, xs) for name, xs in _split_items(split)
    }

    initial_metrics = _evaluate_splits(initial_params, split, teacher, control)
    candidates: list[dict[str, object]] = []
    for row in optimized:
        candidate = dict(row)
        candidate.update(
            _evaluate_splits(np.asarray(row["params"], dtype=float), split, teacher, control)
        )
        candidates.append(candidate)

    control = next(row for row in candidates if float(row["gauge_lambda"]) == 0.0)
    for candidate in candidates:
        candidate["validation_infidelity_delta"] = float(
            candidate["validation_infidelity"]
        ) - float(control["validation_infidelity"])
        candidate["test_infidelity_delta"] = float(candidate["test_infidelity"]) - float(
            control["test_infidelity"]
        )
        candidate["validation_vertical_retained"] = float(
            candidate["validation_vertical_action"]
        ) / max(float(control["validation_vertical_action"]), 1e-15)
        candidate["test_vertical_retained"] = float(candidate["test_vertical_action"]) / max(
            float(control["test_vertical_action"]), 1e-15
        )
        candidate["accepted"] = bool(
            bool(candidate["success"])
            or float(candidate["optimality"]) <= config.optimality_tolerance
        )
        candidate["feasible"] = bool(
            bool(candidate["accepted"])
            and _candidate_is_finite(candidate)
            and float(candidate["validation_infidelity_delta"])
            <= config.validation_infidelity_budget + 1e-15
            and float(candidate["validation_control_velocity_distortion"])
            <= config.validation_velocity_distortion_budget + 1e-15
        )

    feasible = [candidate for candidate in candidates if bool(candidate["feasible"])]
    if not feasible:
        raise RuntimeError(f"no feasible regularization candidate for task {task}")
    selected = min(
        feasible,
        key=lambda row: (
            float(row["validation_vertical_action"]),
            float(row["validation_control_velocity_distortion"]),
            float(row["validation_infidelity"]),
            float(row["gauge_lambda"]),
        ),
    )
    return task, {
        "protocol_version": PROTOCOL_VERSION,
        "fingerprint": result_fingerprint(config, validation_config),
        "implementation_digest": implementation_fingerprint(),
        "optimization_fingerprint": optimization_id,
        "task": task,
        "control_lambda": 0.0,
        "selected_lambda": float(selected["gauge_lambda"]),
        "validation_infidelity_budget": config.validation_infidelity_budget,
        "validation_velocity_distortion_budget": (config.validation_velocity_distortion_budget),
        "initial_metrics": initial_metrics,
        "candidates": candidates,
    }
