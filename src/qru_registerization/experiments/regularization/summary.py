from __future__ import annotations

from dataclasses import asdict

import numpy as np

from ...gauge_regularization import (
    horizontalize_qru_lift,
    normalized_trapezoid_weights,
)
from ...qru import evaluate_trajectory
from ...readout_geometry import lift_velocity
from ...training import bootstrap_mean_interval
from ...validation.protocol import ValidationConfig, config_fingerprint
from ..runtime import REPRESENTATIVE_JSON, read_json
from .config import (
    PROTOCOL_VERSION,
    RegularizationConfig,
    implementation_fingerprint,
    optimization_fingerprint,
    result_fingerprint,
)


def flatten_candidate(record: dict[str, object], candidate: dict[str, object]):
    return {key: value for key, value in candidate.items() if key not in {"params", "message"}} | {
        "selected": float(candidate["gauge_lambda"]) == float(record["selected_lambda"])
    }


def selected_row(record: dict[str, object]) -> dict[str, object]:
    """Summarize the matched control and validation-selected candidate."""
    candidates = record["candidates"]
    control = next(row for row in candidates if float(row["gauge_lambda"]) == 0.0)
    selected = next(
        row for row in candidates if float(row["gauge_lambda"]) == float(record["selected_lambda"])
    )
    initial = record["initial_metrics"]

    def value(row: dict[str, object], split: str, metric: str) -> float:
        return float(row[f"{split}_{metric}"])

    control_test_vertical = max(value(control, "test", "vertical_action"), 1e-15)
    control_test_raw = max(value(control, "test", "raw_action"), 1e-15)
    control_test_horizontal = max(value(control, "test", "horizontal_action"), 1e-15)
    initial_test_vertical = max(float(initial["test_vertical_action"]), 1e-15)
    return {
        "task": int(record["task"]),
        "selected_lambda": float(record["selected_lambda"]),
        "selected_success": bool(selected["success"]),
        "selected_accepted": bool(selected["accepted"]),
        "selected_nfev": int(selected["nfev"]),
        "selected_optimality": float(selected["optimality"]),
        "validation_infidelity_delta": float(selected["validation_infidelity_delta"]),
        "selected_validation_control_velocity_distortion": value(
            selected, "validation", "control_velocity_distortion"
        ),
        "control_test_infidelity": value(control, "test", "infidelity"),
        "selected_test_infidelity": value(selected, "test", "infidelity"),
        "test_infidelity_delta": value(selected, "test", "infidelity")
        - value(control, "test", "infidelity"),
        "control_test_vertical_action": control_test_vertical,
        "selected_test_vertical_action": value(selected, "test", "vertical_action"),
        "test_vertical_retained": value(selected, "test", "vertical_action")
        / control_test_vertical,
        "test_raw_retained": value(selected, "test", "raw_action") / control_test_raw,
        "test_horizontal_ratio": value(selected, "test", "horizontal_action")
        / control_test_horizontal,
        "selected_test_control_velocity_distortion": value(
            selected, "test", "control_velocity_distortion"
        ),
        "selected_test_control_state_infidelity": value(
            selected, "test", "control_state_infidelity"
        ),
        "test_initial_to_control_vertical_reduction": 1.0
        - control_test_vertical / initial_test_vertical,
        "test_initial_to_control_infidelity_delta": value(control, "test", "infidelity")
        - float(initial["test_infidelity"]),
        "control_test_waste_fraction": value(control, "test", "waste_fraction"),
        "selected_test_waste_fraction": value(selected, "test", "waste_fraction"),
    }


def horizontal_diagnostic(config: RegularizationConfig) -> dict[str, float | int]:
    representative = read_json(REPRESENTATIVE_JSON)
    params = np.asarray(representative["student_params"], dtype=float)
    xs = np.linspace(-np.pi, np.pi, config.diagnostic_points)
    original = evaluate_trajectory(params, xs)
    horizontal, phase, action = horizontalize_qru_lift(params, xs)
    velocity = lift_velocity(horizontal, xs)
    weights = normalized_trapezoid_weights(xs)
    horizontal_vertical = float(weights @ velocity.vertical_density)
    horizontal_raw = float(weights @ velocity.raw_density)
    overlaps = np.einsum("ni,ni->n", np.conj(original.states), horizontal[:, :, 0])
    ray_error = float(np.max(1.0 - np.abs(overlaps) ** 2))
    return {
        "representative_task": int(representative["task"]),
        "original_vertical_action": action.vertical,
        "original_horizontal_action": action.horizontal,
        "original_waste_fraction": action.waste_fraction,
        "horizontalized_vertical_action": horizontal_vertical,
        "horizontalized_raw_action": horizontal_raw,
        "horizontalized_phase_span": float(np.ptp(phase)),
        "maximum_ray_infidelity": max(ray_error, 0.0),
    }


def _interval(values: list[float], seed: int) -> dict[str, float]:
    mean, low, high = bootstrap_mean_interval(np.asarray(values), seed=seed)
    return {
        "mean": mean,
        "bca95_lower": low,
        "bca95_upper": high,
        "median": float(np.median(values)),
    }


def build_summary(
    records: list[dict[str, object]],
    selected_rows: list[dict[str, object]],
    config: RegularizationConfig,
    validation_config: ValidationConfig,
) -> dict[str, object]:
    selected_vertical_reduction = [
        1.0 - float(row["test_vertical_retained"]) for row in selected_rows
    ]
    selected_raw_reduction = [1.0 - float(row["test_raw_retained"]) for row in selected_rows]
    selected_infidelity_delta = [float(row["test_infidelity_delta"]) for row in selected_rows]
    selected_velocity_distortion = [
        float(row["selected_test_control_velocity_distortion"]) for row in selected_rows
    ]
    selected_control_infidelity = [
        float(row["selected_test_control_state_infidelity"]) for row in selected_rows
    ]
    selected_horizontal_change = [
        float(row["test_horizontal_ratio"]) - 1.0 for row in selected_rows
    ]
    control_vertical_reduction = [
        float(row["test_initial_to_control_vertical_reduction"]) for row in selected_rows
    ]
    control_infidelity_delta = [
        float(row["test_initial_to_control_infidelity_delta"]) for row in selected_rows
    ]
    candidate_rows = [candidate for record in records for candidate in record["candidates"]]

    return {
        "protocol_version": PROTOCOL_VERSION,
        "fingerprint": result_fingerprint(config, validation_config),
        "implementation_digest": implementation_fingerprint(),
        "optimization_fingerprint": optimization_fingerprint(config, validation_config),
        "configuration": asdict(config),
        "trained_config_fingerprint": config_fingerprint(validation_config),
        "n_tasks": len(records),
        "matched_compute_control": {
            "lambda": 0.0,
            "same_initialization": True,
            "same_max_nfev": True,
            "test_initial_to_control_vertical_reduction": _interval(
                control_vertical_reduction, 8301
            ),
            "test_initial_to_control_infidelity_delta": _interval(control_infidelity_delta, 8302),
        },
        "candidate_success_counts": {
            str(value): int(
                sum(
                    float(row["gauge_lambda"]) == value and bool(row["success"])
                    for row in candidate_rows
                )
            )
            for value in config.lambdas
        },
        "candidate_accepted_counts": {
            str(value): int(
                sum(
                    float(row["gauge_lambda"]) == value and bool(row["accepted"])
                    for row in candidate_rows
                )
            )
            for value in config.lambdas
        },
        "candidate_feasible_counts": {
            str(value): int(
                sum(
                    float(row["gauge_lambda"]) == value and bool(row["feasible"])
                    for row in candidate_rows
                )
            )
            for value in config.lambdas
        },
        "selected_lambda_counts": {
            str(value): int(sum(float(row["selected_lambda"]) == value for row in selected_rows))
            for value in config.lambdas
        },
        "selected_all_accepted": bool(all(bool(row["selected_accepted"]) for row in selected_rows)),
        "selected_solver_success_fraction": float(
            np.mean([bool(row["selected_success"]) for row in selected_rows])
        ),
        "selected_maximum_optimality": float(
            max(float(row["selected_optimality"]) for row in selected_rows)
        ),
        "selected_validation_constraints": {
            "maximum_infidelity_delta": float(
                max(float(row["validation_infidelity_delta"]) for row in selected_rows)
            ),
            "maximum_velocity_distortion": float(
                max(
                    float(row["selected_validation_control_velocity_distortion"])
                    for row in selected_rows
                )
            ),
        },
        "selected_test_vertical_reduction": _interval(selected_vertical_reduction, 8401),
        "selected_test_raw_action_reduction": _interval(selected_raw_reduction, 8402),
        "selected_test_infidelity_delta": _interval(selected_infidelity_delta, 8403),
        "selected_test_control_state_infidelity": _interval(selected_control_infidelity, 8404),
        "selected_test_projective_velocity_distortion": _interval(
            selected_velocity_distortion, 8405
        ),
        "selected_test_horizontal_action_relative_change": _interval(
            selected_horizontal_change, 8406
        ),
        "selected_test_vertical_retained_median": float(
            np.median([float(row["test_vertical_retained"]) for row in selected_rows])
        ),
        "selected_test_waste_fraction": {
            "control_median": float(
                np.median([float(row["control_test_waste_fraction"]) for row in selected_rows])
            ),
            "selected_median": float(
                np.median([float(row["selected_test_waste_fraction"]) for row in selected_rows])
            ),
        },
        "horizontal_lift": horizontal_diagnostic(config),
    }


def compact_candidate(row: dict[str, object]) -> dict[str, object]:
    """Keep only fields needed to audit selection and redraw the figure."""
    keys = (
        "task",
        "gauge_lambda",
        "nfev",
        "optimality",
        "accepted",
        "feasible",
        "test_infidelity_delta",
        "test_vertical_retained",
    )
    return {key: row[key] for key in keys}


def compact_selected(row: dict[str, object]) -> dict[str, object]:
    """Keep the selected held-out trade-off and validation diagnostics."""
    keys = (
        "task",
        "selected_lambda",
        "selected_accepted",
        "selected_nfev",
        "selected_optimality",
        "control_test_infidelity",
        "selected_test_infidelity",
        "test_infidelity_delta",
        "control_test_vertical_action",
        "selected_test_vertical_action",
        "test_vertical_retained",
        "selected_test_control_velocity_distortion",
    )
    return {key: row[key] for key in keys}
