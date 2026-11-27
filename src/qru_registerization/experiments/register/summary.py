from __future__ import annotations

from dataclasses import asdict

import numpy as np
from scipy.stats import spearmanr

from ...training import (
    bootstrap_mean_interval,
    paired_bootstrap_mean_difference,
)
from ...validation.protocol import ValidationConfig, config_fingerprint
from ..resources import resource_fingerprint
from ..runtime import (
    REGULARIZATION_SELECTED_CSV,
    REGULARIZATION_SUMMARY_JSON,
    read_csv,
    read_json,
)
from .config import (
    PROTOCOL_VERSION,
    RegisterConfig,
    implementation_fingerprint,
)


def _metric_interval(values: list[float], seed: int) -> dict[str, float]:
    mean, low, high = bootstrap_mean_interval(np.asarray(values), seed=seed)
    return {
        "mean": mean,
        "bca95_lower": low,
        "bca95_upper": high,
        "median": float(np.median(values)),
        "q25": float(np.quantile(values, 0.25)),
        "q75": float(np.quantile(values, 0.75)),
    }


def _paired_interval(first: list[float], second: list[float], seed: int) -> dict[str, float]:
    mean, low, high = paired_bootstrap_mean_difference(
        np.asarray(first), np.asarray(second), seed=seed
    )
    return {"mean": mean, "bca95_lower": low, "bca95_upper": high}


def _rows_for(
    rows: list[dict[str, object]],
    *,
    axis_type: str,
    regularization: str,
    phase_bits: int,
) -> list[dict[str, object]]:
    return sorted(
        [
            row
            for row in rows
            if row["axis_type"] == axis_type
            and row["regularization"] == regularization
            and int(row["phase_bits"]) == phase_bits
        ],
        key=lambda row: int(row["task"]),
    )


def robustness_summary(
    task_rows: list[dict[str, object]],
    resource_rows: list[dict[str, object]],
    config: RegisterConfig,
) -> dict[str, object]:
    selected = {
        int(float(row["task"])): float(row["test_vertical_retained"])
        for row in read_csv(REGULARIZATION_SELECTED_CSV)
    }
    axis_win_fraction: dict[str, object] = {}
    regularization_win_fraction: dict[str, object] = {}
    vertical_reduction_correlation: dict[str, object] = {}
    for phase_bits, magnitude_bits in config.precisions:
        key = f"{phase_bits}_{magnitude_bits}"
        axis_win_fraction[key] = {}
        for regularization in ("control", "regularized"):
            quotient = _rows_for(
                task_rows,
                axis_type="quotient",
                regularization=regularization,
                phase_bits=phase_bits,
            )
            fixed = _rows_for(
                task_rows,
                axis_type="fixed_z",
                regularization=regularization,
                phase_bits=phase_bits,
            )
            axis_win_fraction[key][regularization] = float(
                np.mean(
                    [
                        float(q["expected_teacher_abs_error"])
                        < float(z["expected_teacher_abs_error"])
                        for q, z in zip(quotient, fixed, strict=True)
                    ]
                )
            )

        regularization_win_fraction[key] = {}
        vertical_reduction_correlation[key] = {}
        for axis_type in ("quotient", "fixed_z"):
            control = _rows_for(
                task_rows,
                axis_type=axis_type,
                regularization="control",
                phase_bits=phase_bits,
            )
            regularized = _rows_for(
                task_rows,
                axis_type=axis_type,
                regularization="regularized",
                phase_bits=phase_bits,
            )
            deltas = np.asarray(
                [
                    float(reg["expected_teacher_abs_error"])
                    - float(ctrl["expected_teacher_abs_error"])
                    for ctrl, reg in zip(control, regularized, strict=True)
                ]
            )
            reductions = np.asarray([1.0 - selected[int(row["task"])] for row in control])
            correlation = spearmanr(reductions, deltas)
            regularization_win_fraction[key][axis_type] = float(np.mean(deltas < 0.0))
            vertical_reduction_correlation[key][axis_type] = {
                "spearman_rho": float(correlation.statistic),
                "two_sided_pvalue": float(correlation.pvalue),
            }

    low_phase = config.precisions[0][0]
    high_phase = config.precisions[-1][0]
    precision_win_fraction: dict[str, float] = {}
    high_precision_floor_gap: dict[str, object] = {}
    for axis_type in ("quotient", "fixed_z"):
        for regularization in ("control", "regularized"):
            variant = f"{axis_type}_{regularization}"
            low = _rows_for(
                task_rows,
                axis_type=axis_type,
                regularization=regularization,
                phase_bits=low_phase,
            )
            high = _rows_for(
                task_rows,
                axis_type=axis_type,
                regularization=regularization,
                phase_bits=high_phase,
            )
            precision_win_fraction[variant] = float(
                np.mean(
                    [
                        float(high_row["expected_teacher_abs_error"])
                        < float(low_row["expected_teacher_abs_error"])
                        for low_row, high_row in zip(low, high, strict=True)
                    ]
                )
            )
            gaps = np.asarray(
                [
                    float(row["expected_teacher_abs_error"]) - float(row["state_axis_mae"])
                    for row in high
                ]
            )
            high_precision_floor_gap[variant] = {
                "mean": float(np.mean(gaps)),
                "median": float(np.median(gaps)),
                "q25": float(np.quantile(gaps, 0.25)),
                "q75": float(np.quantile(gaps, 0.75)),
            }

    ordered_resources = sorted(resource_rows, key=lambda row: int(row["phase_bits"]))
    low_resource = ordered_resources[0]
    high_resource = ordered_resources[-1]
    resource_growth = {
        key: float(high_resource[key]) / float(low_resource[key])
        for key in (
            "anf_full_qubits",
            "grover_queries",
            "anf_full_compiled_cx",
            "anf_full_compiled_depth",
        )
    }
    return {
        "axis_win_fraction": axis_win_fraction,
        "regularization_win_fraction": regularization_win_fraction,
        "vertical_reduction_vs_register_delta": vertical_reduction_correlation,
        "low_to_high_precision_win_fraction": precision_win_fraction,
        "high_precision_gap_above_exact_axis_floor": high_precision_floor_gap,
        "resource_growth_low_to_high": resource_growth,
    }


def build_summary(
    records: list[dict[str, object]],
    task_rows: list[dict[str, object]],
    resource_rows: list[dict[str, object]],
    config: RegisterConfig,
    validation_config: ValidationConfig,
    current_fingerprint: str,
) -> dict[str, object]:
    group_metrics: dict[str, object] = {}
    axis_effects: dict[str, object] = {}
    regularization_effects: dict[str, object] = {}
    metrics = (
        "expected_teacher_abs_error",
        "coherent_infidelity",
        "register_internal_abs_error",
        "state_axis_mae",
    )
    seed = 7200
    for phase_bits, magnitude_bits in config.precisions:
        precision_key = f"{phase_bits}_{magnitude_bits}"
        group_metrics[precision_key] = {}
        for axis_type in ("quotient", "fixed_z"):
            for regularization in ("control", "regularized"):
                group = _rows_for(
                    task_rows,
                    axis_type=axis_type,
                    regularization=regularization,
                    phase_bits=phase_bits,
                )
                variant_key = f"{axis_type}_{regularization}"
                group_metrics[precision_key][variant_key] = {
                    metric: _metric_interval([float(row[metric]) for row in group], seed + index)
                    for index, metric in enumerate(metrics)
                }
                seed += len(metrics)

        axis_effects[precision_key] = {}
        for regularization in ("control", "regularized"):
            quotient = _rows_for(
                task_rows,
                axis_type="quotient",
                regularization=regularization,
                phase_bits=phase_bits,
            )
            fixed = _rows_for(
                task_rows,
                axis_type="fixed_z",
                regularization=regularization,
                phase_bits=phase_bits,
            )
            axis_effects[precision_key][regularization] = {
                "fixed_z_minus_quotient_abs_error": _paired_interval(
                    [float(row["expected_teacher_abs_error"]) for row in fixed],
                    [float(row["expected_teacher_abs_error"]) for row in quotient],
                    seed,
                ),
                "fixed_z_minus_quotient_infidelity": _paired_interval(
                    [float(row["coherent_infidelity"]) for row in fixed],
                    [float(row["coherent_infidelity"]) for row in quotient],
                    seed + 1,
                ),
            }
            seed += 2

        regularization_effects[precision_key] = {}
        for axis_type in ("quotient", "fixed_z"):
            regularized = _rows_for(
                task_rows,
                axis_type=axis_type,
                regularization="regularized",
                phase_bits=phase_bits,
            )
            control = _rows_for(
                task_rows,
                axis_type=axis_type,
                regularization="control",
                phase_bits=phase_bits,
            )
            regularization_effects[precision_key][axis_type] = {
                "regularized_minus_control_abs_error": _paired_interval(
                    [float(row["expected_teacher_abs_error"]) for row in regularized],
                    [float(row["expected_teacher_abs_error"]) for row in control],
                    seed,
                ),
                "regularized_minus_control_infidelity": _paired_interval(
                    [float(row["coherent_infidelity"]) for row in regularized],
                    [float(row["coherent_infidelity"]) for row in control],
                    seed + 1,
                ),
            }
            seed += 2

    low_phase = config.precisions[0][0]
    high_phase = config.precisions[-1][0]
    precision_effects: dict[str, object] = {}
    for axis_type in ("quotient", "fixed_z"):
        for regularization in ("control", "regularized"):
            low = _rows_for(
                task_rows,
                axis_type=axis_type,
                regularization=regularization,
                phase_bits=low_phase,
            )
            high = _rows_for(
                task_rows,
                axis_type=axis_type,
                regularization=regularization,
                phase_bits=high_phase,
            )
            precision_effects[f"{axis_type}_{regularization}"] = {
                "low_minus_high_abs_error": _paired_interval(
                    [float(row["expected_teacher_abs_error"]) for row in low],
                    [float(row["expected_teacher_abs_error"]) for row in high],
                    seed,
                ),
                "low_minus_high_infidelity": _paired_interval(
                    [float(row["coherent_infidelity"]) for row in low],
                    [float(row["coherent_infidelity"]) for row in high],
                    seed + 1,
                ),
            }
            seed += 2

    reproduction = None
    if records:
        reproduction_keys = tuple(records[0]["reproduction"])
        reproduction = {
            key: float(max(float(record["reproduction"][key]) for record in records))
            for key in reproduction_keys
        }
    regularization_summary = read_json(REGULARIZATION_SUMMARY_JSON)
    return {
        "protocol_version": PROTOCOL_VERSION,
        "fingerprint": current_fingerprint,
        "implementation_digest": implementation_fingerprint(),
        "resource_fingerprint": resource_fingerprint(config.precisions, gamma=config.gamma),
        "configuration": asdict(config),
        "validation_fingerprint": config_fingerprint(validation_config),
        "n_tasks": validation_config.n_tasks,
        "target_definition": {
            "teacher_axis": "quotient axis fitted on teacher train split",
            "candidate_axes": ("student quotient axis or fixed Z, oriented on train only"),
            "evaluation_split": "held-out interlaced test split",
        },
        "solver_success_fraction": {
            "control": float(
                regularization_summary["candidate_success_counts"]["0.0"]
                / validation_config.n_tasks
            ),
            "regularized": float(regularization_summary["selected_solver_success_fraction"]),
        },
        "protocol_acceptance": {
            "all_matched_controls_accepted": bool(
                regularization_summary["candidate_accepted_counts"]["0.0"]
                == validation_config.n_tasks
            ),
            "all_selected_regularized_accepted": bool(
                regularization_summary["selected_all_accepted"]
            ),
        },
        "maximum_reproduction_mismatch": reproduction,
        "group_metrics": group_metrics,
        "axis_effects": axis_effects,
        "regularization_effects": regularization_effects,
        "precision_effects": precision_effects,
        "robustness": robustness_summary(task_rows, resource_rows, config),
    }
