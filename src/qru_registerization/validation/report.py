from __future__ import annotations

from dataclasses import asdict

import numpy as np

from .protocol import (
    METHODS,
    PROTOCOL_VERSION,
    THRESHOLDED_METHODS,
    ValidationConfig,
    config_fingerprint,
)


def calibrate_threshold(
    records: list[dict[str, object]],
    method: str,
    config: ValidationConfig,
) -> dict[str, float]:
    gammas = np.asarray([float(row[f"{method}_gamma"]) for row in records])
    drifts = np.asarray([float(row[f"{method}_validation_drift_deg"]) for row in records])
    candidates = np.unique(np.concatenate(([0.0], np.linspace(0.025, 0.5, 20), gammas)))
    eligible = []
    for threshold in candidates:
        accepted = gammas >= threshold
        coverage = float(np.mean(accepted))
        if np.sum(accepted) < 2 or coverage < config.minimum_identified_coverage:
            continue
        eligible.append(
            (
                float(threshold),
                coverage,
                float(np.median(drifts[accepted])),
                float(np.quantile(drifts[accepted], 0.90)),
            )
        )
    if not eligible:
        chosen = (0.0, 1.0, float(np.median(drifts)), float(np.quantile(drifts, 0.90)))
    else:
        stable = [row for row in eligible if row[3] <= config.validation_target_q90_deg]
        chosen = (
            min(stable, key=lambda row: row[0])
            if stable
            else min(eligible, key=lambda row: (row[3], -row[1], row[0]))
        )
    return dict(
        zip(
            ("threshold", "coverage", "median_drift_deg", "q90_drift_deg"),
            chosen,
            strict=True,
        )
    )


def apply_thresholds(
    records: list[dict[str, object]],
    thresholds: dict[str, dict[str, float]],
) -> None:
    for record in records:
        record["fixed_z_identified"] = True
        record["best_pauli_identified"] = True
        for method in THRESHOLDED_METHODS:
            identified = float(record[f"{method}_gamma"]) >= thresholds[method]["threshold"]
            record[f"{method}_identified"] = identified
            if not identified:
                for suffix in (
                    "test_energy",
                    "test_efficiency",
                    "test_readout_mse",
                    "test_readout_nrmse",
                ):
                    record[f"{method}_{suffix}"] = float("nan")


def representative_index(records: list[dict[str, object]]) -> int:
    accepted = [i for i, row in enumerate(records) if bool(row["quotient_identified"])]
    if not accepted:
        raise RuntimeError("no identifiable trained quotient readout")
    losses = np.asarray([float(records[i]["validation_state_loss"]) for i in accepted])
    drifts = np.asarray([float(records[i]["quotient_validation_drift_deg"]) for i in accepted])
    med_loss, med_drift = float(np.median(losses)), float(np.median(drifts))
    loss_scale = float(np.median(np.abs(losses - med_loss))) + 1e-12
    drift_scale = float(np.median(np.abs(drifts - med_drift))) + 1e-12
    scores = np.abs(losses - med_loss) / loss_scale + np.abs(drifts - med_drift) / drift_scale
    return accepted[int(np.argmin(scores))]


def method_summary(records: list[dict[str, object]]) -> dict[str, object]:
    summary = {}
    for method in METHODS:
        identified = np.asarray([bool(row[f"{method}_identified"]) for row in records])
        efficiency = np.asarray([float(row[f"{method}_test_efficiency"]) for row in records])
        error = np.asarray([float(row[f"{method}_test_readout_mse"]) for row in records])
        nrmse = np.asarray([float(row[f"{method}_test_readout_nrmse"]) for row in records])
        summary[method] = {
            "identified_fraction": float(np.mean(identified)),
            "median_test_efficiency": float(np.nanmedian(efficiency)),
            "mean_test_efficiency": float(np.nanmean(efficiency)),
            "median_test_readout_mse": float(np.nanmedian(error)),
            "mean_test_readout_mse": float(np.nanmean(error)),
            "median_test_readout_nrmse": float(np.nanmedian(nrmse)),
        }
    return summary


def flat_metrics(record: dict[str, object]) -> dict[str, object]:
    nested = {
        "student_params",
        "teacher_params",
        "quotient_axis",
        "raw_lift_axis",
        "raw_lift_gauged_axis",
        "best_pauli_axis",
        "quotient_eigenvalues",
        "raw_lift_eigenvalues",
        "raw_lift_gauged_eigenvalues",
        "candidate_fits",
    }
    return {key: value for key, value in record.items() if key not in nested}


def build_summary(
    records: list[dict[str, object]],
    config: ValidationConfig,
    thresholds: dict[str, dict[str, float]],
    representative_task: int,
    candidates_count: int,
) -> dict[str, object]:
    losses = np.asarray([float(row["test_state_loss"]) for row in records])
    infidelities = np.asarray([float(row["test_infidelity"]) for row in records])
    nfev = np.asarray([int(row["nfev"]) for row in records])
    return {
        "protocol_version": PROTOCOL_VERSION,
        "config_fingerprint": config_fingerprint(config),
        "configuration": asdict(config),
        "thresholds": thresholds,
        "methods": method_summary(records),
        "median_test_state_loss": float(np.median(losses)),
        "median_test_infidelity": float(np.median(infidelities)),
        "state_fit": {
            "test_loss_q50": float(np.quantile(losses, 0.50)),
            "test_loss_q90": float(np.quantile(losses, 0.90)),
            "test_loss_maximum": float(np.max(losses)),
            "test_infidelity_q50": float(np.quantile(infidelities, 0.50)),
            "formal_success_fraction": float(np.mean([bool(row["success"]) for row in records])),
            "evaluation_budget_fraction": float(np.mean(nfev >= config.max_nfev)),
        },
        "median_test_minus_validation_state_loss": float(
            np.median([float(row["test_minus_validation_state_loss"]) for row in records])
        ),
        "selected_depth_counts": {
            str(depth): int(sum(int(row["selected_depth"]) == depth for row in records))
            for depth in config.candidate_depths
        },
        "gauge_stress": {
            "maximum_state_equivalence_error": float(
                max(float(row["gauge_state_equivalence_error"]) for row in records)
            ),
            "maximum_quotient_axis_drift_deg": float(
                max(float(row["quotient_gauge_axis_drift_deg"]) for row in records)
            ),
            "median_raw_axis_drift_deg": float(
                np.median([float(row["raw_gauge_axis_drift_deg"]) for row in records])
            ),
        },
        "representative_task": representative_task,
        "candidate_fit_count": candidates_count,
    }
