from __future__ import annotations

import numpy as np

from ...feature_models import (
    fit_fixed_generator_scalar,
    fixed_generator_readout_and_jacobian,
    functional_jacobian_diagnostics,
    observed_fourier_bandwidth,
    upload_mask,
)
from ...training import interlaced_grid
from .config import AblationConfig


def _target_coefficients(seed: int, bandwidth: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    envelope = np.linspace(0.18, 0.46, bandwidth)
    amplitudes = envelope * rng.uniform(0.80, 1.20, size=bandwidth)
    phases = rng.uniform(-np.pi, np.pi, size=bandwidth)
    return amplitudes, phases


def target_values(
    xs: np.ndarray,
    *,
    seed: int,
    bandwidth: int,
    peak: float,
) -> np.ndarray:
    grid = np.asarray(xs, dtype=float).reshape(-1)
    amplitudes, phases = _target_coefficients(seed, bandwidth)
    values = np.zeros_like(grid)
    for frequency, (amplitude, phase) in enumerate(zip(amplitudes, phases, strict=True), start=1):
        values += amplitude * np.sin(frequency * grid + phase)
    calibration = np.linspace(-np.pi, np.pi, 4096, endpoint=False)
    reference = np.zeros_like(calibration)
    for frequency, (amplitude, phase) in enumerate(zip(amplitudes, phases, strict=True), start=1):
        reference += amplitude * np.sin(frequency * calibration + phase)
    scale = peak / max(float(np.max(np.abs(reference))), 1e-12)
    return scale * values


def _spectral_error(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    bandwidth: int,
) -> tuple[float, float]:
    """Return relative coefficient error and bounded complex-vector fidelity."""
    predicted_coefficients = np.fft.rfft(prediction) / len(prediction)
    target_coefficients = np.fft.rfft(target) / len(target)
    high = slice(2, bandwidth + 1)
    predicted = predicted_coefficients[high]
    reference = target_coefficients[high]
    reference_norm = float(np.linalg.norm(reference))
    predicted_norm = float(np.linalg.norm(predicted))
    relative = float(np.linalg.norm(predicted - reference) / max(reference_norm, 1e-12))
    if predicted_norm <= 1e-14 or reference_norm <= 1e-14:
        fidelity = 0.0
    else:
        overlap = abs(np.vdot(reference, predicted))
        fidelity = float(np.clip(overlap**2 / (reference_norm**2 * predicted_norm**2), 0.0, 1.0))
    return relative, fidelity


def feature_task(task: int, config: AblationConfig) -> list[dict[str, object]]:
    grids = interlaced_grid(config.n_per_split)
    target_seed = 31000 + task
    targets = {
        "train": target_values(
            grids.train,
            seed=target_seed,
            bandwidth=config.target_bandwidth,
            peak=config.target_peak,
        ),
        "validation": target_values(
            grids.validation,
            seed=target_seed,
            bandwidth=config.target_bandwidth,
            peak=config.target_peak,
        ),
        "test": target_values(
            grids.test,
            seed=target_seed,
            bandwidth=config.target_bandwidth,
            peak=config.target_peak,
        ),
    }
    dense_x = np.linspace(-np.pi, np.pi, 512, endpoint=False)
    dense_target = target_values(
        dense_x,
        seed=target_seed,
        bandwidth=config.target_bandwidth,
        peak=config.target_peak,
    )
    rows: list[dict[str, object]] = []
    for uploads in range(1, config.depth + 1):
        best, fits = fit_fixed_generator_scalar(
            train_x=grids.train,
            validation_x=grids.validation,
            train_target=targets["train"],
            validation_target=targets["validation"],
            depth=config.depth,
            upload_count=uploads,
            restarts=config.restarts,
            seed=41000 + 101 * task + uploads,
            max_nfev=config.max_nfev,
        )
        test_prediction, _ = fixed_generator_readout_and_jacobian(
            best.params,
            grids.test,
            upload_mask(config.depth, uploads),
        )
        dense_prediction, dense_jacobian = fixed_generator_readout_and_jacobian(
            best.params,
            dense_x,
            upload_mask(config.depth, uploads),
        )
        spectral_relative_error, spectral_fidelity = _spectral_error(
            dense_prediction,
            dense_target,
            bandwidth=config.target_bandwidth,
        )
        functional = functional_jacobian_diagnostics(dense_jacobian)
        residual = test_prediction - targets["test"]
        rows.append(
            {
                "task": task,
                "uploads": uploads,
                "trainable_parameters": 3 * config.depth,
                "data_encoding_gates": uploads,
                "train_rmse": best.train_rmse,
                "validation_rmse": best.validation_rmse,
                "test_rmse": float(np.sqrt(np.mean(residual**2))),
                "test_mae": float(np.mean(np.abs(residual))),
                "high_frequency_relative_error": spectral_relative_error,
                "high_frequency_coefficient_fidelity": spectral_fidelity,
                "functional_jacobian_rank": functional["rank"],
                "functional_effective_dimension": functional["effective_dimension"],
                "observed_fourier_bandwidth": observed_fourier_bandwidth(dense_prediction),
                "direct_downstream_infidelity": float(
                    np.mean(np.sin(config.gamma * residual) ** 2)
                ),
                "selected_restart": best.restart,
                "selected_success": best.success,
                "selected_optimality": best.optimality,
                "selected_nfev": best.nfev,
                "stationary_fraction": float(
                    np.mean([fit.success or fit.optimality <= 2e-4 for fit in fits])
                ),
            }
        )
    return rows
