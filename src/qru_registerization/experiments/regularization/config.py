from __future__ import annotations

from dataclasses import asdict, dataclass

from ...validation.protocol import ValidationConfig, config_fingerprint
from ..benchmark import benchmark_fingerprint
from ..runtime import fingerprint, implementation_digest

PROTOCOL_VERSION = 3
OPTIMIZATION_VERSION = 1
SPLIT_NAMES = ("train", "validation", "test")


@dataclass(frozen=True)
class RegularizationConfig:
    """Matched-compute protocol for vertical-action regularization."""

    lambdas: tuple[float, ...] = (0.0, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0)
    max_nfev: int = 120
    optimality_tolerance: float = 2e-4
    validation_infidelity_budget: float = 1e-4
    validation_velocity_distortion_budget: float = 1e-2
    diagnostic_points: int = 1201


def implementation_fingerprint() -> str:
    return implementation_digest(
        "experiments/runtime.py",
        "qru.py",
        "readout_geometry.py",
        "gauge_regularization.py",
        "training.py",
        "experiments/regularization/config.py",
        "experiments/regularization/task.py",
        "experiments/regularization/summary.py",
        "experiments/regularization/__init__.py",
    )


def result_fingerprint(
    config: RegularizationConfig,
    validation_config: ValidationConfig,
) -> str:
    return fingerprint(
        {
            "protocol_version": PROTOCOL_VERSION,
            "regularization": asdict(config),
            "trained_config": config_fingerprint(validation_config),
            "benchmark_fingerprint": benchmark_fingerprint(validation_config),
            "implementation_digest": implementation_fingerprint(),
        }
    )


def optimization_fingerprint(
    config: RegularizationConfig,
    validation_config: ValidationConfig,
) -> str:
    """Fingerprint the expensive candidate-optimization contract."""
    return fingerprint(
        {
            "optimization_version": OPTIMIZATION_VERSION,
            "max_nfev": config.max_nfev,
            "trained_config": config_fingerprint(validation_config),
            "benchmark_fingerprint": benchmark_fingerprint(validation_config),
            "implementation_digest": implementation_fingerprint(),
        }
    )


def validate(config: RegularizationConfig, workers: int) -> None:
    if workers <= 0:
        raise ValueError("workers must be positive")
    if 0.0 not in config.lambdas or any(value < 0.0 for value in config.lambdas):
        raise ValueError("lambdas must contain zero and be non-negative")
    if config.max_nfev <= 0:
        raise ValueError("max_nfev must be positive")
    if config.optimality_tolerance <= 0.0:
        raise ValueError("optimality_tolerance must be positive")
    if config.validation_infidelity_budget < 0.0:
        raise ValueError("validation_infidelity_budget must be non-negative")
    if config.validation_velocity_distortion_budget < 0.0:
        raise ValueError("validation_velocity_distortion_budget must be non-negative")
