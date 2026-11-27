from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from ...validation.protocol import ValidationConfig, config_fingerprint
from ..resources import DEFAULT_GAMMA, DEFAULT_PRECISIONS, resource_fingerprint
from ..runtime import (
    REGULARIZATION_SELECTED_CSV,
    REGULARIZATION_SUMMARY_JSON,
    fingerprint,
    implementation_digest,
    read_csv,
    read_json,
)

PROTOCOL_VERSION = 1


@dataclass(frozen=True)
class RegisterConfig:
    precisions: tuple[tuple[int, int], ...] = DEFAULT_PRECISIONS
    gamma: float = DEFAULT_GAMMA
    max_nfev: int = 120


def implementation_fingerprint() -> str:
    return implementation_digest(
        "experiments/runtime.py",
        "encoding.py",
        "interface.py",
        "qru.py",
        "readout_geometry.py",
        "gauge_regularization.py",
        "training.py",
        "experiments/resources.py",
        "experiments/register/config.py",
        "experiments/register/evaluation.py",
        "experiments/register/summary.py",
        "experiments/register/__init__.py",
    )


def experiment_fingerprint(
    config: RegisterConfig,
    validation_config: ValidationConfig,
) -> str:
    regularization = read_json(REGULARIZATION_SUMMARY_JSON)
    return fingerprint(
        {
            "protocol_version": PROTOCOL_VERSION,
            "configuration": asdict(config),
            "validation_fingerprint": config_fingerprint(validation_config),
            "regularization_fingerprint": regularization.get("fingerprint"),
            "resource_fingerprint": resource_fingerprint(config.precisions, gamma=config.gamma),
            "implementation_digest": implementation_fingerprint(),
        }
    )


def validate(config: RegisterConfig, workers: int) -> None:
    if workers <= 0:
        raise ValueError("workers must be positive")
    if config.max_nfev <= 0:
        raise ValueError("max_nfev must be positive")
    if not np.isfinite(config.gamma):
        raise ValueError("gamma must be finite")
    if not config.precisions:
        raise ValueError("at least one precision is required")
    for phase_bits, magnitude_bits in config.precisions:
        if phase_bits <= 0 or magnitude_bits <= 0:
            raise ValueError("precision bits must be positive")


def selected_lambdas(validation_config: ValidationConfig) -> dict[int, float]:
    summary = read_json(REGULARIZATION_SUMMARY_JSON)
    if summary.get("trained_config_fingerprint") != config_fingerprint(validation_config):
        raise RuntimeError("regularization outputs do not match the validation protocol")
    rows = read_csv(REGULARIZATION_SELECTED_CSV)
    values = {int(float(row["task"])): float(row["selected_lambda"]) for row in rows}
    if set(values) != set(range(validation_config.n_tasks)):
        raise RuntimeError("regularization selection is incomplete")
    return values
