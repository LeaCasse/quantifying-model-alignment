from __future__ import annotations

from dataclasses import asdict, dataclass

from ..runtime import fingerprint, implementation_digest

PROTOCOL_VERSION = 2


@dataclass(frozen=True)
class AblationConfig:
    n_tasks: int = 12
    depth: int = 4
    n_per_split: int = 61
    restarts: int = 3
    max_nfev: int = 320
    target_bandwidth: int = 4
    target_peak: float = 0.85
    gamma: float = 0.8
    geometry_depth: int = 5
    geometry_points: int = 241
    gauge_amplitudes: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
    gauge_profiles: tuple[str, ...] = ("smooth_random", "adversarial")
    interface_phase_bits: tuple[int, ...] = (2, 3, 4, 5, 6, 7)
    coherent_tapers: tuple[str, ...] = ("tophat", "sine")
    success_probability: float = 0.80


def validate(config: AblationConfig, workers: int) -> None:
    if workers <= 0:
        raise ValueError("workers must be positive")
    positive = (
        config.n_tasks,
        config.depth,
        config.n_per_split,
        config.restarts,
        config.max_nfev,
        config.target_bandwidth,
        config.geometry_depth,
        config.geometry_points,
    )
    if min(positive) <= 0:
        raise ValueError("positive configuration values are required")
    if config.target_bandwidth > config.depth:
        raise ValueError("target bandwidth cannot exceed the QRU depth")
    if not 0.0 < config.target_peak < 1.0:
        raise ValueError("target_peak must lie in (0, 1)")
    if not 0.5 < config.success_probability < 1.0:
        raise ValueError("success_probability must lie in (0.5, 1)")
    if set(config.gauge_profiles) != {"smooth_random", "adversarial"}:
        raise ValueError("gauge_profiles must contain smooth_random and adversarial")
    if set(config.coherent_tapers) != {"tophat", "sine"}:
        raise ValueError("coherent_tapers must contain tophat and sine")


def implementation_fingerprint() -> str:
    return implementation_digest(
        "experiments/runtime.py",
        "encoding.py",
        "feature_models.py",
        "interface.py",
        "qru.py",
        "quaternion_geometry.py",
        "readout_geometry.py",
        "training.py",
        "experiments/resources.py",
        "experiments/ablation/config.py",
        "experiments/ablation/feature.py",
        "experiments/ablation/geometry.py",
        "experiments/ablation/coherence.py",
        "experiments/ablation/summary.py",
        "experiments/ablation/__init__.py",
    )


def experiment_fingerprint(config: AblationConfig) -> str:
    return fingerprint(
        {
            "protocol_version": PROTOCOL_VERSION,
            "configuration": asdict(config),
            "implementation_digest": implementation_fingerprint(),
            "scientific_scope": (
                "matched fixed-generator uploads; quaternion fibre quotient; "
                "query-matched coherent QAE versus sampling"
            ),
        }
    )
