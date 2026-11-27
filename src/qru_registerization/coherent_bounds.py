from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .encoding import decode_signed, encode_signed
from .fixed_point import max_quantization_error_bound


def phase_taper_amplitudes(phase_bits: int, taper: str = "tophat") -> np.ndarray:
    """Return normalized ancilla amplitudes for coherent phase estimation."""

    if phase_bits <= 0:
        raise ValueError("phase_bits must be positive")
    size = 2**phase_bits
    if taper == "tophat":
        amplitudes = np.ones(size, dtype=float)
    elif taper == "sine":
        amplitudes = np.sin(np.pi * np.arange(size, dtype=float) / size)
    else:
        raise ValueError("taper must be 'tophat' or 'sine'")
    norm = float(np.linalg.norm(amplitudes))
    if norm == 0.0:
        raise RuntimeError("phase taper has zero norm")
    return amplitudes / norm


def analytic_qae_phase_distribution(
    probability: float,
    phase_bits: int,
    *,
    taper: str = "tophat",
) -> dict[int, float]:
    """Return the tapered finite-QPE QAE distribution for ``p=sin^2(theta)``."""

    if phase_bits <= 0:
        raise ValueError("phase_bits must be positive")
    if not np.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise ValueError("probability must lie in [0, 1]")
    size = 2**phase_bits
    phase = float(np.arcsin(np.sqrt(probability)) / np.pi)
    amplitudes = phase_taper_amplitudes(phase_bits, taper)
    times = np.arange(size, dtype=float)

    def kernel(eigenphase: float) -> np.ndarray:
        modulated = amplitudes * np.exp(2.0j * np.pi * eigenphase * times)
        fourier = np.fft.fft(modulated) / np.sqrt(size)
        return np.abs(fourier) ** 2

    probabilities = 0.5 * (kernel(phase) + kernel((1.0 - phase) % 1.0))
    probabilities /= np.sum(probabilities)
    return {index: float(probabilities[index]) for index in range(size)}


def phase_index_to_signed_code(
    index: int,
    phase_bits: int,
    magnitude_bits: int,
) -> tuple[int, np.ndarray, float]:
    r"""Map phase bin ``y`` to signed fixed point for ``-cos(2 pi y/2^m)``."""

    if min(phase_bits, magnitude_bits) <= 0:
        raise ValueError("register sizes must be positive")
    if not 0 <= index < 2**phase_bits:
        raise ValueError("phase index outside the register range")
    signed_value = float(-np.cos(2.0 * np.pi * index / (2**phase_bits)))
    sign, word = encode_signed(signed_value, magnitude_bits)
    return int(sign), np.asarray(word, dtype=int), decode_signed(sign, word)


@dataclass(frozen=True)
class CoherentControlTailBound:
    probability: float
    phase_bits: int
    magnitude_bits: int
    gamma: float
    operator_norm: float
    probability_tolerance: float
    tail_weight: float
    quantization_bound: float
    theorem_bound: float
    rms_branch_operator_error: float
    good_index_count: int
    taper: str

    def __post_init__(self) -> None:
        if not 0.0 <= self.probability <= 1.0:
            raise ValueError("probability must lie in [0, 1]")
        if min(self.phase_bits, self.magnitude_bits) <= 0:
            raise ValueError("register sizes must be positive")
        if self.operator_norm < 0.0 or not np.isfinite(self.operator_norm):
            raise ValueError("operator_norm must be finite and non-negative")
        if self.probability_tolerance < 0.0 or not np.isfinite(self.probability_tolerance):
            raise ValueError("probability_tolerance must be finite and non-negative")
        if not 0.0 <= self.tail_weight <= 1.0 + 1e-12:
            raise ValueError("tail_weight must lie in [0, 1]")

    @property
    def passed(self) -> bool:
        return self.rms_branch_operator_error <= self.theorem_bound + 1e-12

    def to_dict(self) -> dict[str, float | int | str | bool]:
        return {
            "probability": self.probability,
            "phase_bits": self.phase_bits,
            "magnitude_bits": self.magnitude_bits,
            "gamma": self.gamma,
            "operator_norm": self.operator_norm,
            "probability_tolerance": self.probability_tolerance,
            "tail_weight": self.tail_weight,
            "quantization_bound": self.quantization_bound,
            "theorem_bound": self.theorem_bound,
            "rms_branch_operator_error": self.rms_branch_operator_error,
            "good_index_count": self.good_index_count,
            "taper": self.taper,
            "passed": self.passed,
        }


def coherent_control_tail_bound(
    probability: float,
    phase_bits: int,
    magnitude_bits: int,
    gamma: float,
    *,
    probability_tolerance: float,
    operator_norm: float = 1.0,
    taper: str = "sine",
) -> CoherentControlTailBound:
    """Certify coherent signed Pauli control with an explicit bad-subspace tail."""

    if not np.isfinite(gamma):
        raise ValueError("gamma must be finite")
    distribution = analytic_qae_phase_distribution(probability, phase_bits, taper=taper)
    exact_signed = 2.0 * float(probability) - 1.0
    quantization = max_quantization_error_bound(magnitude_bits)
    tail = 0.0
    rms_squared = 0.0
    good_count = 0
    for index, weight in distribution.items():
        phase_probability = float(np.sin(np.pi * index / (2**phase_bits)) ** 2)
        _, _, decoded_signed = phase_index_to_signed_code(index, phase_bits, magnitude_bits)
        probability_error = abs(phase_probability - probability)
        if probability_error <= probability_tolerance + 1e-15:
            good_count += 1
        else:
            tail += weight
        signed_error = decoded_signed - exact_signed
        branch_error = 2.0 * abs(np.sin(0.5 * float(gamma) * float(operator_norm) * signed_error))
        rms_squared += weight * branch_error**2
    theorem = abs(float(gamma)) * float(operator_norm) * (
        2.0 * float(probability_tolerance) + quantization
    ) + 2.0 * np.sqrt(max(tail, 0.0))
    return CoherentControlTailBound(
        probability=float(probability),
        phase_bits=int(phase_bits),
        magnitude_bits=int(magnitude_bits),
        gamma=float(gamma),
        operator_norm=float(operator_norm),
        probability_tolerance=float(probability_tolerance),
        tail_weight=float(tail),
        quantization_bound=float(quantization),
        theorem_bound=float(theorem),
        rms_branch_operator_error=float(np.sqrt(rms_squared)),
        good_index_count=good_count,
        taper=taper,
    )


def optimize_coherent_control_tail_bound(
    probability: float,
    phase_bits: int,
    magnitude_bits: int,
    gamma: float,
    *,
    operator_norm: float = 1.0,
    taper: str = "sine",
) -> CoherentControlTailBound:
    """Choose the finite threshold minimizing the certified tail bound."""

    errors = sorted(
        {
            abs(float(np.sin(np.pi * index / (2**phase_bits)) ** 2) - probability)
            for index in range(2**phase_bits)
        }
    )
    bounds = [
        coherent_control_tail_bound(
            probability,
            phase_bits,
            magnitude_bits,
            gamma,
            probability_tolerance=tolerance,
            operator_norm=operator_norm,
            taper=taper,
        )
        for tolerance in (0.0, *errors)
    ]
    return min(bounds, key=lambda item: (item.theorem_bound, item.probability_tolerance))
