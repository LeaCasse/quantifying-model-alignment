from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fixed_point import (
    decode_signed_fixed_point,
    encode_signed_fixed_point,
    max_quantization_error_bound,
    quantize_signed_fixed_point,
)
from .qru import PAULIS, ry, rz, signed_coordinate

encode_signed = encode_signed_fixed_point
decode_signed = decode_signed_fixed_point
quantize_signed = quantize_signed_fixed_point
quantization_bound = max_quantization_error_bound

__all__ = [
    "RegisterizedPath",
    "basis_rotation",
    "basis_rotation_probability",
    "decode_signed",
    "directional_observable",
    "directional_projector",
    "encode_signed",
    "normalize_axis",
    "probability_to_signed",
    "projector_probability",
    "quantization_bound",
    "quantize_signed",
    "registerize_path",
    "signed_to_probability",
]


def normalize_axis(axis: np.ndarray) -> np.ndarray:
    axis = np.asarray(axis, dtype=float).reshape(3)
    if not np.all(np.isfinite(axis)):
        raise ValueError("axis must be finite")
    norm = float(np.linalg.norm(axis))
    if norm == 0.0:
        raise ValueError("axis must be non-zero")
    return axis / norm


def directional_observable(axis: np.ndarray) -> np.ndarray:
    return np.einsum("i,ijk->jk", normalize_axis(axis), PAULIS)


def directional_projector(axis: np.ndarray) -> np.ndarray:
    return 0.5 * (np.eye(2, dtype=complex) + directional_observable(axis))


def basis_rotation(axis: np.ndarray) -> np.ndarray:
    r"""Return ``B`` such that ``B^dagger Z B = axis.sigma``."""
    vx, vy, vz = normalize_axis(axis)
    theta = float(np.arccos(np.clip(vz, -1.0, 1.0)))
    phi = float(np.arctan2(vy, vx))
    return ry(-theta) @ rz(-phi)


def signed_to_probability(value: float) -> float:
    if not np.isfinite(value) or value < -1.0 - 1e-10 or value > 1.0 + 1e-10:
        raise ValueError("signed coordinate must lie in [-1, 1]")
    return float(0.5 * (1.0 + np.clip(value, -1.0, 1.0)))


def probability_to_signed(probability: float) -> float:
    if not np.isfinite(probability) or probability < -1e-10 or probability > 1.0 + 1e-10:
        raise ValueError("probability must lie in [0, 1]")
    return float(2.0 * np.clip(probability, 0.0, 1.0) - 1.0)


def projector_probability(state: np.ndarray, axis: np.ndarray) -> float:
    state = np.asarray(state, dtype=complex).reshape(2)
    norm = float(np.linalg.norm(state))
    if norm == 0.0 or not np.isfinite(norm):
        raise ValueError("state must be finite and non-zero")
    state = state / norm
    probability = np.vdot(state, directional_projector(axis) @ state).real
    return float(np.clip(probability, 0.0, 1.0))


def basis_rotation_probability(state: np.ndarray, axis: np.ndarray) -> float:
    state = np.asarray(state, dtype=complex).reshape(2)
    norm = float(np.linalg.norm(state))
    if norm == 0.0 or not np.isfinite(norm):
        raise ValueError("state must be finite and non-zero")
    rotated = basis_rotation(axis) @ (state / norm)
    return float(np.clip(abs(rotated[0]) ** 2, 0.0, 1.0))


@dataclass(frozen=True)
class RegisterizedPath:
    axis: np.ndarray
    signed: np.ndarray
    probabilities: np.ndarray
    quantized: np.ndarray


def registerize_path(
    states: np.ndarray,
    bloch_path: np.ndarray,
    axis: np.ndarray,
    bits: int,
) -> RegisterizedPath:
    """Map a signed Bloch coordinate to probabilities and fixed-point values."""
    from .readout_geometry import canonical_axis

    oriented = canonical_axis(axis)
    signed = np.asarray([signed_coordinate(point, oriented) for point in bloch_path])
    probabilities = np.asarray(
        [projector_probability(state, oriented) for state in states], dtype=float
    )
    quantized = np.asarray(
        [quantize_signed(probability_to_signed(p), bits) for p in probabilities],
        dtype=float,
    )
    return RegisterizedPath(oriented, signed, probabilities, quantized)
