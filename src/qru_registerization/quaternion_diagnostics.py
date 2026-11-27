from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import readout_geometry as _readout
from .quaternion_geometry import quaternion_path_distances


@dataclass(frozen=True)
class AxisSelectionResult:
    axis: np.ndarray | None
    eigenvalues: np.ndarray
    eigengap: float
    identifiable: bool
    energy: float
    method: str


def canonical_orient_axis(v: np.ndarray) -> np.ndarray:
    """Compatibility alias for the canonical readout-axis orientation."""
    return _readout.canonical_axis(v)


def principal_axis_result(
    C: np.ndarray,
    *,
    method: str,
    energy_tol: float = 1e-12,
    eigengap_tol: float = 1e-6,
) -> AxisSelectionResult:
    C = np.asarray(C, dtype=float).reshape(3, 3)
    C = 0.5 * (C + C.T)
    vals, vecs = np.linalg.eigh(C)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    leading = float(max(vals[0], 0.0))
    eigengap = float((vals[0] - vals[1]) / (abs(vals[0]) + energy_tol))
    identifiable = bool(leading > energy_tol and eigengap > eigengap_tol)
    axis = _readout.canonical_axis(vecs[:, 0]) if identifiable else None
    return AxisSelectionResult(
        axis=axis,
        eigenvalues=vals,
        eigengap=eigengap,
        identifiable=identifiable,
        energy=leading,
        method=method,
    )


def weighted_tangent_covariance(
    bloch_path: np.ndarray,
    weights: np.ndarray | None = None,
    xs: np.ndarray | None = None,
) -> np.ndarray:
    """Compatibility wrapper around the canonical tangent covariance."""
    return _readout.tangent_covariance(bloch_path, weights=weights, xs=xs)


def weighted_tangent_energy(
    bloch_path: np.ndarray,
    v: np.ndarray,
    weights: np.ndarray | None = None,
    xs: np.ndarray | None = None,
) -> float:
    """Compatibility wrapper around the canonical tangent energy."""
    return _readout.tangent_energy(bloch_path, v, weights=weights, xs=xs)


def quaternion_motion(quaternions: np.ndarray) -> np.ndarray:
    """Raw relative SO(3) rotation increments between consecutive quaternions."""
    Q = np.asarray(quaternions, dtype=float)
    if Q.ndim != 2 or Q.shape[1] != 4 or Q.shape[0] < 2:
        raise ValueError("quaternions must have shape (n>=2, 4)")
    return quaternion_path_distances(Q)


def readout_values(bloch_path: np.ndarray, v: np.ndarray) -> np.ndarray:
    return _readout.readout_values(bloch_path, v)


def readout_variations(bloch_path: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.abs(np.diff(readout_values(bloch_path, v)))


def select_axis(
    bloch_path: np.ndarray,
    *,
    weights: np.ndarray | None,
    xs: np.ndarray | None,
    method: str,
    energy_tol: float = 1e-12,
    eigengap_tol: float = 1e-6,
) -> AxisSelectionResult:
    C = weighted_tangent_covariance(bloch_path, weights=weights, xs=xs)
    return principal_axis_result(
        C,
        method=method,
        energy_tol=energy_tol,
        eigengap_tol=eigengap_tol,
    )


def unweighted_bloch_pca_axis(
    bloch_path: np.ndarray,
    xs: np.ndarray | None = None,
    **thresholds: float,
) -> AxisSelectionResult:
    return select_axis(
        bloch_path,
        weights=None,
        xs=xs,
        method="unweighted_bloch_pca",
        **thresholds,
    )


def raw_quaternion_weighted_axis(
    bloch_path: np.ndarray,
    quaternions: np.ndarray,
    xs: np.ndarray | None = None,
    power: float = 2.0,
    **thresholds: float,
) -> AxisSelectionResult:
    return select_axis(
        bloch_path,
        weights=quaternion_motion(quaternions) ** power,
        xs=xs,
        method="raw_quaternion_weighted",
        **thresholds,
    )


# Backward-compatible raw-quaternion API used by legacy experiments.
def quaternion_guided_axis(
    bloch_path: np.ndarray,
    quaternions: np.ndarray,
    xs: np.ndarray | None = None,
    power: float = 2.0,
) -> np.ndarray:
    result = raw_quaternion_weighted_axis(
        bloch_path,
        quaternions,
        xs=xs,
        power=power,
        eigengap_tol=-1.0,
    )
    if result.axis is None:
        raise ValueError("trajectory does not define an identifiable axis")
    return result.axis


def quaternion_weighted_energy(
    bloch_path: np.ndarray,
    quaternions: np.ndarray,
    v: np.ndarray,
    xs: np.ndarray | None = None,
    power: float = 2.0,
) -> float:
    return weighted_tangent_energy(
        bloch_path,
        v,
        weights=quaternion_motion(quaternions) ** power,
        xs=xs,
    )


def hidden_motion_ratio(
    bloch_path: np.ndarray,
    quaternions: np.ndarray,
    v: np.ndarray,
    eta: float = 1e-12,
) -> float:
    dq = quaternion_motion(quaternions)
    dv = readout_variations(bloch_path, v)
    return float(np.sum(dq**2) / (np.sum(dv**2) + eta))


def axis_angle(a: np.ndarray, b: np.ndarray) -> float:
    """Compatibility alias for the canonical unoriented axis angle."""
    return _readout.axis_angle(a, b)
