from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .qru import QRUDifferentials, qru_state_differentials
from .readout_geometry import right_fibre_lift


@dataclass(frozen=True)
class GaugeAction:
    """Integrated kinetic decomposition of an ``SU(2)`` lift.

    The action convention is the input-domain average of each density. For the
    QRU lift, ``raw = horizontal + vertical`` up to floating-point error. The
    dimensionless waste fraction is ``vertical / raw``.
    """

    raw: float
    horizontal: float
    vertical: float
    waste_fraction: float
    vertical_to_horizontal: float
    raw_density: np.ndarray
    horizontal_density: np.ndarray
    vertical_density: np.ndarray


def normalized_trapezoid_weights(xs: np.ndarray) -> np.ndarray:
    """Quadrature weights whose sum is one on a strictly ordered grid."""
    grid = np.asarray(xs, dtype=float).reshape(-1)
    if len(grid) < 2 or np.any(np.diff(grid) <= 0.0):
        raise ValueError("xs must contain at least two strictly increasing values")
    weights = np.zeros(len(grid), dtype=float)
    dx = np.diff(grid)
    weights[0] = 0.5 * dx[0]
    weights[-1] = 0.5 * dx[-1]
    if len(grid) > 2:
        weights[1:-1] = 0.5 * (dx[:-1] + dx[1:])
    return weights / float(grid[-1] - grid[0])


def gauge_action_from_differentials(
    differentials: QRUDifferentials,
    xs: np.ndarray,
    *,
    epsilon: float = 1e-15,
) -> GaugeAction:
    """Compute horizontal and vertical lift action from exact derivatives."""
    weights = normalized_trapezoid_weights(xs)
    horizontal_density = np.sum(differentials.bloch_dx**2, axis=1)
    vertical_density = differentials.vertical_velocity**2
    raw_density = horizontal_density + vertical_density
    horizontal = float(weights @ horizontal_density)
    vertical = float(weights @ vertical_density)
    raw = float(weights @ raw_density)
    return GaugeAction(
        raw=raw,
        horizontal=horizontal,
        vertical=vertical,
        waste_fraction=float(vertical / max(raw, epsilon)),
        vertical_to_horizontal=float(vertical / max(horizontal, epsilon)),
        raw_density=raw_density,
        horizontal_density=horizontal_density,
        vertical_density=vertical_density,
    )


def qru_gauge_action(params: np.ndarray, xs: np.ndarray) -> GaugeAction:
    """Return the exact gauge-action decomposition for a QRU trajectory."""
    differentials = qru_state_differentials(params, xs)
    return gauge_action_from_differentials(differentials, xs)


def projective_velocity_distortion(
    reference_bloch_dx: np.ndarray,
    candidate_bloch_dx: np.ndarray,
    xs: np.ndarray,
    *,
    epsilon: float = 1e-15,
) -> float:
    r"""Return normalized distortion of the observable path velocity.

    The diagnostic is

    .. math::

        D_{\rm vel}(r,r_0)=
        \frac{\int \|r'(x)-r_0'(x)\|^2\,dx}
             {\int \|r_0'(x)\|^2\,dx}.

    It is gauge invariant and detects changes to the physical tangent field
    that can remain hidden behind a small pointwise state error.
    """
    reference = np.asarray(reference_bloch_dx, dtype=float)
    candidate = np.asarray(candidate_bloch_dx, dtype=float)
    grid = np.asarray(xs, dtype=float).reshape(-1)
    if reference.shape != candidate.shape or reference.shape != (len(grid), 3):
        raise ValueError("Bloch derivatives must have shape (len(xs), 3)")
    if not np.all(np.isfinite(reference)) or not np.all(np.isfinite(candidate)):
        raise ValueError("Bloch derivatives must be finite")
    weights = normalized_trapezoid_weights(grid)
    numerator = float(weights @ np.sum((candidate - reference) ** 2, axis=1))
    denominator = float(weights @ np.sum(reference**2, axis=1))
    return numerator / max(denominator, epsilon)


def gauge_gauss_newton_matrix(
    differentials: QRUDifferentials,
    xs: np.ndarray,
    scale: float,
) -> np.ndarray:
    r"""Return the normalized Gauss--Newton curvature of vertical action.

    For ``W = mean_x omega_z(x)^2`` and a fixed positive normalization
    ``scale``, this returns ``J_omega.T W_x J_omega / scale``. The matrix is
    positive semidefinite up to floating-point roundoff.
    """
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("scale must be finite and positive")
    weights = normalized_trapezoid_weights(xs)
    jacobian = np.asarray(differentials.vertical_velocity_dparams, dtype=float)
    if jacobian.shape[0] != len(weights) or not np.all(np.isfinite(jacobian)):
        raise ValueError("vertical velocity Jacobian must match xs and be finite")
    matrix = (jacobian.T * weights) @ jacobian / float(scale)
    return 0.5 * (matrix + matrix.T)


def horizontal_phase(
    xs: np.ndarray,
    vertical_velocity: np.ndarray,
    *,
    initial_phase: float = 0.0,
) -> np.ndarray:
    """Return the right-fibre phase that parallel-transports the lift.

    For ``U_h(x) = U(x) Rz(phi(x))``, the transformed vertical velocity is
    ``omega_z + phi'``. The cumulative trapezoid below solves
    ``phi' = -omega_z`` with the requested initial phase.
    """
    grid = np.asarray(xs, dtype=float).reshape(-1)
    omega_z = np.asarray(vertical_velocity, dtype=float).reshape(-1)
    if len(grid) != len(omega_z) or len(grid) < 2:
        raise ValueError("vertical_velocity must match xs")
    if np.any(np.diff(grid) <= 0.0) or not np.all(np.isfinite(omega_z)):
        raise ValueError("xs must increase and velocities must be finite")
    increments = -0.5 * (omega_z[:-1] + omega_z[1:]) * np.diff(grid)
    return np.concatenate(([float(initial_phase)], float(initial_phase) + np.cumsum(increments)))


def horizontalize_qru_lift(
    params: np.ndarray,
    xs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, GaugeAction]:
    """Construct the sampled horizontal representative of a QRU state path.

    Returns ``(unitaries_h, phase, original_action)``. The transformation does
    not alter any prepared ray. It is a geometric gauge fixing, not by itself a
    claim that the original gate decomposition has been shortened.
    """
    from .qru import evaluate_trajectory

    trajectory = evaluate_trajectory(params, xs)
    differentials = qru_state_differentials(params, xs)
    action = gauge_action_from_differentials(differentials, xs)
    phase = horizontal_phase(xs, differentials.vertical_velocity)
    return right_fibre_lift(trajectory.unitaries, phase), phase, action
