from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .qru import PAULIS, rx, ry, rz
from .training import solve_least_squares


@dataclass(frozen=True)
class ScalarFit:
    params: np.ndarray
    upload_count: int
    restart: int
    train_rmse: float
    validation_rmse: float
    nfev: int
    optimality: float
    success: bool


def upload_mask(depth: int, count: int) -> np.ndarray:
    if depth <= 0:
        raise ValueError("depth must be positive")
    if not 1 <= count <= depth:
        raise ValueError("count must lie in [1, depth]")
    mask = np.zeros(depth, dtype=float)
    indices = np.linspace(0, depth - 1, count, dtype=int)
    mask[indices] = 1.0
    if int(np.sum(mask)) != count:
        raise RuntimeError("failed to distribute upload gates uniquely")
    return mask


def _validate(params: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    parameters = np.asarray(params, dtype=float)
    uploads = np.asarray(mask, dtype=float).reshape(-1)
    if parameters.ndim != 2 or parameters.shape[1] != 3:
        raise ValueError("params must have shape (depth, 3)")
    if len(parameters) != len(uploads):
        raise ValueError("mask must have one entry per layer")
    if not np.all(np.isfinite(parameters)) or not np.all(np.isfinite(uploads)):
        raise ValueError("params and mask must be finite")
    if not np.all(np.isin(uploads, (0.0, 1.0))):
        raise ValueError("mask entries must be zero or one")
    return parameters, uploads


def fixed_generator_readout_and_jacobian(
    params: np.ndarray,
    xs: np.ndarray,
    mask: np.ndarray,
    *,
    axis: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return an expectation path and exact parameter Jacobian.

    The flattened parameter order is ``[alpha_0, beta_0, gamma_0, ...]``.
    """
    parameters, uploads = _validate(params, mask)
    grid = np.asarray(xs, dtype=float).reshape(-1)
    if grid.size == 0 or not np.all(np.isfinite(grid)):
        raise ValueError("xs must contain finite values")
    observable_axis = (
        np.array([0.0, 0.0, 1.0]) if axis is None else np.asarray(axis, dtype=float).reshape(3)
    )
    norm = float(np.linalg.norm(observable_axis))
    if norm == 0.0 or not np.isfinite(norm):
        raise ValueError("axis must be finite and non-zero")
    observable = np.einsum("i,ijk->jk", observable_axis / norm, PAULIS)

    depth = len(parameters)
    values = np.empty(len(grid), dtype=float)
    jacobian = np.empty((len(grid), 3 * depth), dtype=float)
    ket0 = np.array([1.0, 0.0], dtype=complex)

    for sample_index, x in enumerate(grid):
        layers: list[np.ndarray] = []
        derivatives: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for (alpha, beta, gamma), enabled in zip(parameters, uploads, strict=True):
            rx_value = rx(alpha)
            ry_value = ry(beta)
            rz_value = rz(gamma)
            data = ry(float(enabled) * float(x))
            layer = rz_value @ ry_value @ rx_value @ data
            layers.append(layer)
            derivatives.append(
                (
                    rz_value @ ry_value @ ((-0.5j * PAULIS[0]) @ rx_value) @ data,
                    rz_value @ ((-0.5j * PAULIS[1]) @ ry_value) @ rx_value @ data,
                    ((-0.5j * PAULIS[2]) @ rz_value) @ ry_value @ rx_value @ data,
                )
            )

        prefixes = [np.eye(2, dtype=complex)]
        for layer in layers:
            prefixes.append(layer @ prefixes[-1])
        suffixes = [np.eye(2, dtype=complex) for _ in range(depth + 1)]
        for layer_index in range(depth - 1, -1, -1):
            suffixes[layer_index] = suffixes[layer_index + 1] @ layers[layer_index]

        state = prefixes[-1] @ ket0
        values[sample_index] = float(np.vdot(state, observable @ state).real)
        for layer_index, local_derivatives in enumerate(derivatives):
            for local_index, derivative in enumerate(local_derivatives):
                d_state = suffixes[layer_index + 1] @ derivative @ prefixes[layer_index] @ ket0
                jacobian[sample_index, 3 * layer_index + local_index] = 2.0 * float(
                    np.real(np.vdot(d_state, observable @ state))
                )
    return values, jacobian


def functional_jacobian_diagnostics(jacobian: np.ndarray) -> dict[str, float | int]:
    """Return numerical rank and participation-ratio dimension of a function map."""
    matrix = np.asarray(jacobian, dtype=float)
    if matrix.ndim != 2 or min(matrix.shape) == 0 or not np.all(np.isfinite(matrix)):
        raise ValueError("jacobian must be a non-empty finite matrix")
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    if singular_values[0] == 0.0:
        return {"rank": 0, "effective_dimension": 0.0}
    tolerance = max(matrix.shape) * np.finfo(float).eps * singular_values[0]
    squared = singular_values**2
    effective_dimension = float(np.sum(squared) ** 2 / np.sum(squared**2))
    return {
        "rank": int(np.sum(singular_values > tolerance)),
        "effective_dimension": effective_dimension,
    }


def observed_fourier_bandwidth(
    values: np.ndarray,
    *,
    relative_tolerance: float = 1e-8,
) -> int:
    """Return the largest resolved harmonic on an equispaced periodic grid."""
    signal = np.asarray(values, dtype=float).reshape(-1)
    if signal.size < 4 or not np.all(np.isfinite(signal)):
        raise ValueError("values must contain at least four finite samples")
    if not 0.0 < relative_tolerance < 1.0:
        raise ValueError("relative_tolerance must lie in (0, 1)")
    coefficients = np.abs(np.fft.rfft(signal) / signal.size)
    if len(coefficients) <= 1:
        return 0
    reference = float(np.max(coefficients[1:]))
    if reference == 0.0:
        return 0
    resolved = np.flatnonzero(coefficients[1:] >= relative_tolerance * reference) + 1
    return int(resolved[-1]) if resolved.size else 0


def fit_fixed_generator_scalar(
    *,
    train_x: np.ndarray,
    validation_x: np.ndarray,
    train_target: np.ndarray,
    validation_target: np.ndarray,
    depth: int,
    upload_count: int,
    restarts: int,
    seed: int,
    max_nfev: int,
) -> tuple[ScalarFit, list[ScalarFit]]:
    """Fit a matched single-upload/re-upload model and select on validation."""
    if restarts <= 0 or max_nfev <= 0:
        raise ValueError("restarts and max_nfev must be positive")
    mask = upload_mask(depth, upload_count)
    train_x = np.asarray(train_x, dtype=float).reshape(-1)
    validation_x = np.asarray(validation_x, dtype=float).reshape(-1)
    train_target = np.asarray(train_target, dtype=float).reshape(-1)
    validation_target = np.asarray(validation_target, dtype=float).reshape(-1)
    if len(train_x) != len(train_target) or len(validation_x) != len(validation_target):
        raise ValueError("targets must match their grids")
    scale = 1.0 / np.sqrt(len(train_x))

    def residual(flat_params: np.ndarray) -> np.ndarray:
        values, _ = fixed_generator_readout_and_jacobian(
            flat_params.reshape(depth, 3), train_x, mask
        )
        return scale * (values - train_target)

    def jacobian(flat_params: np.ndarray) -> np.ndarray:
        _, value = fixed_generator_readout_and_jacobian(
            flat_params.reshape(depth, 3), train_x, mask
        )
        return scale * value

    rng = np.random.default_rng(seed)
    lower = np.full(3 * depth, -np.pi)
    upper = np.full(3 * depth, np.pi)
    fits: list[ScalarFit] = []
    for restart in range(restarts):
        initial = rng.uniform(-np.pi, np.pi, size=3 * depth)
        result = solve_least_squares(
            residual,
            jacobian,
            initial,
            (lower, upper),
            max_nfev=max_nfev,
        )
        params = result.x.reshape(depth, 3)
        train_values, _ = fixed_generator_readout_and_jacobian(params, train_x, mask)
        validation_values, _ = fixed_generator_readout_and_jacobian(params, validation_x, mask)
        fits.append(
            ScalarFit(
                params=params,
                upload_count=upload_count,
                restart=restart,
                train_rmse=float(np.sqrt(np.mean((train_values - train_target) ** 2))),
                validation_rmse=float(
                    np.sqrt(np.mean((validation_values - validation_target) ** 2))
                ),
                nfev=int(result.nfev),
                optimality=float(result.optimality),
                success=bool(result.success),
            )
        )
    stationary = [fit for fit in fits if fit.success or fit.optimality <= 2e-4]
    candidates = stationary or fits
    best = min(candidates, key=lambda fit: (fit.validation_rmse, fit.train_rmse))
    return best, fits
