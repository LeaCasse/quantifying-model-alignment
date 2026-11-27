from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import OptimizeResult, least_squares
from scipy.stats import bootstrap

from .gauge_regularization import (
    gauge_action_from_differentials,
    normalized_trapezoid_weights,
)
from .qru import (
    evaluate_trajectory,
    qru_bloch_and_jacobian,
    qru_state_differentials,
)


@dataclass(frozen=True)
class InterlacedGrid:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray


@dataclass(frozen=True)
class StateFit:
    """One train/validation fit candidate.

    Test data are deliberately absent from this object so that model selection
    cannot inspect the held-out split, even accidentally.
    """

    params: np.ndarray
    depth: int
    restart: int
    train_loss: float
    validation_loss: float
    train_infidelity: float
    validation_infidelity: float
    nfev: int
    njev: int | None
    optimality: float
    success: bool


@dataclass(frozen=True)
class GaugeRegularizedFit:
    """A state fit refined with vertical-lift action regularization."""

    params: np.ndarray
    depth: int
    gauge_lambda: float
    gauge_scale: float
    train_state_loss: float
    validation_state_loss: float
    train_vertical_action: float
    validation_vertical_action: float
    train_waste_fraction: float
    validation_waste_fraction: float
    train_objective: float
    nfev: int
    njev: int | None
    optimality: float
    success: bool
    status: int
    message: str


def interlaced_grid(
    n_per_split: int = 81,
    *,
    lower: float = -np.pi,
    upper: float = np.pi,
) -> InterlacedGrid:
    """Return three disjoint uniform grids interlaced over one domain."""
    if n_per_split < 3:
        raise ValueError("n_per_split must be at least three")
    if not np.isfinite(lower) or not np.isfinite(upper) or lower >= upper:
        raise ValueError("lower and upper must define a finite interval")
    width = (upper - lower) / n_per_split
    base = lower + width * np.arange(n_per_split, dtype=float)
    return InterlacedGrid(
        train=base + width / 6.0,
        validation=base + width / 2.0,
        test=base + 5.0 * width / 6.0,
    )


def state_loss(predicted_bloch: np.ndarray, teacher_bloch: np.ndarray) -> float:
    predicted = np.asarray(predicted_bloch, dtype=float)
    teacher = np.asarray(teacher_bloch, dtype=float)
    if predicted.shape != teacher.shape or predicted.ndim != 2 or predicted.shape[1] != 3:
        raise ValueError("Bloch arrays must have the same shape (n, 3)")
    return float(np.mean(np.sum((predicted - teacher) ** 2, axis=1)))


def state_infidelity(predicted_bloch: np.ndarray, teacher_bloch: np.ndarray) -> float:
    """Mean pure-qubit infidelity; exactly one quarter of ``state_loss``."""
    return 0.25 * state_loss(predicted_bloch, teacher_bloch)


def evaluate_state_model(
    params: np.ndarray,
    xs: np.ndarray,
    teacher_bloch: np.ndarray,
) -> tuple[float, float]:
    """Evaluate one already-selected model on a held-out state trajectory."""
    predicted = evaluate_trajectory(np.asarray(params, dtype=float), xs).bloch
    loss = state_loss(predicted, teacher_bloch)
    return loss, 0.25 * loss


def projective_action_from_bloch(bloch: np.ndarray, xs: np.ndarray) -> float:
    """Input-domain mean of ``||dr/dx||^2`` on a sampled Bloch path."""
    path = np.asarray(bloch, dtype=float)
    grid = np.asarray(xs, dtype=float).reshape(-1)
    if path.shape != (len(grid), 3) or len(grid) < 3:
        raise ValueError("bloch must have shape (len(xs)>=3, 3)")
    if np.any(np.diff(grid) <= 0.0):
        raise ValueError("xs must be strictly increasing")
    derivative = np.gradient(path, grid, axis=0, edge_order=2)
    return float(normalized_trapezoid_weights(grid) @ np.sum(derivative**2, axis=1))


def _parameter_bounds(depth: int) -> tuple[np.ndarray, np.ndarray]:
    lower = np.tile(np.array([-np.pi, -3.0, -np.pi, -np.pi]), depth)
    upper = np.tile(np.array([np.pi, 3.0, np.pi, np.pi]), depth)
    return lower, upper


def solve_least_squares(
    residual: Callable[[np.ndarray], np.ndarray],
    jacobian: Callable[[np.ndarray], np.ndarray],
    initial: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
    *,
    max_nfev: int,
) -> OptimizeResult:
    """Apply the repository-wide deterministic trust-region configuration."""
    if max_nfev <= 0:
        raise ValueError("max_nfev must be positive")
    return least_squares(
        residual,
        np.asarray(initial, dtype=float),
        jac=jacobian,
        bounds=bounds,
        method="trf",
        x_scale="jac",
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
        max_nfev=max_nfev,
    )


def _state_fit_functions(
    depth: int,
    train_x: np.ndarray,
    teacher_train: np.ndarray,
):
    scale = 1.0 / np.sqrt(len(train_x))

    def residual(flat_params: np.ndarray) -> np.ndarray:
        params = flat_params.reshape(depth, 4)
        bloch = evaluate_trajectory(params, train_x).bloch
        return ((bloch - teacher_train) * scale).reshape(-1)

    def jacobian(flat_params: np.ndarray) -> np.ndarray:
        params = flat_params.reshape(depth, 4)
        _, jac = qru_bloch_and_jacobian(params, train_x)
        return (jac * scale).reshape(len(train_x) * 3, depth * 4)

    return residual, jacobian


def fit_state_teacher(
    *,
    train_x: np.ndarray,
    validation_x: np.ndarray,
    teacher_train: np.ndarray,
    teacher_validation: np.ndarray,
    candidate_depths: tuple[int, ...] = (3, 4),
    restarts: int = 2,
    seed: int = 0,
    max_nfev: int = 500,
) -> tuple[StateFit, list[StateFit]]:
    """Fit on train and select depth/restart using validation only."""
    if not candidate_depths or any(depth <= 0 for depth in candidate_depths):
        raise ValueError("candidate_depths must contain positive values")
    if restarts <= 0 or max_nfev <= 0:
        raise ValueError("restarts and max_nfev must be positive")

    train_x = np.asarray(train_x, dtype=float).reshape(-1)
    validation_x = np.asarray(validation_x, dtype=float).reshape(-1)
    teacher_train = np.asarray(teacher_train, dtype=float)
    teacher_validation = np.asarray(teacher_validation, dtype=float)
    if teacher_train.shape != (len(train_x), 3):
        raise ValueError("teacher_train must have shape (len(train_x), 3)")
    if teacher_validation.shape != (len(validation_x), 3):
        raise ValueError("teacher_validation must have shape (len(validation_x), 3)")

    rng = np.random.default_rng(seed)
    fits: list[StateFit] = []

    for depth in candidate_depths:
        lower, upper = _parameter_bounds(depth)
        residual, jacobian = _state_fit_functions(depth, train_x, teacher_train)

        for restart in range(restarts):
            initial = rng.normal(0.0, 0.55, size=(depth, 4)).reshape(-1)
            initial = np.clip(initial, lower + 1e-8, upper - 1e-8)
            result = solve_least_squares(
                residual,
                jacobian,
                initial,
                (lower, upper),
                max_nfev=max_nfev,
            )
            params = result.x.reshape(depth, 4)
            predicted_train = evaluate_trajectory(params, train_x).bloch
            predicted_validation = evaluate_trajectory(params, validation_x).bloch
            train_loss = state_loss(predicted_train, teacher_train)
            validation_loss = state_loss(predicted_validation, teacher_validation)
            fits.append(
                StateFit(
                    params=params,
                    depth=depth,
                    restart=restart,
                    train_loss=train_loss,
                    validation_loss=validation_loss,
                    train_infidelity=0.25 * train_loss,
                    validation_infidelity=0.25 * validation_loss,
                    nfev=int(result.nfev),
                    njev=None if result.njev is None else int(result.njev),
                    optimality=float(result.optimality),
                    success=bool(result.success),
                )
            )

    best = min(fits, key=lambda fit: (fit.validation_loss, fit.train_loss))
    return best, fits


def _gauge_objective_functions(
    *,
    depth: int,
    train_x: np.ndarray,
    teacher_train: np.ndarray,
    state_scale: float,
    gauge_weights: np.ndarray,
    include_gauge: bool,
):
    cache_params: np.ndarray | None = None
    cache_differentials = None

    def differentials(flat_params: np.ndarray):
        nonlocal cache_params, cache_differentials
        if cache_params is None or not np.array_equal(flat_params, cache_params):
            cache_params = np.asarray(flat_params, dtype=float).copy()
            cache_differentials = qru_state_differentials(cache_params.reshape(depth, 4), train_x)
        return cache_differentials

    def residual(flat_params: np.ndarray) -> np.ndarray:
        diff = differentials(flat_params)
        state_residual = ((diff.bloch - teacher_train) * state_scale).reshape(-1)
        if not include_gauge:
            return state_residual
        return np.concatenate((state_residual, gauge_weights * diff.vertical_velocity))

    def jacobian(flat_params: np.ndarray) -> np.ndarray:
        diff = differentials(flat_params)
        state_jacobian = (diff.bloch_dparams * state_scale).reshape(len(train_x) * 3, depth * 4)
        if not include_gauge:
            return state_jacobian
        gauge_jacobian = gauge_weights[:, None] * diff.vertical_velocity_dparams
        return np.vstack((state_jacobian, gauge_jacobian))

    return residual, jacobian


def refine_state_teacher_with_gauge(
    *,
    initial_params: np.ndarray,
    train_x: np.ndarray,
    validation_x: np.ndarray,
    teacher_train: np.ndarray,
    teacher_validation: np.ndarray,
    gauge_lambda: float,
    gauge_scale: float | None = None,
    max_nfev: int = 160,
) -> GaugeRegularizedFit:
    r"""Refine a state fit with normalized vertical-action regularization.

    The optimized objective is

    .. math::

        L_\lambda = L_{\rm state}
        + \lambda\,\overline{\omega_z^2}/A_{\rm ref},

    where ``A_ref`` is a fixed teacher projective action. This fixed
    normalization prevents the regularizer from lowering its value by
    inflating the student's horizontal motion.
    """
    initial = np.asarray(initial_params, dtype=float)
    if initial.ndim != 2 or initial.shape[1] != 4:
        raise ValueError("initial_params must have shape (depth, 4)")
    if not np.isfinite(gauge_lambda) or gauge_lambda < 0.0:
        raise ValueError("gauge_lambda must be finite and non-negative")
    if max_nfev <= 0:
        raise ValueError("max_nfev must be positive")

    train_x = np.asarray(train_x, dtype=float).reshape(-1)
    validation_x = np.asarray(validation_x, dtype=float).reshape(-1)
    teacher_train = np.asarray(teacher_train, dtype=float)
    teacher_validation = np.asarray(teacher_validation, dtype=float)
    if teacher_train.shape != (len(train_x), 3):
        raise ValueError("teacher_train must have shape (len(train_x), 3)")
    if teacher_validation.shape != (len(validation_x), 3):
        raise ValueError("teacher_validation must have shape (len(validation_x), 3)")

    depth = len(initial)
    lower, upper = _parameter_bounds(depth)
    state_scale = 1.0 / np.sqrt(len(train_x))
    reference = (
        projective_action_from_bloch(teacher_train, train_x)
        if gauge_scale is None
        else float(gauge_scale)
    )
    if not np.isfinite(reference) or reference <= 1e-12:
        raise ValueError("gauge_scale must be finite and positive")
    quadrature = normalized_trapezoid_weights(train_x)
    gauge_weights = np.sqrt(gauge_lambda * quadrature / reference)

    residual, jacobian = _gauge_objective_functions(
        depth=depth,
        train_x=train_x,
        teacher_train=teacher_train,
        state_scale=state_scale,
        gauge_weights=gauge_weights,
        include_gauge=gauge_lambda > 0.0,
    )

    result = solve_least_squares(
        residual,
        jacobian,
        initial.reshape(-1),
        (lower, upper),
        max_nfev=max_nfev,
    )
    params = result.x.reshape(depth, 4)
    train_diff = qru_state_differentials(params, train_x)
    validation_diff = qru_state_differentials(params, validation_x)
    train_action = gauge_action_from_differentials(train_diff, train_x)
    validation_action = gauge_action_from_differentials(validation_diff, validation_x)
    train_loss = state_loss(train_diff.bloch, teacher_train)
    validation_loss = state_loss(validation_diff.bloch, teacher_validation)
    objective = train_loss + gauge_lambda * train_action.vertical / reference
    return GaugeRegularizedFit(
        params=params,
        depth=depth,
        gauge_lambda=float(gauge_lambda),
        gauge_scale=reference,
        train_state_loss=train_loss,
        validation_state_loss=validation_loss,
        train_vertical_action=train_action.vertical,
        validation_vertical_action=validation_action.vertical,
        train_waste_fraction=train_action.waste_fraction,
        validation_waste_fraction=validation_action.waste_fraction,
        train_objective=float(objective),
        nfev=int(result.nfev),
        njev=None if result.njev is None else int(result.njev),
        optimality=float(result.optimality),
        success=bool(result.success),
        status=int(result.status),
        message=str(result.message),
    )


def bootstrap_mean_interval(
    values: np.ndarray,
    *,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """BCa interval for a sample mean."""
    values = np.asarray(values, dtype=float).reshape(-1)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        value = float(values[0]) if len(values) == 1 else float("nan")
        return value, value, value
    result = bootstrap(
        (values,),
        np.mean,
        confidence_level=0.95,
        n_resamples=n_resamples,
        method="BCa",
        random_state=np.random.default_rng(seed),
    )
    return (
        float(np.mean(values)),
        float(result.confidence_interval.low),
        float(result.confidence_interval.high),
    )


def paired_bootstrap_mean_difference(
    first: np.ndarray,
    second: np.ndarray,
    *,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Paired BCa-bootstrap interval for ``mean(first - second)``."""
    first = np.asarray(first, dtype=float).reshape(-1)
    second = np.asarray(second, dtype=float).reshape(-1)
    mask = np.isfinite(first) & np.isfinite(second)
    first = first[mask]
    second = second[mask]
    if len(first) < 3:
        return float("nan"), float("nan"), float("nan")

    def statistic(
        sample_first: np.ndarray,
        sample_second: np.ndarray,
        axis: int = -1,
    ) -> np.ndarray:
        return np.mean(sample_first - sample_second, axis=axis)

    result = bootstrap(
        (first, second),
        statistic,
        paired=True,
        vectorized=True,
        method="BCa",
        confidence_level=0.95,
        n_resamples=n_resamples,
        random_state=np.random.default_rng(seed),
    )
    return (
        float(np.mean(first - second)),
        float(result.confidence_interval.low),
        float(result.confidence_interval.high),
    )
