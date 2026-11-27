from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GroverCostParameters:
    build_coefficient: float = 0.0
    build_exponent: float = 0.0
    evaluation_coefficient: float = 1.0
    evaluation_exponent: float = 0.0
    query_coefficient: float = 1.0
    query_exponent: float = 0.5
    readout_cost: float = 0.0
    repetitions: int = 1

    def __post_init__(self) -> None:
        numeric = (
            self.build_coefficient,
            self.build_exponent,
            self.evaluation_coefficient,
            self.evaluation_exponent,
            self.query_coefficient,
            self.query_exponent,
            self.readout_cost,
        )
        if not all(np.isfinite(value) for value in numeric):
            raise ValueError("Grover cost parameters must be finite.")
        if self.build_coefficient < 0 or self.evaluation_coefficient <= 0:
            raise ValueError(
                "Build coefficient must be non-negative and evaluation coefficient positive."
            )
        if self.query_coefficient <= 0 or self.readout_cost < 0:
            raise ValueError("Query coefficient must be positive and readout cost non-negative.")
        if self.repetitions < 1:
            raise ValueError("repetitions must be at least one.")


def grover_bilateral_cost(N: np.ndarray, parameters: GroverCostParameters) -> np.ndarray:
    """Evaluate B(N)/K + q(N)E(N) + R for one side of search."""
    build, evaluations = _grover_cost_components(N, parameters)
    return build / parameters.repetitions + evaluations + parameters.readout_cost


def grover_workload_cost(
    N: np.ndarray, parameters: GroverCostParameters, *, solves: int, builds: int
) -> np.ndarray:
    """Total cost when a trace requires separate counts of solves and builds."""
    if type(solves) is not int or type(builds) is not int or not 1 <= builds <= solves:
        raise ValueError("Expected integer counts with 1 <= builds <= solves.")
    build, evaluations = _grover_cost_components(N, parameters)
    return builds * build + solves * (evaluations + parameters.readout_cost)


def _grover_cost_components(
    N: np.ndarray, parameters: GroverCostParameters
) -> tuple[np.ndarray, np.ndarray]:
    sizes = np.asarray(N, dtype=float)
    if sizes.size == 0 or not np.all(np.isfinite(sizes)) or np.any(sizes <= 0):
        raise ValueError("N must contain finite, strictly positive values.")
    build = parameters.build_coefficient * np.power(sizes, parameters.build_exponent)
    evaluations = (
        parameters.query_coefficient
        * np.power(sizes, parameters.query_exponent)
        * parameters.evaluation_coefficient
        * np.power(sizes, parameters.evaluation_exponent)
    )
    return build, evaluations


def grover_native_query_costs(N: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sizes = np.asarray(N, dtype=float)
    if sizes.size == 0 or not np.all(np.isfinite(sizes)) or np.any(sizes <= 0):
        raise ValueError("N must contain finite, strictly positive values.")
    return np.sqrt(sizes), sizes


def grover_bilateral_costs(
    N: np.ndarray,
    quantum: GroverCostParameters,
    classical: GroverCostParameters,
) -> tuple[np.ndarray, np.ndarray]:
    return grover_bilateral_cost(N, quantum), grover_bilateral_cost(N, classical)


def grover_dominant_exponents(
    beta_q: float,
    alpha_q: float,
    beta_c: float,
    alpha_c: float,
) -> tuple[float, float]:
    if not np.isfinite(alpha_q) or not np.isfinite(alpha_c):
        raise ValueError("Evaluation exponents must be finite.")
    if np.isnan(beta_q) or np.isnan(beta_c) or beta_q == np.inf or beta_c == np.inf:
        raise ValueError("Build exponents must be finite or negative infinity when absent.")
    gamma_q = max(beta_q, 0.5 + alpha_q)
    gamma_c = max(beta_c, 1.0 + alpha_c)
    return gamma_q, gamma_c


def grover_exponent_regime(
    gamma_q: float,
    gamma_c: float,
    *,
    tolerance: float = 1e-12,
) -> str:
    """Classify the bilateral asymptotic gap Gamma = gamma_C - gamma_Q.

    The ``super_grover_end_to_end_gap`` label is deliberately not described as
    a super-quadratic Grover speedup: any gap above one half must come from
    additional asymmetric access, construction, evaluation, or baseline costs.
    """
    if not np.isfinite(gamma_q) or not np.isfinite(gamma_c):
        raise ValueError("Dominant exponents must be finite.")
    if tolerance < 0 or not np.isfinite(tolerance):
        raise ValueError("tolerance must be finite and non-negative.")

    gap = gamma_c - gamma_q
    if gap < -tolerance:
        return "classical_advantage"
    if abs(gap) <= tolerance:
        return "coefficient_dependent"
    if gap < 0.5 - tolerance:
        return "attenuated_quantum_advantage"
    if abs(gap - 0.5) <= tolerance:
        return "grover_quadratic_preserved"
    return "super_grover_end_to_end_gap"


def grover_advantage_ratio(
    N: np.ndarray,
    quantum: GroverCostParameters,
    classical: GroverCostParameters,
) -> np.ndarray:
    """Return aligned classical cost divided by aligned quantum cost."""
    quantum_cost, classical_cost = grover_bilateral_costs(N, quantum, classical)
    return classical_cost / quantum_cost


def grover_advantage_crossings(
    quantum: GroverCostParameters,
    classical: GroverCostParameters,
    *,
    log2_min: float = 0.0,
    log2_max: float = 48.0,
    scan_points: int = 4097,
    bisection_steps: int = 80,
) -> np.ndarray:
    """Locate finite-size crossings where aligned classical/quantum cost is one.

    Crossings are found in log2(N) coordinates and refined by bisection. The
    method is deterministic and requires no SciPy dependency. Tangential roots
    without a sign change are outside its intended use.
    """
    if not np.isfinite(log2_min) or not np.isfinite(log2_max) or log2_max <= log2_min:
        raise ValueError("Require finite log2_min < log2_max.")
    if scan_points < 3 or bisection_steps < 1:
        raise ValueError("scan_points must be at least 3 and bisection_steps positive.")

    grid = np.linspace(log2_min, log2_max, scan_points)
    sizes = np.exp2(grid)
    log_ratio = np.log(grover_advantage_ratio(sizes, quantum, classical))
    roots: list[float] = []

    if np.all(np.isclose(log_ratio, 0.0, atol=1e-14, rtol=0.0)):
        return np.array([], dtype=float)

    exact = np.flatnonzero(np.isclose(log_ratio, 0.0, atol=1e-14, rtol=0.0))
    roots.extend(float(sizes[index]) for index in exact)

    for index in np.flatnonzero(log_ratio[:-1] * log_ratio[1:] < 0.0):
        left = float(grid[index])
        right = float(grid[index + 1])
        left_value = float(log_ratio[index])
        for _ in range(bisection_steps):
            middle = 0.5 * (left + right)
            middle_size = np.array([2.0**middle])
            middle_value = float(np.log(grover_advantage_ratio(middle_size, quantum, classical)[0]))
            if middle_value == 0.0:
                left = right = middle
                break
            if left_value * middle_value <= 0.0:
                right = middle
            else:
                left = middle
                left_value = middle_value
        roots.append(2.0 ** (0.5 * (left + right)))

    if not roots:
        return np.array([], dtype=float)
    roots = sorted(roots)
    unique = [roots[0]]
    for root in roots[1:]:
        if not np.isclose(root, unique[-1], rtol=1e-10, atol=0.0):
            unique.append(root)
    return np.asarray(unique, dtype=float)


def grover_amortization_threshold(
    N: np.ndarray,
    quantum: GroverCostParameters,
    classical: GroverCostParameters,
) -> np.ndarray:
    """Minimum real-valued K for quantum total cost to be below classical cost.

    The threshold solves B_Q/K + Q_run < B_C/K + C_run. Values are NaN
    when no positive finite threshold exists under the supplied parameters.
    """
    sizes = np.asarray(N, dtype=float)
    if sizes.size == 0 or not np.all(np.isfinite(sizes)) or np.any(sizes <= 0):
        raise ValueError("N must contain finite, strictly positive values.")

    bq = quantum.build_coefficient * np.power(sizes, quantum.build_exponent)
    bc = classical.build_coefficient * np.power(sizes, classical.build_exponent)
    q_run = (
        quantum.query_coefficient
        * np.power(sizes, quantum.query_exponent)
        * quantum.evaluation_coefficient
        * np.power(sizes, quantum.evaluation_exponent)
        + quantum.readout_cost
    )
    c_run = (
        classical.query_coefficient
        * np.power(sizes, classical.query_exponent)
        * classical.evaluation_coefficient
        * np.power(sizes, classical.evaluation_exponent)
        + classical.readout_cost
    )
    numerator = bq - bc
    denominator = c_run - q_run
    threshold = np.full_like(sizes, np.nan, dtype=float)
    valid = (numerator > 0) & (denominator > 0)
    threshold[valid] = numerator[valid] / denominator[valid]
    return threshold


@dataclass(frozen=True)
class HHLCostParameters:
    sparsity_coefficient: float = 1.0
    sparsity_exponent: float = 0.0
    kappa_coefficient: float = 1.0
    kappa_exponent: float = 0.0
    state_precision: float = 1e-2
    output_precision: float = 5e-2
    failure_probability: float = 5e-2
    entries_coefficient: float = 1.0
    entries_exponent: float = 0.0

    def __post_init__(self) -> None:
        numeric = (
            self.sparsity_coefficient,
            self.sparsity_exponent,
            self.kappa_coefficient,
            self.kappa_exponent,
            self.state_precision,
            self.output_precision,
            self.failure_probability,
            self.entries_coefficient,
            self.entries_exponent,
        )
        if not all(np.isfinite(value) for value in numeric):
            raise ValueError("HHL cost parameters must be finite.")
        if self.sparsity_coefficient <= 0 or self.kappa_coefficient <= 0:
            raise ValueError("Sparsity and condition-number coefficients must be positive.")
        if self.state_precision <= 0 or self.output_precision <= 0:
            raise ValueError("Precision parameters must be positive.")
        if not 0 < self.failure_probability < 1:
            raise ValueError("failure_probability must satisfy 0 < delta < 1.")
        if self.entries_coefficient <= 0:
            raise ValueError("entries_coefficient must be positive.")


def _positive_sizes(N: np.ndarray) -> np.ndarray:
    sizes = np.asarray(N, dtype=float)
    if sizes.size == 0 or not np.all(np.isfinite(sizes)) or np.any(sizes <= 1):
        raise ValueError("N must contain finite values strictly greater than one.")
    return sizes


def hhl_parameter_curves(
    N: np.ndarray,
    parameters: HHLCostParameters,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sizes = _positive_sizes(N)
    sparsity = parameters.sparsity_coefficient * np.power(sizes, parameters.sparsity_exponent)
    kappa = parameters.kappa_coefficient * np.power(sizes, parameters.kappa_exponent)
    entries = parameters.entries_coefficient * np.power(sizes, parameters.entries_exponent)
    if np.any(sparsity < 1) or np.any(sparsity > sizes):
        raise ValueError("HHL domain requires 1 <= s(N) <= N.")
    if np.any(kappa < 1):
        raise ValueError("HHL domain requires kappa(N) >= 1.")
    if np.any(entries < 1) or np.any(entries > sizes):
        raise ValueError("Requested entry count must satisfy 1 <= k(N) <= N.")
    return sparsity, kappa, entries


def hhl_state_preparation_proxy(N: np.ndarray, parameters: HHLCostParameters) -> np.ndarray:
    """Declared HHL-style state-preparation proxy.

    This is intentionally a parameterized proxy, not a universal QLSA theorem:
    log2(N)^2 * s(N)^2 * kappa(N)^2 / epsilon_state.
    """
    sizes = _positive_sizes(N)
    sparsity, kappa, _ = hhl_parameter_curves(sizes, parameters)
    return np.log2(sizes) ** 2 * sparsity**2 * kappa**2 / parameters.state_precision


def bounded_observable_shots(output_precision: float, failure_probability: float) -> int:
    """Hoeffding sample bound for observables with outcomes in [-1, 1]."""
    if output_precision <= 0 or not np.isfinite(output_precision):
        raise ValueError("output_precision must be finite and positive.")
    if not 0 < failure_probability < 1:
        raise ValueError("failure_probability must satisfy 0 < delta < 1.")
    return int(np.ceil(2.0 * np.log(2.0 / failure_probability) / output_precision**2))


def hhl_observable_estimation_proxy(N: np.ndarray, parameters: HHLCostParameters) -> np.ndarray:
    copies = bounded_observable_shots(parameters.output_precision, parameters.failure_probability)
    return hhl_state_preparation_proxy(N, parameters) * copies


def hhl_k_entry_recovery_proxy(N: np.ndarray, parameters: HHLCostParameters) -> np.ndarray:
    """Small-output recovery proxy using one bounded-estimation budget per entry."""
    _, _, entries = hhl_parameter_curves(N, parameters)
    copies = bounded_observable_shots(parameters.output_precision, parameters.failure_probability)
    return hhl_state_preparation_proxy(N, parameters) * entries * copies


def hhl_full_output_size_lower_bound(N: np.ndarray, parameters: HHLCostParameters) -> np.ndarray:
    """Information-output lower bound for an explicit N-entry classical vector.

    This bound is deliberately independent of the HHL state-preparation proxy.
    Adding a stylized proxy to a rigorous output-size lower bound would not yield
    a rigorous lower bound on total quantum cost.
    """
    sizes = _positive_sizes(N)
    return sizes


def dense_direct_solver_proxy(N: np.ndarray) -> np.ndarray:
    sizes = _positive_sizes(N)
    return sizes**3


def conjugate_gradient_upper_bound(N: np.ndarray, parameters: HHLCostParameters) -> np.ndarray:
    """Sufficient sparse-SPD conjugate-gradient operation bound.

    For relative A-norm error epsilon, the standard estimate
    ||e_m||_A / ||e_0||_A <= 2 q^m with
    q=(sqrt(kappa)-1)/(sqrt(kappa)+1) gives the sufficient iteration count
    ceil(log(2/epsilon) / log((sqrt(kappa)+1)/(sqrt(kappa)-1))).
    The kappa=1 case is solved in one iteration in exact arithmetic.
    One sparse matrix-vector product is accounted as s(N)*N operations.
    """
    sizes = _positive_sizes(N)
    sparsity, kappa, _ = hhl_parameter_curves(sizes, parameters)
    if np.any(sparsity < 1) or np.any(sparsity > sizes):
        raise ValueError("CG requires 1 <= s(N) <= N.")
    if np.any(kappa < 1):
        raise ValueError("CG requires condition number kappa(N) >= 1.")
    iterations = np.ones_like(kappa)
    mask = kappa > 1.0 + 1e-14
    root = np.sqrt(kappa[mask])
    denominator = np.log((root + 1.0) / (root - 1.0))
    iterations[mask] = np.ceil(np.log(2.0 / parameters.output_precision) / denominator)
    return sparsity * sizes * np.maximum(iterations, 1.0)


def low_rank_sample_query_proxy(
    N: np.ndarray,
    parameters: HHLCostParameters,
    *,
    rank_coefficient: float = 4.0,
    rank_exponent: float = 0.0,
    output_multiplier: np.ndarray | float = 1.0,
) -> np.ndarray:
    """Dimension-polylogarithmic low-rank/SQ proxy with explicit parameters."""
    sizes = _positive_sizes(N)
    if rank_coefficient <= 0 or not np.isfinite(rank_coefficient) or not np.isfinite(rank_exponent):
        raise ValueError("Rank parameters must be finite and rank_coefficient positive.")
    _, kappa, _ = hhl_parameter_curves(sizes, parameters)
    rank = rank_coefficient * np.power(sizes, rank_exponent)
    multiplier = np.asarray(output_multiplier, dtype=float)
    values = np.log2(sizes) ** 2 * rank**2 * kappa**4 / parameters.output_precision**2 * multiplier
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("Low-rank proxy produced invalid values.")
    return values


@dataclass(frozen=True)
class RecommendationCostParameters:
    rank_coefficient: float = 2.0
    rank_exponent: float = 0.0
    precision: float = 0.5
    precision_exponent: float = 0.0
    kappa_coefficient: float = 1.0
    kappa_exponent: float = 0.0
    norm_ratio_coefficient: float = 1.0
    norm_ratio_exponent: float = 0.0
    run_coefficient: float = 1.0
    log_power: float = 2.0
    rank_power: float = 2.0
    precision_power: float = 1.0
    kappa_power: float = 0.0
    norm_ratio_power: float = 0.0
    dimension_power: float = 0.0
    build_coefficient: float = 0.0
    build_exponent: float = 1.0
    build_log_power: float = 1.0
    repetitions: int = 1

    def __post_init__(self) -> None:
        numeric = (
            self.rank_coefficient,
            self.rank_exponent,
            self.precision,
            self.precision_exponent,
            self.kappa_coefficient,
            self.kappa_exponent,
            self.norm_ratio_coefficient,
            self.norm_ratio_exponent,
            self.run_coefficient,
            self.log_power,
            self.rank_power,
            self.precision_power,
            self.kappa_power,
            self.norm_ratio_power,
            self.dimension_power,
            self.build_coefficient,
            self.build_exponent,
            self.build_log_power,
        )
        if not all(np.isfinite(value) for value in numeric):
            raise ValueError("Recommendation cost parameters must be finite.")
        if (
            self.rank_coefficient <= 0
            or self.precision <= 0
            or self.kappa_coefficient < 1
            or self.norm_ratio_coefficient < 1
            or self.run_coefficient <= 0
        ):
            raise ValueError(
                "Rank, run coefficient and precision must be positive; kappa and norm ratio must be at least one."
            )
        if self.precision >= 1:
            raise ValueError("Recommendation precision must satisfy 0 < epsilon < 1.")
        if (
            min(
                self.precision_exponent,
                self.kappa_exponent,
                self.norm_ratio_exponent,
                self.kappa_power,
                self.norm_ratio_power,
            )
            < 0
        ):
            raise ValueError("Recommendation dependency exponents and powers must be non-negative.")
        if self.build_coefficient < 0:
            raise ValueError("build_coefficient must be non-negative.")
        if self.repetitions < 1:
            raise ValueError("repetitions must be at least one.")


def recommendation_rank_curve(
    N: np.ndarray,
    parameters: RecommendationCostParameters,
) -> np.ndarray:
    sizes = _positive_sizes(N)
    rank = parameters.rank_coefficient * np.power(sizes, parameters.rank_exponent)
    if np.any(rank < 1) or np.any(rank > sizes):
        raise ValueError("Recommendation domain requires 1 <= rank(N) <= N.")
    return rank


def recommendation_structured_cost(
    N: np.ndarray,
    parameters: RecommendationCostParameters,
) -> np.ndarray:
    """Declared structured-access runtime plus amortized data-structure construction.

    The executable model is intentionally theorem-class rather than theorem-exact:
    B(N)/K + a*N^d*log2(N)^l*r(N)^p*epsilon^(-e)*kappa(N)^c*nu(N)^u.
    It is used to expose which dependencies disappear or cancel under access alignment.
    """
    sizes = _positive_sizes(N)
    rank = recommendation_rank_curve(sizes, parameters)
    build = (
        parameters.build_coefficient
        * np.power(sizes, parameters.build_exponent)
        * np.power(np.log2(sizes), parameters.build_log_power)
        / parameters.repetitions
    )
    precision = parameters.precision * np.power(sizes, -parameters.precision_exponent)
    kappa = parameters.kappa_coefficient * np.power(sizes, parameters.kappa_exponent)
    norm_ratio = parameters.norm_ratio_coefficient * np.power(sizes, parameters.norm_ratio_exponent)
    if np.any(precision <= 0) or np.any(precision >= 1):
        raise ValueError("Recommendation precision curve must stay in (0, 1).")
    if np.any(kappa < 1) or np.any(norm_ratio < 1):
        raise ValueError("Recommendation requires kappa(D) >= 1 and nu(D) >= 1.")
    run = (
        parameters.run_coefficient
        * np.power(sizes, parameters.dimension_power)
        * np.power(np.log2(sizes), parameters.log_power)
        * np.power(rank, parameters.rank_power)
        * np.power(precision, -parameters.precision_power)
        * np.power(kappa, parameters.kappa_power)
        * np.power(norm_ratio, parameters.norm_ratio_power)
    )
    return build + run


def recommendation_explicit_access_cost(
    N: np.ndarray,
    *,
    coefficient: float = 1.0,
    dimension_power: float = 1.0,
) -> np.ndarray:
    sizes = _positive_sizes(N)
    if coefficient <= 0 or not np.isfinite(coefficient) or not np.isfinite(dimension_power):
        raise ValueError("Explicit-access parameters must be finite and coefficient positive.")
    return coefficient * np.power(sizes, dimension_power)
