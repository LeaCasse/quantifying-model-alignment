from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Sequence

import numpy as np



class RatioEvidence(str, Enum):
    EXACT = "exact"
    UPPER_BOUND = "upper_bound"
    LOWER_BOUND = "lower_bound"
    STYLIZED_ESTIMATE = "stylized_estimate"
    EMPIRICAL_ESTIMATE = "empirical_estimate"
    INDETERMINATE = "indeterminate"
    UNDEFINED = "undefined"


class BaselineSetScope(str, Enum):
    COMPLETE_UNDER_DECLARED_MODEL = "complete_under_declared_model"
    DECLARED_SUBSET = "declared_subset"
    EMPTY = "empty"


class ProblemSizeScope(str, Enum):
    ANALYTIC = "analytic"
    FINITE_GRID = "finite_grid"


@dataclass(frozen=True)
class RAAResult:
    values: np.ndarray | None
    minimizing_indices: np.ndarray | None
    ratio_evidence: RatioEvidence
    baseline_scope: BaselineSetScope
    problem_size_scope: ProblemSizeScope
    global_raa_relation: str
    baseline_ids: tuple[str, ...] = ()

    @property
    def defined(self) -> bool:
        return self.values is not None


def infer_ratio_evidence(numerator_evidence: str, denominator_evidence: str) -> RatioEvidence:
    """Infer what follows from evidence tags for a positive ratio numerator/denominator."""
    numerator = str(numerator_evidence)
    denominator = str(denominator_evidence)
    if "stylized_proxy" in (numerator, denominator):
        return RatioEvidence.STYLIZED_ESTIMATE
    if "empirical" in (numerator, denominator):
        return RatioEvidence.EMPIRICAL_ESTIMATE
    if numerator == "exact" and denominator == "exact":
        return RatioEvidence.EXACT
    upper_numerator = numerator in {"exact", "upper_bound"}
    lower_numerator = numerator in {"exact", "lower_bound"}
    upper_denominator = denominator in {"exact", "upper_bound"}
    lower_denominator = denominator in {"exact", "lower_bound"}
    is_upper = upper_numerator and lower_denominator
    is_lower = lower_numerator and upper_denominator
    if is_upper and not is_lower:
        return RatioEvidence.UPPER_BOUND
    if is_lower and not is_upper:
        return RatioEvidence.LOWER_BOUND
    return RatioEvidence.INDETERMINATE


def classify_global_raa_relation(
    ratio_evidence: RatioEvidence,
    baseline_scope: BaselineSetScope,
) -> str:
    if baseline_scope is BaselineSetScope.EMPTY or ratio_evidence is RatioEvidence.UNDEFINED:
        return "undefined"
    if baseline_scope is BaselineSetScope.COMPLETE_UNDER_DECLARED_MODEL:
        return ratio_evidence.value
    if ratio_evidence in {RatioEvidence.EXACT, RatioEvidence.UPPER_BOUND}:
        return "upper_bound_on_global_raa"
    if ratio_evidence is RatioEvidence.LOWER_BOUND:
        return "indeterminate_for_global_raa"
    return ratio_evidence.value


def evaluate_raa_result(
    aligned_quantum_cost: np.ndarray,
    admissible_aligned_classical_costs: Sequence[np.ndarray],
    *,
    baseline_ids: Sequence[str] = (),
    numerator_evidence: Sequence[str] = (),
    denominator_evidence: str = "exact",
    baseline_scope: BaselineSetScope = BaselineSetScope.DECLARED_SUBSET,
    problem_size_scope: ProblemSizeScope = ProblemSizeScope.FINITE_GRID,
) -> RAAResult:
    if not admissible_aligned_classical_costs:
        return RAAResult(
            values=None,
            minimizing_indices=None,
            ratio_evidence=RatioEvidence.UNDEFINED,
            baseline_scope=BaselineSetScope.EMPTY,
            problem_size_scope=problem_size_scope,
            global_raa_relation="undefined",
            baseline_ids=(),
        )
    if baseline_ids and len(baseline_ids) != len(admissible_aligned_classical_costs):
        raise ValueError("baseline_ids must match the number of classical baselines.")
    if numerator_evidence and len(numerator_evidence) != len(admissible_aligned_classical_costs):
        raise ValueError("numerator_evidence must match the number of classical baselines.")
    values, minimizing = robust_aligned_advantage(
        aligned_quantum_cost, admissible_aligned_classical_costs
    )
    evidences = tuple(numerator_evidence) or tuple("exact" for _ in admissible_aligned_classical_costs)
    per_baseline = [infer_ratio_evidence(e, denominator_evidence) for e in evidences]
    # A pointwise minimizer can switch. Use the weakest semantics among all candidate ratios.
    precedence = {
        RatioEvidence.EXACT: 0,
        RatioEvidence.UPPER_BOUND: 1,
        RatioEvidence.LOWER_BOUND: 2,
        RatioEvidence.EMPIRICAL_ESTIMATE: 3,
        RatioEvidence.STYLIZED_ESTIMATE: 4,
        RatioEvidence.INDETERMINATE: 5,
        RatioEvidence.UNDEFINED: 6,
    }
    ratio_evidence = max(per_baseline, key=lambda item: precedence[item])
    return RAAResult(
        values=values,
        minimizing_indices=minimizing,
        ratio_evidence=ratio_evidence,
        baseline_scope=baseline_scope,
        problem_size_scope=problem_size_scope,
        global_raa_relation=classify_global_raa_relation(ratio_evidence, baseline_scope),
        baseline_ids=tuple(baseline_ids),
    )

def _positive_finite_array(values: np.ndarray | float, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    if np.any(array <= 0):
        raise ValueError(f"{name} must contain only strictly positive values.")
    return array


def minimum_cost_ratio(
    quantum_cost: np.ndarray,
    classical_costs: Sequence[np.ndarray],
) -> np.ndarray:
    """Legacy minimum ratio without model-alignment validation.

    This helper is intentionally not called RAA: it only computes the minimum
    classical-to-quantum ratio over arrays already supplied by the caller.
    """
    q = _positive_finite_array(quantum_cost, "quantum_cost")
    if not classical_costs:
        raise ValueError("At least one classical baseline is required.")
    classical = [_positive_finite_array(cost, "classical_cost") for cost in classical_costs]
    if any(cost.shape != q.shape for cost in classical):
        raise ValueError("All cost arrays must have the same shape.")
    return np.min(np.stack(classical, axis=0), axis=0) / q


def native_advantage(classical_native_cost: np.ndarray, quantum_native_cost: np.ndarray) -> np.ndarray:
    classical = _positive_finite_array(classical_native_cost, "classical_native_cost")
    quantum = _positive_finite_array(quantum_native_cost, "quantum_native_cost")
    if classical.shape != quantum.shape:
        raise ValueError("Native cost arrays must have the same shape.")
    return classical / quantum


def aligned_advantage(classical_aligned_cost: np.ndarray, quantum_aligned_cost: np.ndarray) -> np.ndarray:
    classical = _positive_finite_array(classical_aligned_cost, "classical_aligned_cost")
    quantum = _positive_finite_array(quantum_aligned_cost, "quantum_aligned_cost")
    if classical.shape != quantum.shape:
        raise ValueError("Aligned cost arrays must have the same shape.")
    return classical / quantum


def joint_penalty(aligned_cost: np.ndarray, native_cost: np.ndarray) -> np.ndarray:
    aligned = _positive_finite_array(aligned_cost, "aligned_cost")
    native = _positive_finite_array(native_cost, "native_cost")
    if aligned.shape != native.shape:
        raise ValueError("Aligned and native cost arrays must have the same shape.")
    return aligned / native


def survival_factor(native_ratio: np.ndarray, aligned_ratio: np.ndarray) -> np.ndarray:
    native = _positive_finite_array(native_ratio, "native_ratio")
    aligned = _positive_finite_array(aligned_ratio, "aligned_ratio")
    if native.shape != aligned.shape:
        raise ValueError("Native and aligned ratio arrays must have the same shape.")
    return aligned / native


def robust_aligned_advantage(
    aligned_quantum_cost: np.ndarray,
    admissible_aligned_classical_costs: Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Return policy-aligned RAA values and the minimizing baseline indices.

    The caller must pass only classical baselines already validated as
    admissible under one declared alignment policy.
    """
    quantum = _positive_finite_array(aligned_quantum_cost, "aligned_quantum_cost")
    if not admissible_aligned_classical_costs:
        raise ValueError("At least one admissible aligned classical baseline is required.")
    classical = [
        _positive_finite_array(cost, "admissible_aligned_classical_cost")
        for cost in admissible_aligned_classical_costs
    ]
    if any(cost.shape != quantum.shape for cost in classical):
        raise ValueError("All aligned cost arrays must have the same shape.")

    ratios = np.stack([cost / quantum for cost in classical], axis=0)
    minimizing_indices = np.argmin(ratios, axis=0)
    values = np.take_along_axis(ratios, minimizing_indices[None, ...], axis=0)[0]
    return values, minimizing_indices



def verify_advantage_factorization(
    native_ratio: np.ndarray,
    aligned_ratio: np.ndarray,
    quantum_penalty: np.ndarray,
    classical_penalty: np.ndarray,
    tolerance: float = 1e-10,
) -> None:
    native = _positive_finite_array(native_ratio, "native_ratio")
    aligned = _positive_finite_array(aligned_ratio, "aligned_ratio")
    delta_q = _positive_finite_array(quantum_penalty, "quantum_penalty")
    delta_c = _positive_finite_array(classical_penalty, "classical_penalty")
    if not (native.shape == aligned.shape == delta_q.shape == delta_c.shape):
        raise ValueError("All factorization arrays must have the same shape.")
    expected = native * delta_c / delta_q
    if not np.allclose(aligned, expected, rtol=tolerance, atol=tolerance):
        raise AssertionError("Native-to-aligned factorization failed.")


def aligned_power_exponent(native_exponent: float, relative_penalty_exponent: float) -> float:
    if not math.isfinite(native_exponent) or not math.isfinite(relative_penalty_exponent):
        raise ValueError("Exponents must be finite.")
    return native_exponent - relative_penalty_exponent

def signed_penalty(quantum_penalty: float, classical_penalty: float) -> float:
    """Log penalty difference: positive means alignment hurts quantum more."""
    if quantum_penalty <= 0 or classical_penalty <= 0:
        raise ValueError("Penalties must be positive.")
    return math.log(quantum_penalty) - math.log(classical_penalty)


def dominant_penalty(penalties: Mapping[str, float]) -> str:
    if not penalties:
        return "none"
    return max(penalties, key=lambda key: abs(penalties[key]))
