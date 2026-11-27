from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .enums import BaselineSetScope, ProblemSizeScope, RatioEvidence

_RATIO_EVIDENCE_PRECEDENCE = {
    RatioEvidence.EXACT: 0,
    RatioEvidence.UPPER_BOUND: 1,
    RatioEvidence.LOWER_BOUND: 2,
    RatioEvidence.EMPIRICAL_ESTIMATE: 3,
    RatioEvidence.STYLIZED_ESTIMATE: 4,
    RatioEvidence.INDETERMINATE: 5,
    RatioEvidence.UNDEFINED: 6,
}


def weakest_ratio_evidence(evidences: Sequence[RatioEvidence]) -> RatioEvidence:
    """Return the least informative evidence class in a non-empty collection."""
    if not evidences:
        return RatioEvidence.UNDEFINED
    return max(evidences, key=_RATIO_EVIDENCE_PRECEDENCE.__getitem__)


@dataclass(frozen=True)
class RAAResult:
    """Evidence for a finite registry minimum and its relation to the global infimum.

    ``values`` carries the primary endpoint or scenario series. Only exact or
    scenario minima carry ``minimizing_indices``. An upper-bound witness is
    recorded separately, since it need not attain the true minimum.
    """

    values: np.ndarray | None
    minimizing_indices: np.ndarray | None
    ratio_evidence: RatioEvidence
    baseline_scope: BaselineSetScope
    problem_size_scope: ProblemSizeScope
    global_raa_relation: str
    baseline_ids: tuple[str, ...] = ()
    lower: np.ndarray | None = None
    upper: np.ndarray | None = None
    upper_witness_indices: np.ndarray | None = None

    @property
    def defined(self) -> bool:
        return self.values is not None

    @property
    def global_lower(self) -> np.ndarray | None:
        if self.baseline_scope is BaselineSetScope.COMPLETE_UNDER_DECLARED_MODEL:
            return self.lower
        return None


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


def _global_raa_relation(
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
    if numerator_evidence and len(numerator_evidence) != len(admissible_aligned_classical_costs):
        raise ValueError("numerator_evidence must match the number of classical baselines.")
    evidences = numerator_evidence or ("exact",) * len(admissible_aligned_classical_costs)
    return aggregate_aligned_ratios(
        [
            (
                aligned_advantage(cost, aligned_quantum_cost),
                infer_ratio_evidence(tag, denominator_evidence),
            )
            for cost, tag in zip(admissible_aligned_classical_costs, evidences, strict=True)
        ],
        baseline_ids=baseline_ids,
        baseline_scope=baseline_scope,
        problem_size_scope=problem_size_scope,
    )


def aggregate_aligned_ratios(
    pairs: Sequence[tuple[np.ndarray | None, RatioEvidence]],
    *,
    baseline_ids: Sequence[str] = (),
    baseline_scope: BaselineSetScope = BaselineSetScope.DECLARED_SUBSET,
    problem_size_scope: ProblemSizeScope = ProblemSizeScope.FINITE_GRID,
) -> RAAResult:
    """Propagate admissible pairwise evidence on one common problem-size grid.

    A pair may use its own accounting of the fixed quantum procedure under
    the shared task and resource model. All supplied pairs must already be
    admissible and address the same comparison target.
    """
    if baseline_ids and len(baseline_ids) != len(pairs):
        raise ValueError("baseline_ids must match the number of classical baselines.")
    if not pairs:
        return RAAResult(
            values=None,
            minimizing_indices=None,
            ratio_evidence=RatioEvidence.UNDEFINED,
            baseline_scope=BaselineSetScope.EMPTY,
            problem_size_scope=problem_size_scope,
            global_raa_relation="undefined",
            baseline_ids=(),
        )
    baseline_scope = BaselineSetScope.coerce(baseline_scope)
    if baseline_scope is BaselineSetScope.EMPTY:
        raise ValueError("An empty baseline scope cannot contain classical baselines.")
    lower_candidates = []
    upper_candidates = []
    scenarios = []
    shape = None
    for index, (series, evidence) in enumerate(pairs):
        if series is None:
            if evidence not in {RatioEvidence.INDETERMINATE, RatioEvidence.UNDEFINED}:
                raise ValueError("Defined pairwise evidence requires a ratio series.")
            continue
        ratios = _positive_finite_array(series, "aligned_pairwise_ratio")
        if shape is not None and ratios.shape != shape:
            raise ValueError("All aligned ratio arrays must have the same shape.")
        shape = ratios.shape
        if evidence in {RatioEvidence.EXACT, RatioEvidence.LOWER_BOUND}:
            lower_candidates.append(ratios)
        if evidence in {RatioEvidence.EXACT, RatioEvidence.UPPER_BOUND}:
            upper_candidates.append((index, ratios))
        if evidence in {RatioEvidence.EMPIRICAL_ESTIMATE, RatioEvidence.STYLIZED_ESTIMATE}:
            scenarios.append((index, ratios))

    lower = (
        np.min(np.stack(lower_candidates), axis=0) if len(lower_candidates) == len(pairs) else None
    )
    upper, witnesses = _minimum_with_indices(upper_candidates) if upper_candidates else (None, None)
    minimizing = None
    if upper is not None:
        values = upper
        ratio_evidence = RatioEvidence.UPPER_BOUND
        if lower is not None and np.array_equal(lower, upper):
            minimizing = witnesses
            ratio_evidence = RatioEvidence.EXACT
    elif lower is not None:
        values = lower
        ratio_evidence = RatioEvidence.LOWER_BOUND
    elif len(scenarios) == len(pairs):
        values, minimizing = _minimum_with_indices(scenarios)
        ratio_evidence = weakest_ratio_evidence([evidence for _, evidence in pairs])
    else:
        values = None
        ratio_evidence = RatioEvidence.INDETERMINATE

    return RAAResult(
        values=values,
        minimizing_indices=minimizing,
        ratio_evidence=ratio_evidence,
        baseline_scope=baseline_scope,
        problem_size_scope=problem_size_scope,
        global_raa_relation=_global_raa_relation(ratio_evidence, baseline_scope),
        baseline_ids=tuple(baseline_ids),
        lower=lower,
        upper=upper,
        upper_witness_indices=witnesses,
    )


def _minimum_with_indices(
    candidates: Sequence[tuple[int, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    indices, candidates_values = zip(*candidates, strict=True)
    stack = np.stack(candidates_values)
    positions = np.argmin(stack, axis=0)
    values = np.take_along_axis(stack, positions[None, ...], axis=0)[0]
    return values, np.asarray(indices)[positions]


def _positive_finite_array(values: np.ndarray | float, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    if np.any(array <= 0):
        raise ValueError(f"{name} must contain only strictly positive values.")
    return array


def _positive_pair(
    left: np.ndarray,
    right: np.ndarray,
    *,
    left_name: str,
    right_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    left_array = _positive_finite_array(left, left_name)
    right_array = _positive_finite_array(right, right_name)
    if left_array.shape != right_array.shape:
        raise ValueError(f"{left_name} and {right_name} must have the same shape.")
    return left_array, right_array


def _elementwise_ratio(
    numerator: np.ndarray,
    denominator: np.ndarray,
    *,
    numerator_name: str,
    denominator_name: str,
) -> np.ndarray:
    top, bottom = _positive_pair(
        numerator,
        denominator,
        left_name=numerator_name,
        right_name=denominator_name,
    )
    return top / bottom


def native_advantage(
    classical_native_cost: np.ndarray, quantum_native_cost: np.ndarray
) -> np.ndarray:
    return _elementwise_ratio(
        classical_native_cost,
        quantum_native_cost,
        numerator_name="classical_native_cost",
        denominator_name="quantum_native_cost",
    )


def aligned_advantage(
    classical_aligned_cost: np.ndarray, quantum_aligned_cost: np.ndarray
) -> np.ndarray:
    return _elementwise_ratio(
        classical_aligned_cost,
        quantum_aligned_cost,
        numerator_name="classical_aligned_cost",
        denominator_name="quantum_aligned_cost",
    )


def joint_penalty(aligned_cost: np.ndarray, native_cost: np.ndarray) -> np.ndarray:
    return _elementwise_ratio(
        aligned_cost,
        native_cost,
        numerator_name="aligned_cost",
        denominator_name="native_cost",
    )


def survival_factor(native_ratio: np.ndarray, aligned_ratio: np.ndarray) -> np.ndarray:
    return _elementwise_ratio(
        aligned_ratio,
        native_ratio,
        numerator_name="aligned_ratio",
        denominator_name="native_ratio",
    )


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


def conditional_penalty(cost_after: np.ndarray, cost_before: np.ndarray) -> np.ndarray:
    return _elementwise_ratio(
        cost_after,
        cost_before,
        numerator_name="cost_after",
        denominator_name="cost_before",
    )


def signed_log_penalty(quantum_penalty: np.ndarray, classical_penalty: np.ndarray) -> np.ndarray:
    quantum, classical = _positive_pair(
        quantum_penalty,
        classical_penalty,
        left_name="quantum_penalty",
        right_name="classical_penalty",
    )
    return np.log(quantum) - np.log(classical)
