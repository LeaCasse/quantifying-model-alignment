import numpy as np

from qmaudit.audit import (
    BaselineSetScope,
    ProblemSizeScope,
    RatioEvidence,
    evaluate_raa_result,
    infer_ratio_evidence,
)


def test_ratio_bound_propagation():
    assert infer_ratio_evidence("exact", "exact") is RatioEvidence.EXACT
    assert infer_ratio_evidence("upper_bound", "lower_bound") is RatioEvidence.UPPER_BOUND
    assert infer_ratio_evidence("lower_bound", "upper_bound") is RatioEvidence.LOWER_BOUND
    assert infer_ratio_evidence("upper_bound", "upper_bound") is RatioEvidence.INDETERMINATE
    assert infer_ratio_evidence("stylized_proxy", "exact") is RatioEvidence.STYLIZED_ESTIMATE


def test_empty_admissible_set_is_undefined_not_infinite():
    result = evaluate_raa_result(
        np.array([1.0, 2.0]),
        [],
        problem_size_scope=ProblemSizeScope.FINITE_GRID,
    )
    assert result.defined is False
    assert result.values is None
    assert result.baseline_scope is BaselineSetScope.EMPTY
    assert result.global_raa_relation == "undefined"


def test_declared_subset_exact_minimum_is_upper_bound_on_global_raa():
    result = evaluate_raa_result(
        np.array([2.0, 4.0]),
        [np.array([8.0, 12.0]), np.array([6.0, 20.0])],
        baseline_ids=("a", "b"),
        numerator_evidence=("exact", "exact"),
        denominator_evidence="exact",
        baseline_scope=BaselineSetScope.DECLARED_SUBSET,
    )
    np.testing.assert_allclose(result.values, np.array([3.0, 3.0]))
    assert result.ratio_evidence is RatioEvidence.EXACT
    assert result.global_raa_relation == "upper_bound_on_global_raa"


def test_complete_declared_model_can_report_exact_raa():
    result = evaluate_raa_result(
        np.array([2.0]),
        [np.array([8.0])],
        baseline_ids=("optimal_classical_query_model",),
        numerator_evidence=("exact",),
        denominator_evidence="exact",
        baseline_scope=BaselineSetScope.COMPLETE_UNDER_DECLARED_MODEL,
        problem_size_scope=ProblemSizeScope.ANALYTIC,
    )
    assert result.global_raa_relation == "exact"
