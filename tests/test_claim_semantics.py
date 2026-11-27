import csv
from pathlib import Path

import numpy as np

from qmaudit.audit import aggregate_aligned_ratios, evaluate_raa_result, infer_ratio_evidence
from qmaudit.claims import classify_certification_direction, classify_claim_status
from qmaudit.enums import (
    BaselineSetScope,
    CertificationDirection,
    ClaimStatus,
    ProblemSizeScope,
    RatioEvidence,
)
from qmaudit.scientific import derive_global_proof
from qmaudit.studies.common import finite_raa_proof

ROOT = Path(__file__).resolve().parents[1]


def test_proxy_can_only_be_scenario_status():
    assert (
        classify_claim_status(
            ratio_evidence=RatioEvidence.STYLIZED_ESTIMATE,
            baseline_set_scope=BaselineSetScope.DECLARED_SUBSET,
            problem_size_scope=ProblemSizeScope.FINITE_GRID,
        )
        is ClaimStatus.STYLIZED_SCENARIO
    )


def test_empty_admissibility_is_undefined():
    assert (
        classify_claim_status(
            ratio_evidence=RatioEvidence.UNDEFINED,
            baseline_set_scope=BaselineSetScope.EMPTY,
            problem_size_scope=ProblemSizeScope.FINITE_GRID,
            admissible=False,
        )
        is ClaimStatus.UNDEFINED
    )


def test_interval_direction_rules():
    assert (
        classify_certification_direction(ratio_lower=2.0, ratio_evidence=RatioEvidence.LOWER_BOUND)
        is CertificationDirection.QUANTUM_CERTIFIED
    )
    assert (
        classify_certification_direction(ratio_upper=0.5, ratio_evidence=RatioEvidence.UPPER_BOUND)
        is CertificationDirection.CLASSICAL_CERTIFIED
    )
    assert (
        classify_certification_direction(ratio_upper=2.0, ratio_evidence=RatioEvidence.UPPER_BOUND)
        is CertificationDirection.INCONCLUSIVE
    )


def test_theorem_class_can_be_qualitative_without_numeric_ratio():
    assert (
        classify_claim_status(
            ratio_evidence=RatioEvidence.UNDEFINED,
            baseline_set_scope=BaselineSetScope.DECLARED_SUBSET,
            problem_size_scope=ProblemSizeScope.ANALYTIC,
            theorem_class=True,
        )
        is ClaimStatus.THEOREM_CLASS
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


def test_upper_witness_survives_lower_bound_and_proxy_pairs():
    result = evaluate_raa_result(
        np.array([1.0]),
        [np.array([0.9]), np.array([0.4]), np.array([0.01])],
        baseline_ids=("upper_witness", "other", "proxy"),
        numerator_evidence=("upper_bound", "lower_bound", "stylized_proxy"),
        baseline_scope=BaselineSetScope.COMPLETE_UNDER_DECLARED_MODEL,
    )
    assert result.ratio_evidence is RatioEvidence.UPPER_BOUND
    assert result.lower is None
    assert result.minimizing_indices is None
    np.testing.assert_array_equal(result.upper, [0.9])
    np.testing.assert_array_equal(result.upper_witness_indices, [0])


def test_complete_interval_keeps_both_endpoints_but_subset_only_exports_upper():
    result = evaluate_raa_result(
        np.array([1.0]),
        [np.array([2.0]), np.array([1.5])],
        numerator_evidence=("exact", "lower_bound"),
    )
    finite = finite_raa_proof(result)
    complete = derive_global_proof(finite, BaselineSetScope.COMPLETE_UNDER_DECLARED_MODEL)
    subset = derive_global_proof(finite, BaselineSetScope.DECLARED_SUBSET)
    assert (finite.lower, finite.upper) == (1.5, 2.0)
    assert (complete.lower, complete.upper) == (1.5, 2.0)
    assert (subset.lower, subset.upper) == (None, 2.0)
    assert result.global_lower is None


def test_pairwise_upper_witness_changes_with_grid_and_preserves_candidate_index():
    result = aggregate_aligned_ratios(
        [
            (None, RatioEvidence.INDETERMINATE),
            (np.array([0.5, 1.2]), RatioEvidence.UPPER_BOUND),
            (np.array([1.5, 0.8]), RatioEvidence.EXACT),
        ]
    )
    np.testing.assert_array_equal(result.upper, [0.5, 0.8])
    np.testing.assert_array_equal(result.upper_witness_indices, [1, 2])
    assert result.lower is None


def test_partial_registry_lower_bound_cannot_certify_quantum_advantage():
    assert (
        classify_certification_direction(
            ratio_lower=2.0,
            ratio_evidence=RatioEvidence.LOWER_BOUND,
            baseline_set_scope=BaselineSetScope.DECLARED_SUBSET,
        )
        is CertificationDirection.INCONCLUSIVE
    )


def test_sparse_evidence_has_no_defined_minimum():
    result = aggregate_aligned_ratios(
        [
            (np.array([2.0]), RatioEvidence.LOWER_BOUND),
            (None, RatioEvidence.INDETERMINATE),
        ]
    )
    assert result.ratio_evidence is RatioEvidence.INDETERMINATE
    assert not result.defined


def test_claim_table_keeps_bound_and_proxy_semantics():
    path = ROOT / "outputs" / "audit" / "claims.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = {row["claim_id"]: row for row in csv.DictReader(handle)}
    assert rows["hhl:full_vector"]["ratio_evidence"] == "indeterminate"
    assert rows["hhl:full_vector"]["ratio_lower_bound"] == ""
    assert rows["hhl:full_vector"]["ratio_upper_bound"] == ""
    assert rows["hhl:full_vector"]["ratio_point_estimate"] == ""
    assert rows["recommendation:matched_sample_query"]["ratio_evidence"] == "stylized_estimate"
    assert rows["recommendation:matched_sample_query"]["ratio_point_estimate"] == "128.0"


def test_hhl_state_output_remains_undefined_but_sampling_proxy_is_explicit():
    path = ROOT / "outputs" / "audit" / "claims.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = {row["claim_id"]: row for row in csv.DictReader(handle)}
    state = rows["hhl:state_output"]
    sample = rows["hhl:solution_sample"]
    assert state["ratio_evidence"] == "undefined"
    assert state["classical_model"] == ""
    assert sample["ratio_evidence"] == "stylized_estimate"
    assert sample["classical_model"] == "low_rank_sq_solution_sample_proxy"
    assert sample["task"] == "solution_sample"


def test_survival_and_fragility_signs_are_consistent():
    audit_path = ROOT / "outputs" / "audit" / "claims.csv"
    fragility_path = ROOT / "outputs" / "audit" / "fragility.csv"
    with audit_path.open(newline="", encoding="utf-8") as handle:
        audits = {row["claim_id"]: row for row in csv.DictReader(handle)}
    with fragility_path.open(newline="", encoding="utf-8") as handle:
        fragilities = {row["claim_id"]: row for row in csv.DictReader(handle)}

    checks = {
        "grover:amortized_oracle_build": "preprocessing",
        "grover:asymmetric_oracle_build": "preprocessing",
        "hhl:observable": "output",
        "hhl:k_entry": "output",
        "recommendation:matched_sample_query": "access",
    }
    assert audits["hhl:full_vector"]["survival_factor"] == ""
    assert float(fragilities["hhl:full_vector"]["output"]) < 0

    for claim_id, dimension in checks.items():
        rho = float(fragilities[claim_id][dimension])
        survival = float(audits[claim_id]["survival_factor"])
        if rho > 0:
            assert survival < 1
        elif rho < 0:
            assert survival > 1
        else:
            assert survival == 1
