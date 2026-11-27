from __future__ import annotations

import csv
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from qmaudit.configuration import ConfigRegistry
from qmaudit.enums import ProofLevel
from qmaudit.project import ProjectPaths
from qmaudit.scientific import ProofTuple
from qmaudit.semantic_guards import SemanticInvariantError, validate_scientific_summary
from qmaudit.studies.recommendation import _parameter_scope
from qmaudit.summary import build_scientific_summary

ROOT = Path(__file__).resolve().parents[1]


def _summary() -> dict:
    return json.loads(
        (ROOT / "outputs" / "release" / "scientific_summary.json").read_text(encoding="utf-8")
    )


@pytest.fixture(scope="module")
def summary_object():
    return build_scientific_summary(
        ProjectPaths.from_root(ROOT),
        ConfigRegistry(ROOT),
    )


def _replace_claim(summary, claim_id: str, replacement):
    return replace(
        summary,
        claims=tuple(
            replacement if claim.claim_id == claim_id else claim for claim in summary.claims
        ),
    )


def test_every_admitted_candidate_has_executed_alignment_and_every_rejection_has_no_ratio():
    summary = _summary()
    for claim in summary["claims"].values():
        for candidate in claim["models"]["classical_candidates"]:
            alignment = candidate["admissibility"]["alignment_result"]
            if candidate["admitted"]:
                assert alignment is not None
                assert alignment["execution_complete"] is True
                assert candidate["aligned_cost"] is not None
                assert candidate["pairwise_ratio"] is not None
                for execution in alignment["conversion_trace"]:
                    assert execution["changed_fields"]
                    assert execution["cost_before"] and execution["cost_after"]
                    assert execution["cost_transform_id"]
                    assert execution["error_transform_id"]
                    assert execution["assumptions"]
                    assert execution["citations"]
                    assert execution["domain"]["valid"] is True
                    assert execution["execution_hash"]
            else:
                assert candidate["aligned_cost"] is None
                assert candidate["pairwise_ratio"] is None


def test_grover_declared_subset_exact_minima_do_not_certify_quantum_advantage():
    claims = _summary()["claims"]
    for claim_id in (
        "grover:amortized_oracle_build",
        "grover:shared_predicate_e2e",
    ):
        claim = claims[claim_id]
        assert claim["evidence"]["finite_declared_set"]["tau"] == "exact"
        assert claim["evidence"]["finite_declared_set"]["p"] > 1
        assert claim["evidence"]["global_claim"]["L_Pi"] is None
        assert claim["evidence"]["global_claim"]["tau"] == "upper_bound"
        assert claim["semantics"]["certification_direction"] == "inconclusive"


def test_hhl_full_vector_keeps_only_non_promotable_component_evidence():
    claim = _summary()["claims"]["hhl:full_vector"]
    global_proof = claim["evidence"]["global_claim"]
    assert global_proof["tau"] == "indeterminate"
    assert global_proof["L_Pi"] is None
    assert global_proof["U_Pi"] is None
    assert global_proof["p"] is None
    assert claim["numeric_series"]["quantum_cost"] is None
    assert claim["numeric_series"]["raa"] is None
    assert claim["numeric_series"]["survival_factor"] is None
    assert claim["numeric_series"]["minimizing_baseline"] is None
    assert claim["diagnostics"]["component_reference_baseline"]
    components = claim["diagnostics"]["component_evidence"]
    assert components
    assert all(item["promotable_to_claim_interval"] is False for item in components)


def test_no_proxy_is_promoted_to_certified_or_theorem_level_evidence():
    for claim in _summary()["claims"].values():
        finite = claim["evidence"]["finite_declared_set"]
        if finite["tau"] != "stylized_estimate":
            continue
        assert finite["L_Pi"] is None and finite["U_Pi"] is None
        assert claim["semantics"]["claim_status"] == "STYLIZED_SCENARIO"
        assert claim["semantics"]["certification_direction"] == "declared_scenario_only"


def test_grover_oracle_chain_and_resource_transform_are_ordered_and_executed():
    claim = _summary()["claims"]["grover:asymmetric_oracle_build"]
    candidate = claim["models"]["classical_candidates"][0]
    trace = candidate["admissibility"]["alignment_result"]["conversion_trace"]
    quantum_ids = [item["conversion_id"] for item in trace if item["side"] == "quantum"]
    assert quantum_ids == [
        "oracle:boolean_predicate->reversible_predicate",
        "oracle:reversible_predicate->phase_oracle",
        "oracle:phase_oracle->phase_or_predicate_oracle",
        "resources:native_query->end_to_end_resource",
    ]
    assert all(item["domain"]["valid"] for item in trace)
    assert all(item["cost_transform_id"] for item in trace)
    assert all(item["error_transform_id"] for item in trace)


def test_recommendation_scope_recomputes_rank_and_precision_dependence():
    config = json.loads((ROOT / "configs" / "recommendation.json").read_text())
    fixed = _parameter_scope(config)
    assert fixed["dimension_only_claim_valid"] is True
    assert set(fixed["fixed"]) == {"r", "epsilon", "kappa", "nu"}
    varied = deepcopy(config)
    varied["rank_exponent"] = 0.25
    varied["precision_exponent"] = 0.1
    scope = _parameter_scope(varied)
    assert scope["dimension_only_claim_valid"] is False
    assert scope["effective_dimension_exponent"] == 1.3


def test_all_scalar_claims_declare_a_hashed_scalarization_policy():
    for claim in _summary()["claims"].values():
        resources = claim["resources"]
        assert resources["comparison_mode"] == "scalarized"
        scalarization = resources["scalarization"]
        assert scalarization["policy_id"] == "declared_normalized_cost_unit"
        assert len(scalarization["policy_hash"]) == 64


def test_claims_csv_is_a_direct_hash_addressed_projection():
    summary = _summary()
    with (ROOT / "outputs" / "audit" / "claims.csv").open(newline="", encoding="utf-8") as handle:
        rows = {row["claim_id"]: row for row in csv.DictReader(handle)}
    assert set(rows) == set(summary["claims"])
    for claim_id, claim in summary["claims"].items():
        assert rows[claim_id]["claim_hash"] == claim["claim_hash"]


def test_fragility_is_explicitly_not_a_shapley_attribution():
    summary = _summary()
    for claim in summary["claims"].values():
        isolated = claim["diagnostics"].get("isolated_fragility", {})
        if isolated:
            assert isolated["interpretation"] == "secondary_one_factor_diagnostic"


def test_runtime_semantic_guard_rejects_declared_subset_quantum_overclaim(summary_object):
    claim = summary_object.by_id()["grover:amortized_oracle_build"]
    assert claim.finite_evidence.point is not None
    bad_claim = replace(
        claim,
        global_evidence=ProofTuple.exact(
            claim.finite_evidence.point,
            target="global_raa",
            relation="incorrect_exact_promotion",
            proof_level=ProofLevel.MODEL_EXACT,
        ),
    )
    with pytest.raises(SemanticInvariantError, match="promoted"):
        validate_scientific_summary(_replace_claim(summary_object, claim.claim_id, bad_claim))


def test_runtime_semantic_guard_rejects_hhl_full_vector_numeric_promotion(summary_object):
    claim = summary_object.by_id()["hhl:full_vector"]
    bad_claim = replace(claim, raa_series=tuple(1.0 for _ in claim.problem_sizes))
    with pytest.raises(SemanticInvariantError, match="unpropagated numeric"):
        validate_scientific_summary(_replace_claim(summary_object, claim.claim_id, bad_claim))


def test_runtime_semantic_guard_rejects_dimension_only_scope_without_fixed_rank(summary_object):
    claim = summary_object.by_id()["recommendation:matched_sample_query"]
    scope = dict(claim.parameter_scope)
    scope["fixed"] = ["epsilon"]
    bad_claim = replace(claim, parameter_scope=scope)
    with pytest.raises(SemanticInvariantError, match="fixed-parameter scope"):
        validate_scientific_summary(_replace_claim(summary_object, claim.claim_id, bad_claim))
