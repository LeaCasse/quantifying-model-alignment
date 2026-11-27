from __future__ import annotations

from typing import Any

from .admissibility import AdmissibilityReport, AdmissibilityViolation
from .alignment import AlignmentResult
from .baselines import (
    BaselineQuery,
    BaselineSearchOutcome,
    BaselineSearchResult,
    ClaimLineage,
    RepairPlan,
)
from .canonical import content_hash
from .conversions import ConversionExecution
from .enums import (
    AlignmentDimension,
    BaselineSetScope,
    CertificationDirection,
    ClaimStatus,
    ConversionKind,
    EvidenceType,
    ProblemSizeScope,
    ProofLevel,
    RatioEvidence,
    ResourceComparisonMode,
    ResourceType,
)
from .models import AccuracySpec, ComparisonModel, PreprocessingSpec
from .resources import ScalarizationPolicy
from .scientific import CandidateAudit, ProofTuple, ScientificClaim, ScientificSummary


def _accuracy(payload: dict[str, Any]) -> AccuracySpec:
    return AccuracySpec(**payload)


def _preprocessing(payload: dict[str, Any]) -> PreprocessingSpec:
    return PreprocessingSpec(**payload)


def _model(payload: dict[str, Any]) -> ComparisonModel:
    return ComparisonModel(
        model_id=str(payload["model_id"]),
        claim_id=str(payload["claim_id"]),
        task_id=str(payload["task_id"]),
        input_type=payload["input_type"],
        oracle_type=payload["oracle_type"],
        output_type=payload["output_type"],
        access_type=payload["access_type"],
        preprocessing=_preprocessing(payload["preprocessing"]),
        accuracy=_accuracy(payload["accuracy"]),
        resource_types=tuple(payload["resource_types"]),
        cost_model_id=str(payload["cost_model_id"]),
        assumptions=tuple(payload.get("assumptions", ())),
        citations=tuple(payload.get("citations", ())),
        parameters=dict(payload.get("parameters", {})),
    )


def _conversion_execution(payload: dict[str, Any]) -> ConversionExecution:
    domain = payload["domain"]
    return ConversionExecution(
        sequence_index=int(payload["sequence_index"]),
        side=str(payload["side"]),
        conversion_id=str(payload["conversion_id"]),
        kind=ConversionKind.coerce(payload["kind"]),
        dimension=AlignmentDimension.coerce(payload["dimension"]),
        source_model=dict(payload["source_model"]),
        target_model=dict(payload["target_model"]),
        changed_fields=tuple(payload["changed_fields"]),
        cost_before=tuple(float(value) for value in payload["cost_before"]),
        cost_after=tuple(float(value) for value in payload["cost_after"]),
        cost_before_evidence=EvidenceType.coerce(payload["cost_before_evidence"]),
        cost_after_evidence=EvidenceType.coerce(payload["cost_after_evidence"]),
        conversion_evidence=EvidenceType.coerce(payload["conversion_evidence"]),
        cost_transform_id=str(payload["cost_transform_id"]),
        error_transform_id=str(payload["error_transform_id"]),
        error_before=dict(payload["error_before"]),
        error_after=dict(payload["error_after"]),
        domain_valid=bool(domain["valid"]),
        domain_message=str(domain["message"]),
        assumptions=tuple(payload["assumptions"]),
        citations=tuple(payload["citations"]),
        component_evidence=payload.get("component_evidence"),
    )


def _alignment(payload: dict[str, Any]) -> AlignmentResult:
    result = AlignmentResult(
        quantum_source=_model(payload["quantum_source"]),
        classical_source=_model(payload["classical_source"]),
        quantum_aligned=_model(payload["quantum_aligned"]),
        classical_aligned=_model(payload["classical_aligned"]),
        policy_id=str(payload["policy_id"]),
        aligned_dimensions=tuple(payload["aligned_dimensions"]),
        conversion_trace=tuple(_conversion_execution(item) for item in payload["conversion_trace"]),
        execution_complete=bool(payload["execution_complete"]),
    )
    expected = payload.get("alignment_hash")
    if expected is not None and result.to_dict()["alignment_hash"] != expected:
        raise ValueError("AlignmentResult hash mismatch while loading scientific summary.")
    return result


def _observed_parameters(value: Any) -> tuple[tuple[str, str], ...]:
    if not value:
        return ()
    if isinstance(value, list):
        return tuple((str(item[0]), str(item[1])) for item in value)
    rows: list[tuple[str, str]] = []
    for item in str(value).split(";"):
        if not item:
            continue
        key, _, observed = item.partition("=")
        rows.append((key, observed))
    return tuple(rows)


def _violation(payload: dict[str, Any]) -> AdmissibilityViolation:
    return AdmissibilityViolation(
        dimension=str(payload["dimension"]),
        quantum_value=str(payload.get("quantum_value", "")),
        classical_value=str(payload.get("classical_value", "")),
        reason=str(payload["reason"]),
        required_conversion=str(payload.get("required_conversion", "")),
        missing_cost_model_id=str(payload.get("missing_cost_model_id", "")),
        code=str(payload.get("code", "MODEL_MISMATCH")),
        category=str(payload.get("category", "admissibility")),
        domain_predicate=str(payload.get("domain_predicate", "")),
        observed_parameters=_observed_parameters(payload.get("observed_parameters")),
    )


def _admissibility(payload: dict[str, Any]) -> AdmissibilityReport:
    alignment = payload.get("alignment_result")
    return AdmissibilityReport(
        admissible=bool(payload["admissible"]),
        violations=tuple(_violation(item) for item in payload["violations"]),
        aligned_pair=None if alignment is None else _alignment(alignment),
    )


def _candidate(payload: dict[str, Any]) -> CandidateAudit:
    return CandidateAudit(
        candidate_id=str(payload["candidate_id"]),
        model=_model(payload["model"]),
        admitted=bool(payload["admitted"]),
        admissibility=_admissibility(payload["admissibility"]),
        aligned_cost=(
            None
            if payload.get("aligned_cost") is None
            else tuple(float(value) for value in payload["aligned_cost"])
        ),
        cost_evidence=payload.get("cost_evidence"),
        pairwise_ratio=(
            None
            if payload.get("pairwise_ratio") is None
            else tuple(float(value) for value in payload["pairwise_ratio"])
        ),
        pairwise_evidence=RatioEvidence.coerce(payload["pairwise_evidence"]),
    )


def _query(payload: dict[str, Any]) -> BaselineQuery:
    query = BaselineQuery(
        case_family=str(payload["case_family"]),
        task=str(payload["task"]),
        required_output=payload.get("required_output"),
        required_tags=tuple(payload.get("required_tags", ())),
    )
    expected = payload.get("query_hash")
    if expected is not None and query.query_hash != expected:
        raise ValueError("Baseline query hash mismatch while loading scientific summary.")
    return query


def _repair(payload: dict[str, Any]) -> RepairPlan:
    repair = RepairPlan(
        repair_id=str(payload["repair_id"]),
        candidate_id=str(payload["candidate_id"]),
        source_claim_id=payload.get("source_claim_id"),
        derived_claim_id=str(payload["derived_claim_id"]),
        quantum_conversions=tuple(payload["quantum_conversions"]),
        classical_conversions=tuple(payload["classical_conversions"]),
        utility_target=str(payload["utility_target"]),
        utility_preserving=bool(payload["utility_preserving"]),
        executed=bool(payload["executed"]),
        access_contract=str(payload["access_contract"]),
    )
    expected = payload.get("repair_hash")
    if expected is not None and repair.to_dict()["repair_hash"] != expected:
        raise ValueError("RepairPlan hash mismatch while loading scientific summary.")
    return repair


def _outcome(payload: dict[str, Any]) -> BaselineSearchOutcome:
    return BaselineSearchOutcome(
        candidate_id=str(payload["candidate_id"]),
        disposition=str(payload["disposition"]),
        admitted=bool(payload["admitted"]),
        direct_match=bool(payload["direct_match"]),
        rejection_dimensions=tuple(payload.get("rejection_dimensions", ())),
        repair_ids=tuple(payload.get("repair_ids", ())),
        structured_reasons=tuple(dict(item) for item in payload.get("structured_reasons", ())),
        required_conversions=tuple(payload.get("required_conversions", ())),
        executed_conversions=tuple(payload.get("executed_conversions", ())),
        missing_cost_model_ids=tuple(payload.get("missing_cost_model_ids", ())),
        domain_failures=tuple(dict(item) for item in payload.get("domain_failures", ())),
        classical_set_scope=str(payload.get("classical_set_scope", "declared_subset")),
    )


def _baseline_search(payload: dict[str, Any]) -> BaselineSearchResult:
    return BaselineSearchResult(
        registry_id=str(payload["registry_id"]),
        registry_hash=str(payload["registry_hash"]),
        query=_query(payload["query"]),
        retrieved_candidate_ids=tuple(payload["retrieved_candidate_ids"]),
        outcomes=tuple(_outcome(item) for item in payload["outcomes"]),
        repair_plans=tuple(_repair(item) for item in payload["repair_plans"]),
        coverage_status=str(payload["coverage_status"]),
        completeness_basis=str(payload["completeness_basis"]),
    )


def _lineage(payload: dict[str, Any]) -> ClaimLineage:
    return ClaimLineage(
        source_claim_id=payload.get("source_claim_id"),
        derivation_type=str(payload["derivation_type"]),
        utility_target=str(payload["utility_target"]),
        quantum_transform=tuple(payload.get("quantum_transform", ())),
        classical_transform=tuple(payload.get("classical_transform", ())),
        preserves_original_claim=bool(payload.get("preserves_original_claim", False)),
    )


def _proof(payload: dict[str, Any]) -> ProofTuple:
    return ProofTuple(
        lower=payload.get("L_Pi"),
        upper=payload.get("U_Pi"),
        point=payload.get("p"),
        tau=RatioEvidence.coerce(payload["tau"]),
        proof_level=ProofLevel.coerce(payload["proof_level"]),
        target=str(payload["target"]),
        relation=str(payload["relation"]),
    )


def _scalarization(payload: dict[str, Any] | None) -> ScalarizationPolicy | None:
    if payload is None:
        return None
    policy = ScalarizationPolicy(
        weights={
            ResourceType.coerce(key): float(value) for key, value in payload["weights"].items()
        },
        policy_id=str(payload["policy_id"]),
        description=str(payload["description"]),
        reference_scales={
            ResourceType.coerce(key): float(value)
            for key, value in payload.get("reference_scales", {}).items()
        },
        units={
            ResourceType.coerce(key): str(value) for key, value in payload.get("units", {}).items()
        },
    )
    expected = payload.get("policy_hash")
    if expected is not None and policy.to_dict()["policy_hash"] != expected:
        raise ValueError("Scalarization policy hash mismatch while loading scientific summary.")
    return policy


def _claim(payload: dict[str, Any]) -> ScientificClaim:
    semantics = payload["semantics"]
    numeric = payload["numeric_series"]
    resources = payload["resources"]
    models = payload["models"]
    claim = ScientificClaim(
        claim_id=str(payload["claim_id"]),
        case_family=str(payload["case_family"]),
        task=str(payload["task"]),
        scientific_question=str(payload["scientific_question"]),
        quantum_model=_model(models["quantum"]),
        classical_candidates=tuple(_candidate(item) for item in models["classical_candidates"]),
        baseline_set_scope=BaselineSetScope.coerce(payload["baseline_set_scope"]),
        problem_size_scope=ProblemSizeScope.coerce(payload["problem_size_scope"]),
        policy_id=str(payload["alignment_policy"]),
        parameter_scope=dict(payload["parameter_scope"]),
        finite_evidence=_proof(payload["evidence"]["finite_declared_set"]),
        global_evidence=_proof(payload["evidence"]["global_claim"]),
        finite_status=str(semantics["finite_status"]),
        asymptotic_status=str(semantics["asymptotic_status"]),
        representative_N=numeric.get("representative_N"),
        minimizing_baseline=numeric.get("minimizing_baseline"),
        quantum_cost=(
            None
            if numeric.get("quantum_cost") is None
            else tuple(float(value) for value in numeric["quantum_cost"])
        ),
        raa_series=(
            None if numeric.get("raa") is None else tuple(float(value) for value in numeric["raa"])
        ),
        native_advantage_series=(
            None
            if numeric.get("native_advantage") is None
            else tuple(float(value) for value in numeric["native_advantage"])
        ),
        survival_series=(
            None
            if numeric.get("survival_factor") is None
            else tuple(float(value) for value in numeric["survival_factor"])
        ),
        problem_sizes=tuple(float(value) for value in numeric["problem_sizes"]),
        diagnostics=dict(payload["diagnostics"]),
        resource_mode=ResourceComparisonMode.coerce(resources["comparison_mode"]),
        scalarization_policy=_scalarization(resources.get("scalarization")),
        assumptions=tuple(payload["domain_and_provenance"]["assumptions"]),
        domains=tuple(payload["domain_and_provenance"]["domains"]),
        citations=tuple(payload["domain_and_provenance"]["citations"]),
        source_hashes=dict(payload["domain_and_provenance"]["source_hashes"]),
        permitted_conclusions=tuple(semantics["permitted_conclusions"]),
        baseline_search=_baseline_search(payload["baseline_search"]),
        lineage=_lineage(payload["lineage"]),
        resource_accounting=dict(resources.get("accounting", {})),
        theorem_class=semantics["claim_status"] == ClaimStatus.THEOREM_CLASS.value,
        validated_claim_status=ClaimStatus.coerce(semantics["claim_status"]),
        validated_certification_direction=CertificationDirection.coerce(
            semantics["certification_direction"]
        ),
    )
    expected = payload.get("claim_hash")
    if expected is not None and claim.to_dict()["claim_hash"] != expected:
        raise ValueError(f"Scientific claim hash mismatch for {claim.claim_id}.")
    return claim


def scientific_summary_from_dict(payload: dict[str, Any]) -> ScientificSummary:
    raw = dict(payload)
    expected_hash = raw.pop("summary_hash", None)
    if expected_hash is not None and content_hash(raw) != expected_hash:
        raise ValueError("Scientific summary content hash mismatch.")
    claims_payload = raw["claims"]
    claims = tuple(_claim(claims_payload[key]) for key in sorted(claims_payload))
    summary = ScientificSummary(
        schema_version=str(raw["schema_version"]),
        claims=claims,
        repository_hashes=dict(raw["repository_hashes"]),
        generated_from=tuple(raw["generated_from"]),
        view_payloads={key: list(value) for key, value in raw["view_payloads"].items()},
        metadata=dict(raw["metadata"]),
    )
    if expected_hash is not None and summary.to_dict()["summary_hash"] != expected_hash:
        raise ValueError("Scientific summary round-trip hash mismatch.")
    return summary
