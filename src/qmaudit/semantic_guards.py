from __future__ import annotations

from typing import TYPE_CHECKING

from .enums import (
    AccessType,
    BaselineSetScope,
    CertificationDirection,
    ClaimStatus,
    OutputType,
    RatioEvidence,
    ResourceComparisonMode,
)

if TYPE_CHECKING:
    from .scientific import ScientificClaim, ScientificSummary


_REQUIRED_CLAIMS = {
    "grover:amortized_oracle_build",
    "grover:asymmetric_oracle_build",
    "grover:black_box_shared",
    "grover:shared_predicate_e2e",
    "hhl:state_output",
    "hhl:solution_sample",
    "hhl:observable",
    "hhl:k_entry",
    "hhl:full_vector",
    "recommendation:theorem_class_access",
    "recommendation:matched_sample_query",
    "recommendation:shared_build_amortized",
    "recommendation:shared_build_one_shot",
}


class SemanticInvariantError(ValueError):
    """Raised when a generated claim overstates its executable evidence."""


def _fail(claim_id: str, message: str) -> None:
    raise SemanticInvariantError(f"{claim_id}: {message}")


def _validate_executed_claim(claim: ScientificClaim) -> None:
    admitted = [candidate for candidate in claim.classical_candidates if candidate.admitted]
    if claim.raa_series is not None and not admitted:
        _fail(claim.claim_id, "a numeric ratio requires at least one admitted candidate")

    for candidate in claim.classical_candidates:
        result = candidate.admissibility.alignment_result
        if not candidate.admitted:
            if candidate.pairwise_ratio is not None or candidate.aligned_cost is not None:
                _fail(claim.claim_id, "a rejected candidate carries a cost or ratio")
            continue
        if result is None or not result.execution_complete:
            _fail(claim.claim_id, "an admitted candidate lacks a completed AlignmentResult")
        if candidate.pairwise_ratio is None:
            _fail(claim.claim_id, "an admitted candidate lacks a pairwise ratio")
        for execution in result.conversion_trace:
            if not execution.domain_valid:
                _fail(claim.claim_id, f"conversion {execution.conversion_id} failed its domain")
            if not execution.changed_fields:
                _fail(claim.claim_id, f"conversion {execution.conversion_id} changed no field")
            if not execution.cost_before or not execution.cost_after:
                _fail(claim.claim_id, f"conversion {execution.conversion_id} lacks costs")
            if len(execution.cost_before) != len(claim.problem_sizes):
                _fail(claim.claim_id, f"conversion {execution.conversion_id} has a bad cost grid")
            if not execution.cost_transform_id or not execution.error_transform_id:
                _fail(claim.claim_id, f"conversion {execution.conversion_id} lacks a transform")
            if not execution.assumptions:
                _fail(claim.claim_id, f"conversion {execution.conversion_id} lacks assumptions")
            if not execution.citations:
                _fail(claim.claim_id, f"conversion {execution.conversion_id} lacks citations")

    if claim.resource_mode is ResourceComparisonMode.SCALARIZED:
        if claim.scalarization_policy is None:
            _fail(claim.claim_id, "scalarized comparison lacks a policy")
        if not claim.scalarization_policy.to_dict().get("policy_hash"):
            _fail(claim.claim_id, "scalarization policy lacks a hash")
    elif claim.raa_series is not None:
        _fail(claim.claim_id, "Pareto comparison cannot expose a scalar ratio")

    if claim.finite_evidence.tau in {
        RatioEvidence.STYLIZED_ESTIMATE,
        RatioEvidence.EMPIRICAL_ESTIMATE,
    }:
        if claim.theorem_class:
            _fail(claim.claim_id, "a proxy cannot be promoted to theorem class")
        if claim.claim_status not in {
            ClaimStatus.STYLIZED_SCENARIO,
            ClaimStatus.EMPIRICAL_SCENARIO,
        }:
            _fail(claim.claim_id, "a proxy received a certified claim status")
        if claim.certification_direction is not CertificationDirection.DECLARED_SCENARIO_ONLY:
            _fail(claim.claim_id, "a proxy received a certification direction")

    isolated = claim.diagnostics.get("isolated_fragility")
    if isolated and isolated.get("interpretation") != "secondary_one_factor_diagnostic":
        _fail(claim.claim_id, "isolated fragility must be labelled as secondary one-factor")


def _validate_baseline_search(
    claim: ScientificClaim,
    all_claims: dict[str, ScientificClaim],
) -> None:
    search = claim.baseline_search
    if len(search.registry_hash) != 64:
        _fail(claim.claim_id, "baseline registry lacks a content hash")
    candidate_by_id = {
        candidate.candidate_id: candidate for candidate in claim.classical_candidates
    }
    repairs_by_id = {repair.repair_id: repair for repair in search.repair_plans}
    if len(repairs_by_id) != len(search.repair_plans):
        _fail(claim.claim_id, "baseline search contains duplicate repair ids")

    for outcome in search.outcomes:
        candidate = candidate_by_id[outcome.candidate_id]
        if outcome.direct_match and not outcome.admitted:
            _fail(claim.claim_id, "a rejected candidate is labelled as a direct match")
        linked = [repairs_by_id[repair_id] for repair_id in outcome.repair_ids]
        if any(repair.candidate_id != outcome.candidate_id for repair in linked):
            _fail(claim.claim_id, "repair plan is linked to the wrong candidate")
        if outcome.admitted:
            result = candidate.admissibility.alignment_result
            assert result is not None
            if result.conversion_trace and not linked:
                _fail(claim.claim_id, "aligned candidate lacks a recorded repair plan")
            if not result.conversion_trace and not outcome.direct_match:
                _fail(claim.claim_id, "directly admitted candidate is not labelled as direct")
        elif any(repair.executed for repair in linked):
            _fail(claim.claim_id, "rejected candidate carries an executed repair")
        if not outcome.structured_reasons:
            _fail(claim.claim_id, "candidate outcome lacks a structured decision reason")
        if outcome.admitted and outcome.executed_conversions != tuple(
            item.conversion_id for item in candidate.admissibility.alignment_result.conversion_trace
        ):
            _fail(claim.claim_id, "candidate certificate disagrees with executed conversions")
        if outcome.admitted and outcome.executed_conversions and not outcome.required_conversions:
            _fail(claim.claim_id, "converted admission omits required conversions")
        if not outcome.admitted and not (
            outcome.structured_reasons or outcome.missing_cost_model_ids or outcome.domain_failures
        ):
            _fail(claim.claim_id, "rejected candidate lacks a structured failure certificate")

    for repair in search.repair_plans:
        if repair.candidate_id not in candidate_by_id:
            _fail(claim.claim_id, "repair plan targets a non-retrieved candidate")
        if repair.derived_claim_id != claim.claim_id:
            _fail(claim.claim_id, "repair plan points to the wrong derived claim")
        if repair.executed and not candidate_by_id[repair.candidate_id].admitted:
            _fail(claim.claim_id, "executed repair did not produce an admitted candidate")
        if not repair.utility_target.strip() or not repair.access_contract.strip():
            _fail(claim.claim_id, "repair plan lacks a utility or access contract")

    if claim.baseline_set_scope is BaselineSetScope.EMPTY:
        if search.coverage_status != "registry_relative_empty":
            _fail(claim.claim_id, "empty baseline scope is not registry-qualified")
        if search.admitted_ids:
            _fail(claim.claim_id, "registry-relative empty search contains an admission")
    if search.coverage_status == "registry_relative_empty" and search.admitted_ids:
        _fail(claim.claim_id, "registry-relative empty search contains an admission")
    if (
        claim.baseline_set_scope is BaselineSetScope.COMPLETE_UNDER_DECLARED_MODEL
        and search.coverage_status != "complete_under_declared_model"
    ):
        _fail(claim.claim_id, "complete declared model lacks matching search coverage")

    source = claim.lineage.source_claim_id
    if source is not None and source not in all_claims:
        _fail(claim.claim_id, f"lineage source claim {source} does not exist")
    if source is not None and claim.lineage.preserves_original_claim:
        _fail(
            claim.claim_id, "derived claim is incorrectly marked as preserving the original claim"
        )


def _validate_conditional_sensitivity(claim: ScientificClaim) -> None:
    diagnostic = claim.diagnostics.get("conditional_sensitivity")
    if not isinstance(diagnostic, dict):
        _fail(claim.claim_id, "conditional sensitivity diagnostic is missing")
    status = diagnostic.get("status")
    if status != "computed":
        if (
            any(candidate.admitted for candidate in claim.classical_candidates)
            and not claim.theorem_class
            and claim.problem_sizes
        ):
            _fail(claim.claim_id, "admitted numeric claim lacks conditional sensitivity")
        return
    selected_id = diagnostic.get("candidate_id")
    selected = next(
        (
            candidate
            for candidate in claim.classical_candidates
            if candidate.candidate_id == selected_id
        ),
        None,
    )
    if selected is None or not selected.admitted:
        _fail(claim.claim_id, "conditional sensitivity selects a non-admitted candidate")
    result = selected.admissibility.alignment_result
    assert result is not None
    expected_factors = [
        f"{item.sequence_index}:{item.side}:{item.conversion_id}"
        for item in result.conversion_trace
    ]
    if diagnostic.get("active_factor_ids") != expected_factors:
        _fail(claim.claim_id, "conditional sensitivity does not match the executed trace")
    efficiency = diagnostic.get("efficiency_check", {})
    if not efficiency.get("passed"):
        _fail(claim.claim_id, "canonical conditional margins fail telescoping efficiency")
    if abs(float(efficiency.get("residual", 1.0))) > float(efficiency.get("tolerance", 0.0)):
        _fail(claim.claim_id, "conditional sensitivity has a non-zero efficiency residual")
    valid_count = int(diagnostic.get("valid_coalition_count", -1))
    invalid_count = int(diagnostic.get("invalid_coalition_count", -1))
    if valid_count < 1 or invalid_count < 0:
        _fail(claim.claim_id, "conditional coalition counts are invalid")
    if bool(diagnostic.get("complete_power_set")) != (invalid_count == 0):
        _fail(claim.claim_id, "complete-power-set flag disagrees with coalition validity")
    for row in diagnostic.get("conditional_extrema", []):
        lower = float(row["rho_min"])
        upper = float(row["rho_max"])
        spread = float(row["order_context_spread"])
        if lower > upper or abs((upper - lower) - spread) > 1e-10:
            _fail(claim.claim_id, "conditional extrema or order/context spread are inconsistent")
    singleton = diagnostic.get("additive_singleton", {})
    if singleton.get("interpretation") != "secondary_one_factor_diagnostic":
        _fail(claim.claim_id, "singleton diagnostic is not explicitly secondary")
    gate = diagnostic.get("cooperative_attribution_gate", {})
    if gate.get("enabled"):
        _fail(claim.claim_id, "cooperative attribution is enabled without a release proof")


def _validate_resource_accounting(claim: ScientificClaim) -> None:
    accounting = claim.resource_accounting
    if not accounting:
        _fail(claim.claim_id, "resource accounting contract is missing")
    if accounting.get("hardware_scalar_cost_certified") is not False:
        _fail(claim.claim_id, "an uncalibrated hardware scalar cost was certified")
    if claim.scalarization_policy is not None:
        policy = claim.scalarization_policy.to_dict()
        if not policy.get("dimensionless_output"):
            _fail(claim.claim_id, "scalarization output is not explicitly dimensionless")
        if set(policy.get("weights", {})) != set(policy.get("units", {})):
            _fail(claim.claim_id, "scalarization weights and units use different axes")
        if set(policy.get("weights", {})) != set(policy.get("reference_scales", {})):
            _fail(claim.claim_id, "scalarization lacks reference scales for an active axis")
    if accounting.get("idealized_qram_present"):
        if accounting.get("end_to_end_certification_allowed"):
            _fail(claim.claim_id, "idealized QRAM was allowed to certify end-to-end cost")
        for pair in accounting.get("aligned_pairs", []):
            quantum = pair["quantum"]
            if (
                quantum["technology_model"] == "idealized_qram"
                and quantum["certification_ceiling"] != "query_level"
            ):
                _fail(claim.claim_id, "idealized QRAM exceeds its query-level ceiling")
    if accounting.get("fault_tolerant_placeholder_present") and any(
        value is not None
        for value in (claim.quantum_cost, claim.raa_series, claim.global_evidence.point)
    ):
        _fail(claim.claim_id, "unknown fault-tolerant placeholder supports a numeric claim")


def _validate_grover(claims: dict[str, ScientificClaim]) -> None:
    expected_scopes = {
        "grover:black_box_shared": BaselineSetScope.COMPLETE_UNDER_DECLARED_MODEL,
        "grover:shared_predicate_e2e": BaselineSetScope.DECLARED_SUBSET,
        "grover:asymmetric_oracle_build": BaselineSetScope.DECLARED_SUBSET,
        "grover:amortized_oracle_build": BaselineSetScope.DECLARED_SUBSET,
    }
    for claim_id, scope in expected_scopes.items():
        claim = claims[claim_id]
        if claim.baseline_set_scope is not scope:
            _fail(claim_id, "unexpected classical-baseline scope")
        if not claim.finite_status or not claim.asymptotic_status:
            _fail(claim_id, "finite and asymptotic statuses must both be explicit")
        gap = float(claim.parameter_scope["asymptotic_exponent_gap"])
        expected = "quantum_advantage" if gap > 0 else "classical_advantage" if gap < 0 else "tie"
        if claim.asymptotic_status != expected:
            _fail(claim_id, "asymptotic status disagrees with the exponent gap")

    for claim_id in (
        "grover:shared_predicate_e2e",
        "grover:amortized_oracle_build",
    ):
        claim = claims[claim_id]
        if claim.finite_evidence.point is not None and claim.finite_evidence.point > 1:
            if claim.global_evidence.lower is not None:
                _fail(claim_id, "declared-subset minimum was promoted to a global lower bound")
            if claim.certification_direction is CertificationDirection.QUANTUM_CERTIFIED:
                _fail(claim_id, "declared-subset minimum was promoted to quantum certification")


def _validate_hhl(claims: dict[str, ScientificClaim]) -> None:
    expected_outputs = {
        "hhl:solution_sample": OutputType.SAMPLE,
        "hhl:observable": OutputType.CLASSICAL_SCALAR,
        "hhl:k_entry": OutputType.CLASSICAL_VECTOR_K,
        "hhl:full_vector": OutputType.FULL_CLASSICAL_VECTOR,
    }
    for claim_id, output in expected_outputs.items():
        claim = claims[claim_id]
        for candidate in claim.classical_candidates:
            if not candidate.admitted:
                continue
            result = candidate.admissibility.alignment_result
            assert result is not None
            if result.quantum_aligned.output_type is not output:
                _fail(claim_id, f"aligned quantum output is not {output.value}")
            if result.classical_aligned.output_type is not output:
                _fail(claim_id, f"aligned classical output is not {output.value}")

    state = claims["hhl:state_output"]
    if state.global_evidence.tau is not RatioEvidence.UNDEFINED or any(
        candidate.admitted for candidate in state.classical_candidates
    ):
        _fail(state.claim_id, "native state-output claim must remain undefined without a baseline")
    if state.finite_status != "no_same_output_baseline_in_declared_registry":
        _fail(state.claim_id, "native state-output absence is not registry-qualified")
    if state.baseline_search.coverage_status != "registry_relative_empty":
        _fail(state.claim_id, "native state-output search is not registry-relative empty")
    if not state.baseline_search.retrieved_candidate_ids:
        _fail(state.claim_id, "native state-output search did not record tested candidates")

    full = claims["hhl:full_vector"]
    if full.global_evidence.tau is not RatioEvidence.INDETERMINATE:
        _fail(full.claim_id, "full-vector evidence must remain indeterminate")
    if any(
        value is not None
        for value in (
            full.global_evidence.lower,
            full.global_evidence.upper,
            full.global_evidence.point,
            full.quantum_cost,
            full.raa_series,
            full.survival_series,
            full.minimizing_baseline,
        )
    ):
        _fail(full.claim_id, "full-vector claim exposes an unpropagated numeric quantity")
    components = full.diagnostics.get("component_evidence", [])
    if not components or any(item.get("promotable_to_claim_interval") for item in components):
        _fail(full.claim_id, "full-vector component evidence was promoted or omitted")

    for claim_id in ("hhl:solution_sample", "hhl:observable", "hhl:k_entry"):
        claim = claims[claim_id]
        if claim.finite_evidence.tau is not RatioEvidence.STYLIZED_ESTIMATE:
            _fail(claim_id, "numeric HHL output comparisons must remain stylized proxies")

    for claim_id in ("hhl:solution_sample", "hhl:observable", "hhl:k_entry", "hhl:full_vector"):
        claim = claims[claim_id]
        if claim.lineage.source_claim_id != "hhl:state_output":
            _fail(claim_id, "derived HHL output lacks state-output lineage")
        if claim.lineage.preserves_original_claim:
            _fail(claim_id, "derived HHL output silently replaces the native state claim")
        if not claim.baseline_search.repair_plans:
            _fail(claim_id, "derived HHL output lacks an executed repair record")


def _validate_recommendation(claims: dict[str, ScientificClaim]) -> None:
    for claim_id, claim in claims.items():
        if not claim_id.startswith("recommendation:"):
            continue
        scope = claim.parameter_scope
        scalings = scope.get("parameter_scalings", {})
        scaling_names = set(scalings)
        expected_names = {"D", "r", "epsilon", "kappa", "nu"}
        if scaling_names != expected_names:
            _fail(claim_id, "recommendation scope omits a locked parameter dependency")
        quantum_powers = scope.get("quantum_cost_powers", {})
        classical_powers = scope.get("classical_cost_powers", {})
        if set(quantum_powers) != expected_names or set(classical_powers) != expected_names:
            _fail(claim_id, "recommendation scope omits parameter cost powers")
        exponents = {
            name: float(payload["dimension_exponent"]) for name, payload in scalings.items()
        }
        gaps = {
            name: float(classical_powers[name]) - float(quantum_powers[name])
            for name in expected_names
        }
        expected_fixed = {name for name in expected_names - {"D"} if exponents[name] == 0.0}
        expected_cancelled = {
            name for name in expected_names - {"D"} if exponents[name] != 0.0 and gaps[name] == 0.0
        }
        expected_uncancelled = {
            name for name in expected_names - {"D"} if exponents[name] != 0.0 and gaps[name] != 0.0
        }
        expected_varied = {name for name in expected_names if exponents[name] != 0.0}
        expected_effective = sum(gaps[name] * exponents[name] for name in expected_names)
        if set(scope.get("fixed", [])) != expected_fixed:
            _fail(claim_id, "fixed-parameter scope disagrees with declared scalings")
        if set(scope.get("cancelled_varying", [])) != expected_cancelled:
            _fail(claim_id, "cancelled dependencies disagree with declared cost powers")
        if set(scope.get("uncancelled_varying", [])) != expected_uncancelled:
            _fail(claim_id, "uncancelled dependencies disagree with declared cost powers")
        if set(scope.get("varied", [])) != expected_varied:
            _fail(claim_id, "varied-parameter scope disagrees with declared scalings")
        if abs(float(scope.get("effective_dimension_exponent")) - expected_effective) > 1e-12:
            _fail(claim_id, "effective dimension exponent was not recomputed")
        if bool(scope.get("dimension_only_claim_valid")) != (not expected_uncancelled):
            _fail(claim_id, "dimension-only validity disagrees with uncancelled dependencies")
        if expected_uncancelled and claim.asymptotic_status == "ratio_constant_in_dimension":
            _fail(claim_id, "varying uncancelled dependencies were ignored")

        outcomes = {item.candidate_id: item for item in claim.baseline_search.outcomes}
        candidate_by_id = {item.candidate_id: item for item in claim.classical_candidates}
        explicit_ids = {
            candidate_id
            for candidate_id, candidate in candidate_by_id.items()
            if candidate.model.access_type is AccessType.EXPLICIT
        }
        sample_query_ids = {
            candidate_id
            for candidate_id, candidate in candidate_by_id.items()
            if candidate.model.access_type is AccessType.SAMPLE_QUERY
        }
        if not explicit_ids or not sample_query_ids:
            _fail(claim_id, "recommendation search lacks explicit and sample/query candidates")
        if not any(outcomes[candidate_id].admitted for candidate_id in sample_query_ids):
            _fail(claim_id, "no sample/query baseline was admitted")
        for candidate_id in explicit_ids:
            outcome = outcomes[candidate_id]
            if outcome.admitted:
                candidate = candidate_by_id[candidate_id]
                result = candidate.admissibility.alignment_result
                assert result is not None
                dimensions = {item.dimension.value for item in result.conversion_trace}
                if not {"input", "access"}.issubset(dimensions):
                    _fail(
                        claim_id,
                        "explicit-access admission lacks executed input/access construction",
                    )
            elif not outcome.rejection_dimensions:
                _fail(claim_id, "explicit-access rejection lacks mismatch dimensions")

    theorem = claims["recommendation:theorem_class_access"]
    if not theorem.theorem_class:
        _fail(theorem.claim_id, "access theorem claim lost theorem-class status")
    if any(
        value is not None
        for value in (theorem.raa_series, theorem.quantum_cost, theorem.survival_series)
    ):
        _fail(theorem.claim_id, "qualitative access theorem carries a numeric series")


def validate_scientific_summary(summary: ScientificSummary) -> None:
    """Fail the build if any case-specific semantic invariant is violated."""

    claims = summary.by_id()
    missing = sorted(_REQUIRED_CLAIMS - set(claims))
    if missing:
        raise SemanticInvariantError(f"Missing required scientific claims: {missing}")
    for claim in claims.values():
        _validate_executed_claim(claim)
        _validate_baseline_search(claim, claims)
        _validate_conditional_sensitivity(claim)
        _validate_resource_accounting(claim)
    _validate_grover(claims)
    _validate_hhl(claims)
    _validate_recommendation(claims)
