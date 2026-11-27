from __future__ import annotations

from typing import Any

import numpy as np

from .configuration import ConfigRegistry
from .cost_registry import build_default_cost_registry
from .io import write_csv, write_json, write_text
from .project import ProjectPaths
from .proof_obligations import build_alignment_soundness_report, hhl_total_interval_gate
from .resources import build_resource_model_registry
from .scientific import ScientificClaim, ScientificSummary

FRAGILITY_DIMENSIONS = (
    "input",
    "oracle",
    "output",
    "access",
    "preprocessing",
    "resources",
    "accuracy",
    "failure_probability",
)


def _write_case_views(project: ProjectPaths, summary: ScientificSummary) -> None:
    for relative, rows in summary.view_payloads.items():
        path = project.root / relative
        if project.cases not in path.parents:
            raise ValueError(f"Canonical case view points outside outputs/cases: {relative}")
        write_csv(path, rows)


def _fragility_row(claim: ScientificClaim) -> dict[str, Any]:
    isolated = claim.diagnostics.get("isolated_fragility", {})
    row: dict[str, Any] = {"claim_id": claim.claim_id}
    for dimension in FRAGILITY_DIMENSIONS:
        value = isolated.get(dimension)
        row[dimension] = np.nan if value is None else float(value)
    return row


def _write_fragility_status(project: ProjectPaths, rows: list[dict[str, Any]]) -> None:
    status_rows = []
    for row in rows:
        claim_id = row["claim_id"]
        for dimension in FRAGILITY_DIMENSIONS:
            value = row.get(dimension)
            finite = isinstance(value, float) and np.isfinite(value)
            status_rows.append(
                {
                    "claim_id": claim_id,
                    "dimension": dimension,
                    "value": value if finite else "",
                    "status": (
                        "finite"
                        if finite
                        else "undefined_admissibility"
                        if claim_id == "hhl:state_output"
                        else "not_isolated"
                    ),
                    "diagnostic_type": "secondary_one_factor_diagnostic",
                }
            )
    write_csv(project.audit / "fragility_status.csv", status_rows)


def _write_conditional_sensitivity_views(project: ProjectPaths, summary: ScientificSummary) -> None:
    extrema_rows: list[dict[str, Any]] = []
    coalition_rows: list[dict[str, Any]] = []
    status_rows: list[dict[str, Any]] = []
    for claim in summary.claims:
        diagnostic = claim.diagnostics.get("conditional_sensitivity", {})
        status = str(diagnostic.get("status", "missing"))
        status_rows.append(
            {
                "claim_id": claim.claim_id,
                "status": status,
                "candidate_id": diagnostic.get("candidate_id", ""),
                "active_factor_count": len(diagnostic.get("active_factor_ids", ())),
                "valid_coalition_count": diagnostic.get("valid_coalition_count", ""),
                "invalid_coalition_count": diagnostic.get("invalid_coalition_count", ""),
                "complete_power_set": diagnostic.get("complete_power_set", ""),
                "efficiency_passed": diagnostic.get("efficiency_check", {}).get("passed", ""),
            }
        )
        if status != "computed":
            continue
        canonical = {
            row["factor_id"]: row["rho_canonical_path"] for row in diagnostic["canonical_path"]
        }
        singleton = {
            row["factor_id"]: row["rho_singleton"]
            for row in diagnostic["additive_singleton"]["rows"]
        }
        for row in diagnostic["conditional_extrema"]:
            extrema_rows.append(
                {
                    "claim_id": claim.claim_id,
                    "candidate_id": diagnostic["candidate_id"],
                    "representative_problem_size": diagnostic["representative_problem_size"],
                    **row,
                    "rho_canonical_path": canonical.get(row["factor_id"], ""),
                    "rho_singleton": singleton.get(row["factor_id"], ""),
                    "valid_context_count": row["valid_context_count"],
                    "maximum_order_context_spread_over_grid": row[
                        "maximum_order_context_spread_over_grid"
                    ],
                    "problem_size_at_maximum_spread": row["problem_size_at_maximum_spread"],
                    "sign_stable_over_grid": row["sign_stable_over_grid"],
                    "sign_convention": diagnostic["sign_convention"],
                }
            )
        for coalition_key, coalition in diagnostic["coalitions"].items():
            log_series = coalition.get("log_penalty_series")
            representative = (
                "" if log_series is None else log_series[int(diagnostic["representative_index"])]
            )
            coalition_rows.append(
                {
                    "claim_id": claim.claim_id,
                    "candidate_id": diagnostic["candidate_id"],
                    "coalition_key": coalition_key,
                    "factor_ids": ";".join(coalition["factor_ids"]),
                    "valid": coalition["valid"],
                    "log_penalty_at_reference": representative,
                    "failure_reason": coalition.get("failure_reason", ""),
                }
            )
    write_csv(project.audit / "conditional_sensitivity_status.csv", status_rows)
    write_csv(project.audit / "conditional_fragility_extrema.csv", extrema_rows)
    write_csv(project.audit / "conditional_coalitions.csv", coalition_rows)


def _write_candidate_certificates(project: ProjectPaths, summary: ScientificSummary) -> None:
    certificates: list[dict[str, Any]] = []
    flat_rows: list[dict[str, Any]] = []
    candidates_by_claim = {
        claim.claim_id: {
            candidate.candidate_id: candidate for candidate in claim.classical_candidates
        }
        for claim in summary.claims
    }
    for claim in summary.claims:
        search = claim.baseline_search
        for outcome in search.outcomes:
            candidate = candidates_by_claim[claim.claim_id][outcome.candidate_id]
            payload = {
                "claim_id": claim.claim_id,
                "candidate_id": outcome.candidate_id,
                "retrieval_basis": {
                    "registry_id": search.registry_id,
                    "registry_hash": search.registry_hash,
                    "query": search.query.to_dict(),
                },
                "decision": outcome.to_dict()["decision"],
                "reasons": list(outcome.structured_reasons),
                "required_conversions": list(outcome.required_conversions),
                "executed_conversions": list(outcome.executed_conversions),
                "missing_cost_model_ids": list(outcome.missing_cost_model_ids),
                "domain_failures": list(outcome.domain_failures),
                "classical_set_scope": outcome.classical_set_scope,
                "proof_eligibility": {
                    "ratio_defined": candidate.pairwise_ratio is not None,
                    "pairwise_evidence": candidate.pairwise_evidence.value,
                    "cost_defined": candidate.aligned_cost is not None,
                },
            }
            certificates.append(payload)
            flat_rows.append(
                {
                    "claim_id": claim.claim_id,
                    "candidate_id": outcome.candidate_id,
                    "decision": payload["decision"],
                    "reason_codes": ";".join(
                        str(reason.get("code", "")) for reason in outcome.structured_reasons
                    ),
                    "required_conversions": ";".join(outcome.required_conversions),
                    "executed_conversions": ";".join(outcome.executed_conversions),
                    "missing_cost_model_ids": ";".join(outcome.missing_cost_model_ids),
                    "domain_failure_count": len(outcome.domain_failures),
                    "classical_set_scope": outcome.classical_set_scope,
                    "ratio_defined": candidate.pairwise_ratio is not None,
                    "pairwise_evidence": candidate.pairwise_evidence.value,
                }
            )
    write_json(project.audit / "candidate_certificates.json", {"certificates": certificates})
    write_csv(project.audit / "candidate_certificates.csv", flat_rows)


def _write_candidate_views(project: ProjectPaths, summary: ScientificSummary) -> None:
    admitted_rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    execution_rows: list[dict[str, Any]] = []
    for claim in summary.claims:
        for candidate in claim.classical_candidates:
            base = {
                "claim_id": claim.claim_id,
                "candidate_id": candidate.candidate_id,
                "model_id": candidate.model.model_id,
                "policy_id": claim.policy_id,
                "admitted": candidate.admitted,
                "pairwise_evidence": candidate.pairwise_evidence.value,
                "cost_evidence": candidate.cost_evidence or "",
            }
            if candidate.admitted:
                result = candidate.admissibility.alignment_result
                assert result is not None
                admitted_rows.append(
                    {
                        **base,
                        "alignment_hash": result.to_dict()["alignment_hash"],
                        "executed_conversion_count": len(result.conversion_trace),
                        "aligned_quantum_model": result.quantum_aligned.model_id,
                        "aligned_classical_model": result.classical_aligned.model_id,
                    }
                )
                for execution in result.conversion_trace:
                    payload = execution.to_dict()
                    execution_rows.append(
                        {
                            "claim_id": claim.claim_id,
                            "candidate_id": candidate.candidate_id,
                            "sequence_index": execution.sequence_index,
                            "side": execution.side,
                            "conversion_id": execution.conversion_id,
                            "kind": execution.kind.value,
                            "dimension": execution.dimension.value,
                            "cost_transform_id": execution.cost_transform_id,
                            "error_transform_id": execution.error_transform_id,
                            "cost_before_at_reference": execution.cost_before[-1],
                            "cost_after_at_reference": execution.cost_after[-1],
                            "cost_before_evidence": execution.cost_before_evidence.value,
                            "cost_after_evidence": execution.cost_after_evidence.value,
                            "conversion_evidence": execution.conversion_evidence.value,
                            "domain_valid": execution.domain_valid,
                            "execution_hash": payload["execution_hash"],
                        }
                    )
            else:
                for violation in candidate.admissibility.violations:
                    rejected_rows.append(
                        {
                            **base,
                            **violation.to_row(
                                quantum_model_id=claim.quantum_model.model_id,
                                classical_model_id=candidate.model.model_id,
                                policy_id=claim.policy_id,
                            ),
                        }
                    )
    write_csv(project.audit / "admissibility_candidates.csv", admitted_rows)
    write_csv(project.audit / "admissibility_rejections.csv", rejected_rows)
    write_csv(project.audit / "alignment_executions.csv", execution_rows)


def _write_baseline_search_views(project: ProjectPaths, summary: ScientificSummary) -> None:
    registry_payload = summary.metadata.get("baseline_registry")
    if not isinstance(registry_payload, dict):
        raise ValueError("Scientific summary lacks the canonical baseline registry.")
    write_json(project.registry / "baseline_registry.json", registry_payload)

    search_rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    repair_rows: list[dict[str, Any]] = []
    repair_route_rows: list[dict[str, Any]] = []
    lineage_rows: list[dict[str, Any]] = []
    claims_by_id = {claim.claim_id: claim for claim in summary.claims}
    derived_route_counts: dict[str, int] = {}
    for derived_claim in summary.claims:
        source_claim_id = derived_claim.lineage.source_claim_id
        if source_claim_id is not None:
            derived_route_counts[source_claim_id] = derived_route_counts.get(
                source_claim_id, 0
            ) + len(derived_claim.baseline_search.repair_plans)
    for claim in summary.claims:
        search = claim.baseline_search
        query_payload = search.query.to_dict()
        coverage_rows.append(
            {
                "claim_id": claim.claim_id,
                "registry_id": search.registry_id,
                "query_hash": search.query.query_hash,
                "retrieved_count": len(search.retrieved_candidate_ids),
                "admitted_count": len(search.admitted_ids),
                "rejected_count": len(search.rejected_ids),
                "repair_count": len(search.repair_plans),
                "derived_repair_route_count": derived_route_counts.get(claim.claim_id, 0),
                "coverage_status": search.coverage_status,
                "completeness_basis": search.completeness_basis,
            }
        )
        for outcome in search.outcomes:
            search_rows.append(
                {
                    "claim_id": claim.claim_id,
                    "registry_id": search.registry_id,
                    "registry_hash": search.registry_hash,
                    "query_hash": search.query.query_hash,
                    "case_family": query_payload["case_family"],
                    "task": query_payload["task"],
                    "required_output": query_payload["required_output"] or "",
                    "required_tags": ";".join(query_payload["required_tags"]),
                    "candidate_id": outcome.candidate_id,
                    "decision": outcome.to_dict()["decision"],
                    "disposition": outcome.disposition,
                    "admitted": outcome.admitted,
                    "direct_match": outcome.direct_match,
                    "rejection_dimensions": ";".join(outcome.rejection_dimensions),
                    "reason_codes": ";".join(
                        str(reason.get("code", "")) for reason in outcome.structured_reasons
                    ),
                    "required_conversions": ";".join(outcome.required_conversions),
                    "executed_conversions": ";".join(outcome.executed_conversions),
                    "missing_cost_model_ids": ";".join(outcome.missing_cost_model_ids),
                    "domain_failure_count": len(outcome.domain_failures),
                    "classical_set_scope": outcome.classical_set_scope,
                    "repair_ids": ";".join(outcome.repair_ids),
                    "coverage_status": search.coverage_status,
                    "completeness_basis": search.completeness_basis,
                }
            )
        for repair in search.repair_plans:
            payload = repair.to_dict()
            repair_rows.append(
                {
                    "claim_id": claim.claim_id,
                    "repair_id": repair.repair_id,
                    "repair_hash": payload["repair_hash"],
                    "candidate_id": repair.candidate_id,
                    "source_claim_id": repair.source_claim_id or "",
                    "derived_claim_id": repair.derived_claim_id,
                    "quantum_conversions": ";".join(repair.quantum_conversions),
                    "classical_conversions": ";".join(repair.classical_conversions),
                    "utility_target": repair.utility_target,
                    "utility_preserving": repair.utility_preserving,
                    "executed": repair.executed,
                    "access_contract": repair.access_contract,
                }
            )
        if claim.lineage.source_claim_id is not None:
            source_claim = claims_by_id[claim.lineage.source_claim_id]
            for repair in search.repair_plans:
                repair_route_rows.append(
                    {
                        "source_claim_id": claim.lineage.source_claim_id,
                        "source_coverage_status": source_claim.baseline_search.coverage_status,
                        "derived_claim_id": claim.claim_id,
                        "candidate_id": repair.candidate_id,
                        "repair_id": repair.repair_id,
                        "utility_target": repair.utility_target,
                        "quantum_conversions": ";".join(repair.quantum_conversions),
                        "classical_conversions": ";".join(repair.classical_conversions),
                        "access_contract": repair.access_contract,
                        "executed": repair.executed,
                        "derived_candidate_admitted": repair.candidate_id in search.admitted_ids,
                        "derived_finite_status": claim.finite_status,
                    }
                )
        lineage = claim.lineage.to_dict()
        lineage_rows.append(
            {
                "claim_id": claim.claim_id,
                "source_claim_id": lineage["source_claim_id"] or "",
                "derivation_type": lineage["derivation_type"],
                "utility_target": lineage["utility_target"],
                "quantum_transform": ";".join(lineage["quantum_transform"]),
                "classical_transform": ";".join(lineage["classical_transform"]),
                "preserves_original_claim": lineage["preserves_original_claim"],
            }
        )

    write_csv(project.audit / "baseline_search.csv", search_rows)
    write_csv(project.audit / "baseline_coverage.csv", coverage_rows)
    write_csv(project.audit / "repair_plans.csv", repair_rows)
    write_csv(project.audit / "repair_routes.csv", repair_route_rows)
    write_csv(project.audit / "claim_lineage.csv", lineage_rows)


def _write_resource_accounting_views(project: ProjectPaths, summary: ScientificSummary) -> None:
    registry = summary.metadata.get("resource_model_registry")
    if not isinstance(registry, dict):
        raise ValueError("Scientific summary lacks the resource model registry.")
    write_json(project.registry / "resource_model_registry.json", registry)
    rows: list[dict[str, Any]] = []
    claim_rows: list[dict[str, Any]] = []
    for claim in summary.claims:
        accounting = claim.resource_accounting
        claim_rows.append(
            {
                "claim_id": claim.claim_id,
                "idealized_qram_present": accounting["idealized_qram_present"],
                "fault_tolerant_placeholder_present": accounting[
                    "fault_tolerant_placeholder_present"
                ],
                "end_to_end_certification_allowed": accounting["end_to_end_certification_allowed"],
                "hardware_scalar_cost_certified": accounting["hardware_scalar_cost_certified"],
                "comparison_mode": claim.resource_mode.value,
                "scalarization_policy_id": (
                    ""
                    if claim.scalarization_policy is None
                    else claim.scalarization_policy.policy_id
                ),
            }
        )
        source = accounting["quantum_source"]
        rows.append(
            {
                "claim_id": claim.claim_id,
                "role": "quantum_source",
                "candidate_id": "",
                "model_id": source["model_id"],
                "cost_model_id": source["cost_model_id"],
                "resource_model_id": source["resource_model_id"],
                "technology_model": source["technology_model"],
                "accounting_scope": source["accounting_scope"],
                "certification_ceiling": source["certification_ceiling"],
                "units": ";".join(
                    f"{key}:{value}" for key, value in sorted(source["units"].items())
                ),
                "build_cost_treatment": source["effective_build_cost_treatment"],
                "memory_cost_treatment": source["effective_memory_cost_treatment"],
                "value_status": source["value_status"],
                "scalarization_allowed": source["scalarization_allowed"],
            }
        )
        for item in accounting["candidate_sources"]:
            contract = item["contract"]
            rows.append(
                {
                    "claim_id": claim.claim_id,
                    "role": "classical_candidate_source",
                    "candidate_id": item["candidate_id"],
                    "model_id": contract["model_id"],
                    "cost_model_id": contract["cost_model_id"],
                    "resource_model_id": contract["resource_model_id"],
                    "technology_model": contract["technology_model"],
                    "accounting_scope": contract["accounting_scope"],
                    "certification_ceiling": contract["certification_ceiling"],
                    "units": ";".join(
                        f"{key}:{value}" for key, value in sorted(contract["units"].items())
                    ),
                    "build_cost_treatment": contract["effective_build_cost_treatment"],
                    "memory_cost_treatment": contract["effective_memory_cost_treatment"],
                    "value_status": contract["value_status"],
                    "scalarization_allowed": contract["scalarization_allowed"],
                }
            )
    write_csv(project.audit / "resource_accounting.csv", rows)
    write_csv(project.audit / "resource_claim_status.csv", claim_rows)


def _write_recommendation_dependency_view(
    project: ProjectPaths, summary: ScientificSummary
) -> None:
    claim = next(
        item for item in summary.claims if item.claim_id == "recommendation:theorem_class_access"
    )
    scope = claim.parameter_scope
    scalings = scope["parameter_scalings"]
    quantum_powers = scope["quantum_cost_powers"]
    classical_powers = scope["classical_cost_powers"]
    rows: list[dict[str, Any]] = []
    for parameter, scaling in scalings.items():
        exponent = float(scaling["dimension_exponent"])
        gap = float(classical_powers[parameter]) - float(quantum_powers[parameter])
        if parameter == "D":
            status = "dimension_variable"
        elif exponent == 0.0:
            status = "fixed"
        elif gap == 0.0:
            status = "varying_cancelled"
        else:
            status = "varying_active"
        rows.append(
            {
                "claim_id": claim.claim_id,
                "parameter": parameter,
                "coefficient": scaling["coefficient"],
                "dimension_exponent": exponent,
                "normalization": scaling["normalization"],
                "quantum_power": quantum_powers[parameter],
                "classical_power": classical_powers[parameter],
                "ratio_power_gap": gap,
                "dimension_exponent_contribution": gap * exponent,
                "dependency_status": status,
            }
        )
    write_csv(project.audit / "recommendation_dependency_scope.csv", rows)


def _write_baseline_search_table(project: ProjectPaths, claims: list[ScientificClaim]) -> None:
    """Project the representative registry searches used in the manuscript."""
    by_id = {claim.claim_id: claim for claim in claims}
    representatives = (
        ("grover:black_box_shared", "Grover black box"),
        ("grover:shared_predicate_e2e", "Grover end-to-end"),
        ("hhl:state_output", "HHL state"),
        ("recommendation:matched_sample_query", "Recommendation"),
        ("qru:coherent_interface_repair", "QRU interface"),
    )
    coverage_label = {
        "complete_under_declared_model": "complete in model",
        "declared_registry_subset": "registry subset",
        "registry_relative_empty": "registry empty",
    }
    derived_route_counts: dict[str, int] = {}
    for claim in claims:
        source_claim_id = claim.lineage.source_claim_id
        if source_claim_id is not None:
            derived_route_counts[source_claim_id] = derived_route_counts.get(
                source_claim_id, 0
            ) + len(claim.baseline_search.repair_plans)

    lines = [
        r"\begin{tabular}{@{}lccc@{}}",
        r"\toprule",
        "Task & Search $r/a/x$ & Repairs & Coverage " + r"\\",
        r"\midrule",
    ]
    for claim_id, label in representatives:
        claim = by_id[claim_id]
        search = claim.baseline_search
        counts = (
            f"{len(search.retrieved_candidate_ids)}/"
            f"{len(search.admitted_ids)}/"
            f"{len(search.rejected_ids)}"
        )
        repairs = len(search.repair_plans) + derived_route_counts.get(claim_id, 0)
        lines.append(
            f"{label} & {counts} & {repairs} & {coverage_label[search.coverage_status]} " + r"\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    write_text(project.tables / "baseline_search_summary.tex", "\n".join(lines))


def _write_output_interface_table(project: ProjectPaths, claims: list[ScientificClaim]) -> None:
    task_label = {
        "state_preparation": r"HHL: prepare $|x\rangle$",
        "solution_sample": r"HHL: sample $|x_i|^2$",
        "observable": "HHL: observable",
        "k_entry": r"HHL: recover $k$ entries",
        "full_vector": "HHL: full vector",
        "signed_downstream_control": "QRU: signed control",
    }
    output_label = {
        "state_preparation": "quantum state",
        "solution_sample": "sample",
        "observable": "scalar",
        "k_entry": r"$k$ entries",
        "full_vector": r"$N$ entries",
        "signed_downstream_control": "quantum control",
    }
    evidence_label = {
        "exact": "exact",
        "upper_bound": "upper bound",
        "lower_bound": "lower bound",
        "stylized_estimate": "proxy",
        "empirical_estimate": "empirical",
        "indeterminate": "indeterminate",
        "undefined": "undefined",
    }
    task_order = {
        "state_preparation": 0,
        "solution_sample": 1,
        "observable": 2,
        "k_entry": 3,
        "full_vector": 4,
        "signed_downstream_control": 5,
    }
    selected = sorted(
        (claim for claim in claims if claim.case_family in {"HHL", "QRU"}),
        key=lambda claim: task_order.get(claim.task, 99),
    )
    lines = [
        r"\begin{tabular}{@{}p{0.23\linewidth}p{0.16\linewidth}p{0.18\linewidth}p{0.33\linewidth}@{}}",
        r"\toprule",
        "Task & Aligned output & Evidence & Interpretation " + r"\\",
        r"\midrule",
    ]
    for claim in selected:
        if claim.case_family == "QRU":
            interpretation = "repaired utility with different coherence"
        elif claim.global_evidence.tau.value == "undefined":
            interpretation = "no registered admissible baseline"
        elif claim.global_evidence.tau.value == "indeterminate":
            interpretation = "no valid total-cost interval"
        else:
            interpretation = "declared scenario only"
        lines.append(
            f"{task_label.get(claim.task, claim.task)} & "
            f"{output_label.get(claim.task, claim.task)} & "
            f"{evidence_label[claim.global_evidence.tau.value]} & "
            f"{interpretation} " + r"\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    write_text(project.tables / "output_interface_audit.tex", "\n".join(lines))


def _write_claim_evidence_ledger(project: ProjectPaths, claims: list[ScientificClaim]) -> None:
    evidence_label = {
        "exact": "exact",
        "upper_bound": "upper",
        "lower_bound": "lower",
        "stylized_estimate": "proxy",
        "empirical_estimate": "empirical",
        "indeterminate": "indeterminate",
        "undefined": "undefined",
    }
    scope_label = {
        "complete_under_declared_model": "complete",
        "declared_subset": "subset",
        "empty": "empty",
    }
    status_label = {
        "CERTIFIED_EXACT": "certified",
        "MODEL_EXACT_DECLARED_SET": "set-relative",
        "STYLIZED_SCENARIO": "scenario",
        "EMPIRICAL_SCENARIO": "empirical",
        "THEOREM_CLASS": "qualitative",
        "INDETERMINATE": "indeterminate",
        "UNDEFINED": "undefined",
        "CERTIFIED_UPPER_BOUND": "upper-bound",
        "CERTIFIED_LOWER_BOUND": "lower-bound",
    }
    claim_label = {
        "grover:black_box_shared": "Grover: black box",
        "grover:shared_predicate_e2e": "Grover: shared",
        "grover:asymmetric_oracle_build": "Grover: one-shot",
        "grover:amortized_oracle_build": "Grover: amortised",
        "hhl:state_output": "HHL: state",
        "hhl:solution_sample": "HHL: sample",
        "hhl:observable": "HHL: observable",
        "hhl:k_entry": r"HHL: $k$ entries",
        "hhl:full_vector": "HHL: full vector",
        "qru:coherent_interface_repair": "QRU: repair",
        "recommendation:matched_sample_query": "Rec.: matched",
        "recommendation:shared_build_amortized": "Rec.: amortised",
        "recommendation:shared_build_one_shot": "Rec.: one-shot",
        "recommendation:theorem_class_access": "Rec.: theorem",
    }
    lines = [
        r"\begin{tabular}{@{}p{0.28\linewidth}p{0.18\linewidth}p{0.22\linewidth}p{0.22\linewidth}@{}}",
        r"\toprule",
        "Claim & Evidence & Classical scope & Status " + r"\\",
        r"\midrule",
    ]
    for claim in sorted(claims, key=lambda item: (item.case_family, item.claim_id)):
        label = claim_label.get(claim.claim_id, claim.claim_id.replace("_", r"\_"))
        lines.append(
            f"{label} & "
            f"{evidence_label[claim.global_evidence.tau.value]} & "
            f"{scope_label[claim.baseline_set_scope.value]} & "
            f"{status_label.get(claim.claim_status.value, claim.claim_status.value)} " + r"\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    write_text(project.tables / "claim_evidence_ledger.tex", "\n".join(lines))


def _write_proof_obligation_views(project: ProjectPaths, summary: ScientificSummary) -> None:
    configs = ConfigRegistry(project.root)
    cost_registry = build_default_cost_registry()
    resource_registry = build_resource_model_registry(configs)
    certificates = build_alignment_soundness_report(summary, cost_registry, resource_registry)
    if not certificates or not all(item.passed for item in certificates):
        raise ValueError("At least one executable alignment soundness certificate failed.")

    hhl_claim = next(claim for claim in summary.claims if claim.claim_id == "hhl:full_vector")
    hhl_gate = hhl_total_interval_gate(hhl_claim)
    if not hhl_gate["passed"]:
        raise ValueError("HHL full-vector component evidence was promoted without total scope.")

    import json

    from jsonschema import Draft202012Validator

    from qru_registerization.coherent_bounds import optimize_coherent_control_tail_bound
    from qru_registerization.readout_geometry import canonical_axis_certificate

    interface_summary = json.loads(
        (project.root / "results" / "coherent" / "interface_summary.json").read_text(
            encoding="utf-8"
        )
    )
    register_summary = json.loads(
        (project.root / "results" / "coherent" / "register_summary.json").read_text(
            encoding="utf-8"
        )
    )
    geometric_representative = json.loads(
        (project.root / "results" / "geometric" / "representative.json").read_text(encoding="utf-8")
    )
    phase_bits = int(interface_summary["recommended"]["phase_bits"])
    magnitude_bits = int(interface_summary["recommended"]["magnitude_bits"])
    gamma = float(register_summary["configuration"]["gamma"])
    representative_probability = float(interface_summary["fixed_input_probability"])
    probabilities = sorted(
        {0.0, 1.0, representative_probability, *np.linspace(0.05, 0.95, 19).tolist()}
    )
    tail_bounds = [
        optimize_coherent_control_tail_bound(
            probability, phase_bits, magnitude_bits, gamma, taper="sine"
        )
        for probability in probabilities
    ]
    if not all(item.passed for item in tail_bounds):
        raise ValueError("A coherent-control tail certificate failed its state-norm bound.")

    orientation = canonical_axis_certificate(
        np.asarray(geometric_representative["quotient_axis"], dtype=float),
        tie_tolerance=1e-6,
    )
    if not orientation.locally_stable:
        raise ValueError("The selected QRU axis lacks a stable deterministic orientation.")
    orientation_payload = {
        "oriented_axis": [float(value) for value in orientation.oriented_axis],
        "pivot_index": orientation.pivot_index,
        "pivot_magnitude": orientation.pivot_magnitude,
        "runner_up_magnitude": orientation.runner_up_magnitude,
        "pivot_margin": orientation.pivot_margin,
        "locally_stable": orientation.locally_stable,
        "quotient_eigengap": float(geometric_representative["quotient_gamma"]),
        "gauge_axis_drift_deg": float(geometric_representative["quotient_gauge_axis_drift_deg"]),
    }

    payload = {
        "alignment_soundness": [item.to_dict() for item in certificates],
        "hhl_total_interval_gate": hhl_gate,
        "qru_axis_orientation": orientation_payload,
        "qru_coherent_tail_bounds": [item.to_dict() for item in tail_bounds],
        "summary": {
            "alignment_certificate_count": len(certificates),
            "maximum_transport_residual": max(item.transport_residual for item in certificates),
            "maximum_pairwise_ratio_residual": max(
                item.pairwise_ratio_residual for item in certificates
            ),
            "maximum_transport_relative_residual": max(
                item.transport_relative_residual for item in certificates
            ),
            "maximum_pairwise_ratio_relative_residual": max(
                item.pairwise_ratio_relative_residual for item in certificates
            ),
            "qru_tail_grid_count": len(tail_bounds),
            "maximum_qru_tail_bound": max(item.theorem_bound for item in tail_bounds),
            "maximum_qru_rms_branch_error": max(
                item.rms_branch_operator_error for item in tail_bounds
            ),
        },
    }
    schema = json.loads(
        (project.schemas / "proof-obligations.schema.json").read_text(encoding="utf-8")
    )
    Draft202012Validator(schema).validate(payload)
    write_json(project.audit / "proof_obligations.json", payload)
    write_csv(
        project.audit / "alignment_soundness.csv",
        [
            {
                "claim_id": item.claim_id,
                "candidate_id": item.candidate_id,
                "conversion_count": item.conversion_count,
                "certification_ceiling": item.certification_ceiling,
                "transport_residual": item.transport_residual,
                "pairwise_ratio_residual": item.pairwise_ratio_residual,
                "transport_relative_residual": item.transport_relative_residual,
                "pairwise_ratio_relative_residual": item.pairwise_ratio_relative_residual,
                "passed": item.passed,
            }
            for item in certificates
        ],
    )
    write_csv(
        project.audit / "qru_coherent_tail_bounds.csv",
        [item.to_dict() for item in tail_bounds],
    )


def write_scientific_views(project: ProjectPaths, summary: ScientificSummary) -> None:
    """Write non-semantic projections from the canonical scientific summary."""
    _write_case_views(project, summary)
    claim_rows = [claim.to_claim_row() for claim in summary.claims]
    fragility_rows = [_fragility_row(claim) for claim in summary.claims]
    write_csv(project.audit / "claims.csv", claim_rows)
    write_csv(project.audit / "fragility.csv", fragility_rows)
    _write_fragility_status(project, fragility_rows)
    _write_conditional_sensitivity_views(project, summary)
    _write_candidate_views(project, summary)
    _write_candidate_certificates(project, summary)
    _write_baseline_search_views(project, summary)
    _write_resource_accounting_views(project, summary)
    _write_proof_obligation_views(project, summary)
    _write_recommendation_dependency_view(project, summary)
    _write_baseline_search_table(project, list(summary.claims))
    _write_output_interface_table(project, list(summary.claims))
    _write_claim_evidence_ledger(project, list(summary.claims))


def verify_projection_roundtrip(project: ProjectPaths, summary: ScientificSummary) -> None:
    """Fail if a published claim row is not a direct projection of its canonical claim."""
    expected = {claim.claim_id: claim.to_claim_row() for claim in summary.claims}
    from .io import read_csv

    actual = {row["claim_id"]: row for row in read_csv(project.audit / "claims.csv")}
    if set(actual) != set(expected):
        raise AssertionError("claims.csv claim ids differ from the canonical summary.")
    for claim_id, expected_row in expected.items():
        actual_row = actual[claim_id]
        for key, value in expected_row.items():
            expected_text = "" if value is None else str(value)
            if actual_row.get(key, "") != expected_text:
                raise AssertionError(
                    f"Projection mismatch for {claim_id}/{key}: "
                    f"{actual_row.get(key)!r} != {expected_text!r}."
                )

    for relative, rows in summary.view_payloads.items():
        path = project.root / relative
        expected_rows = [
            {key: "" if value is None else str(value) for key, value in row.items()} for row in rows
        ]
        if read_csv(path) != expected_rows:
            raise AssertionError(f"Case CSV projection mismatch: {relative}")
