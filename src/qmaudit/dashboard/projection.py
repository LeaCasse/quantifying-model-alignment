from __future__ import annotations

import math
from typing import Any

from qmaudit.canonical import content_hash
from qmaudit.figures.audit_matrix import DIMENSIONS
from qmaudit.figures.cross_case import CLAIM_ORDER, LABELS
from qmaudit.scientific import ScientificSummary

DASHBOARD_SCHEMA_VERSION = "1.0.0"
_MAX_SERIES_POINTS = 160
DASHBOARD_CLAIM_ORDER = (
    *CLAIM_ORDER[:10],
    "recommendation:theorem_class_access",
    *CLAIM_ORDER[10:],
)
DASHBOARD_LABELS = {
    **LABELS,
    "recommendation:theorem_class_access": "Recommendation: theorem class",
}


FACTOR_LABELS = {
    "oracle:boolean_predicate->reversible_predicate": "Boolean → reversible",
    "oracle:reversible_predicate->phase_oracle": "Reversible → phase",
    "oracle:phase_oracle->phase_or_predicate_oracle": "Shared oracle contract",
    "oracle:boolean_predicate->phase_or_predicate_oracle": "Predicate contract",
    "resources:native_query->end_to_end_resource": "End-to-end accounting",
    "output:quantum_state->classical_scalar": "Observable extraction",
    "output:quantum_state->classical_sample": "Sampling output",
    "output:quantum_state->selected_classical_entries": "Selected entries",
    "output:quantum_state->full_classical_vector": "Full-vector readout",
    "output:full_classical_vector->classical_scalar": "Vector → observable",
    "output:full_classical_vector->selected_classical_entries": "Vector → entries",
    "output:classical_scalar->quantum_state": "Measure → reprepare",
    "access:sequential->quantum_oracle": "Fresh quantum control",
    "input:low_rank_preference_matrix->sample_query_structure": "Build sample/query input",
    "oracle:row_state_and_norm_access->sample_query_oracle": "Sample/query oracle",
    "access:quantum_oracle->sample_query": "Matched access",
    "access:explicit->sample_query": "Construct sample/query access",
    "preprocessing:unbuilt->built_structure": "Build data structure",
}


def _humanize(identifier: str) -> str:
    return identifier.replace("_", " ").replace("-", " ").strip().title()


def _factor_label(conversion_id: str) -> str:
    if conversion_id in FACTOR_LABELS:
        return FACTOR_LABELS[conversion_id]
    tail = conversion_id.split(":", 1)[-1]
    return tail.replace("->", " → ").replace("_", " ")


def _finite(value: Any) -> float | None:
    if value is None:
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _nearest_index(values: list[float], target: float | None) -> int:
    if not values:
        return 0
    if target is None:
        return len(values) - 1
    return min(range(len(values)), key=lambda index: abs(float(values[index]) - target))


def _at(values: Any, index: int) -> float | None:
    if not isinstance(values, list) or not values:
        return None
    return _finite(values[min(index, len(values) - 1)])


def _downsample_indices(length: int, representative_index: int) -> list[int]:
    if length <= _MAX_SERIES_POINTS:
        return list(range(length))
    step = (length - 1) / (_MAX_SERIES_POINTS - 1)
    indices = {round(position * step) for position in range(_MAX_SERIES_POINTS)}
    indices.add(representative_index)
    indices.add(0)
    indices.add(length - 1)
    return sorted(indices)


def _proof(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "tau": payload["tau"],
        "L": payload["L_Pi"],
        "U": payload["U_Pi"],
        "p": payload["p"],
        "level": payload["proof_level"],
        "relation": payload["relation"],
        "target": payload["target"],
    }


def _compact_model(model: dict[str, Any]) -> dict[str, Any]:
    accuracy = model.get("accuracy", {})
    return {
        "id": model["model_id"],
        "task": model["task_id"],
        "input": model["input_type"],
        "oracle": model["oracle_type"],
        "output": model["output_type"],
        "access": model["access_type"],
        "cost_model": model["cost_model_id"],
        "resources": model.get("resource_types", []),
        "accuracy": {
            "metric": accuracy.get("metric"),
            "epsilon": accuracy.get("epsilon"),
            "delta": accuracy.get("delta"),
            "norm": accuracy.get("norm"),
        },
    }


def _compact_execution(execution: dict[str, Any], index: int) -> dict[str, Any]:
    return {
        "sequence": execution["sequence_index"],
        "side": execution["side"],
        "dimension": execution["dimension"],
        "conversion_id": execution["conversion_id"],
        "label": _factor_label(execution["conversion_id"]),
        "cost_transform": execution["cost_transform_id"],
        "error_transform": execution["error_transform_id"],
        "cost_before": _at(execution.get("cost_before"), index),
        "cost_after": _at(execution.get("cost_after"), index),
        "cost_before_evidence": execution["cost_before_evidence"],
        "cost_after_evidence": execution["cost_after_evidence"],
        "conversion_evidence": execution["conversion_evidence"],
        "domain_valid": execution["domain"]["valid"],
        "domain_message": execution["domain"]["message"],
        "changed_fields": execution.get("changed_fields", []),
        "assumptions": execution.get("assumptions", []),
        "citations": execution.get("citations", []),
        "execution_hash": execution["execution_hash"],
        "source": _compact_model(execution["source_model"]),
        "target": _compact_model(execution["target_model"]),
    }


def _candidate_projection(
    candidate: dict[str, Any], outcome: dict[str, Any], representative_index: int
) -> dict[str, Any]:
    alignment = candidate["admissibility"].get("alignment_result")
    trace = [] if alignment is None else alignment["conversion_trace"]
    return {
        "id": candidate["candidate_id"],
        "label": _humanize(candidate["candidate_id"]),
        "decision": outcome["decision"],
        "admitted": candidate["admitted"],
        "direct_match": outcome["direct_match"],
        "pairwise_evidence": candidate["pairwise_evidence"],
        "pairwise_ratio": _at(candidate.get("pairwise_ratio"), representative_index),
        "model": _compact_model(candidate["model"]),
        "reasons": outcome["structured_reasons"],
        "required_conversions": outcome["required_conversions"],
        "executed_conversions": outcome["executed_conversions"],
        "missing_cost_models": outcome["missing_cost_model_ids"],
        "domain_failures": outcome["domain_failures"],
        "classical_set_scope": outcome["classical_set_scope"],
        "repair_ids": outcome["repair_ids"],
        "alignment": None
        if alignment is None
        else {
            "policy_id": alignment["policy_id"],
            "hash": alignment["alignment_hash"],
            "dimensions": alignment["aligned_dimensions"],
            "quantum_source": _compact_model(alignment["quantum_source"]),
            "quantum_aligned": _compact_model(alignment["quantum_aligned"]),
            "classical_source": _compact_model(alignment["classical_source"]),
            "classical_aligned": _compact_model(alignment["classical_aligned"]),
            "trace": [_compact_execution(row, representative_index) for row in trace],
        },
    }


def _sensitivity_projection(diagnostic: dict[str, Any]) -> dict[str, Any]:
    if diagnostic.get("status") != "computed":
        return {
            "status": diagnostic.get("status", "not_computed"),
            "diagnostic_only": True,
            "factors": [],
            "coalitions": [],
        }
    canonical = {
        row["factor_id"]: row["rho_canonical_path"] for row in diagnostic["canonical_path"]
    }
    singleton = {
        row["factor_id"]: row["rho_singleton"] for row in diagnostic["additive_singleton"]["rows"]
    }
    factors = []
    for row in diagnostic["conditional_extrema"]:
        factors.append(
            {
                "id": row["factor_id"],
                "sequence": row["sequence_index"],
                "side": row["side"],
                "dimension": row["dimension"],
                "conversion_id": row["conversion_id"],
                "label": _factor_label(row["conversion_id"]),
                "rho_min": _finite(row["rho_min"]),
                "rho_max": _finite(row["rho_max"]),
                "rho_canonical": _finite(canonical.get(row["factor_id"])),
                "rho_singleton": _finite(singleton.get(row["factor_id"])),
                "spread": _finite(row["order_context_spread"]),
                "valid_context_count": row["valid_context_count"],
                "sign_stable": row["sign_stable_over_grid"],
            }
        )
    factors.sort(key=lambda item: item["sequence"])
    representative_index = int(diagnostic["representative_index"])
    coalitions = []
    for key, row in diagnostic["coalitions"].items():
        log_penalty = _at(row.get("log_penalty_series"), representative_index)
        coalitions.append(
            {
                "key": key,
                "factor_ids": row["factor_ids"],
                "valid": row["valid"],
                "failure_reason": row["failure_reason"],
                "log_cost_ratio": log_penalty,
                "advantage_ratio": None if log_penalty is None else math.exp(-log_penalty),
            }
        )
    coalitions.sort(key=lambda item: (len(item["factor_ids"]), item["key"]))
    return {
        "status": "computed",
        "diagnostic_only": True,
        "candidate_id": diagnostic["candidate_id"],
        "representative_problem_size": diagnostic["representative_problem_size"],
        "sign_convention": diagnostic["sign_convention"],
        "complete_power_set": diagnostic["complete_power_set"],
        "valid_coalition_count": diagnostic["valid_coalition_count"],
        "invalid_coalition_count": diagnostic["invalid_coalition_count"],
        "efficiency_passed": diagnostic["efficiency_check"]["passed"],
        "factors": factors,
        "coalitions": coalitions,
    }


def _resource_projection(resources: dict[str, Any]) -> dict[str, Any]:
    accounting = resources["accounting"]
    quantum = accounting["quantum_source"]
    candidates = []
    for item in accounting["candidate_sources"]:
        contract = item["contract"]
        candidates.append(
            {
                "candidate_id": item["candidate_id"],
                "admitted": item["admitted"],
                "technology": contract["technology_model"],
                "scope": contract["accounting_scope"],
                "ceiling": contract["certification_ceiling"],
                "units": contract["units"],
                "build": contract["effective_build_cost_treatment"],
                "memory": contract["effective_memory_cost_treatment"],
                "value_status": contract["value_status"],
            }
        )
    return {
        "comparison_mode": resources["comparison_mode"],
        "scalarization": resources.get("scalarization"),
        "idealized_qram": accounting["idealized_qram_present"],
        "fault_tolerant_placeholder": accounting["fault_tolerant_placeholder_present"],
        "end_to_end_allowed": accounting["end_to_end_certification_allowed"],
        "hardware_scalar_certified": accounting["hardware_scalar_cost_certified"],
        "hardware_scalar_reason": accounting["hardware_scalar_cost_reason"],
        "quantum": {
            "model_id": quantum["model_id"],
            "technology": quantum["technology_model"],
            "scope": quantum["accounting_scope"],
            "ceiling": quantum["certification_ceiling"],
            "units": quantum["units"],
            "build": quantum["effective_build_cost_treatment"],
            "memory": quantum["effective_memory_cost_treatment"],
            "value_status": quantum["value_status"],
        },
        "candidates": candidates,
    }


def _claim_projection(claim: dict[str, Any]) -> dict[str, Any]:
    series = claim["numeric_series"]
    problem_sizes = [float(value) for value in series.get("problem_sizes", [])]
    representative = _finite(series.get("representative_N"))
    diagnostic = claim["diagnostics"].get("conditional_sensitivity", {})
    if representative is None:
        representative = _finite(diagnostic.get("representative_problem_size"))
    representative_index = _nearest_index(problem_sizes, representative)
    indices = _downsample_indices(len(problem_sizes), representative_index)

    outcomes = {row["candidate_id"]: row for row in claim["baseline_search"]["outcomes"]}
    candidates = [
        _candidate_projection(candidate, outcomes[candidate["candidate_id"]], representative_index)
        for candidate in claim["models"]["classical_candidates"]
    ]
    candidates.sort(key=lambda item: (not item["admitted"], item["id"]))

    x_values = [problem_sizes[index] for index in indices]
    native_values = [_at(series.get("native_advantage"), index) for index in indices]
    aligned_values = [_at(series.get("raa"), index) for index in indices]
    representative_native = _at(series.get("native_advantage"), representative_index)
    representative_aligned = _at(series.get("raa"), representative_index)

    return {
        "id": claim["claim_id"],
        "label": DASHBOARD_LABELS.get(claim["claim_id"], _humanize(claim["claim_id"])),
        "family": claim["case_family"],
        "question": claim["scientific_question"],
        "task": claim["task"],
        "scope": claim["baseline_set_scope"],
        "status": claim["semantics"],
        "proof": {
            "global": _proof(claim["evidence"]["global_claim"]),
            "finite": _proof(claim["evidence"]["finite_declared_set"]),
        },
        "representative": {
            "problem_size": representative,
            "native_ratio": representative_native,
            "aligned_ratio": representative_aligned,
            "minimizing_baseline": series.get("minimizing_baseline"),
        },
        "series": {
            "problem_sizes": x_values,
            "native_ratio": native_values,
            "aligned_ratio": aligned_values,
        },
        "candidates": candidates,
        "sensitivity": _sensitivity_projection(diagnostic),
        "resources": _resource_projection(claim["resources"]),
        "conclusions": claim["semantics"]["permitted_conclusions"],
        "claim_hash": claim["claim_hash"],
    }


def build_dashboard_payload(
    summary: ScientificSummary,
    *,
    release_id: str,
    source_date_epoch: int,
) -> dict[str, Any]:
    raw = summary.to_dict()
    claims = [_claim_projection(raw["claims"][claim_id]) for claim_id in DASHBOARD_CLAIM_ORDER]
    rows: list[dict[str, str]] = []
    for claim_id in DASHBOARD_CLAIM_ORDER:
        diagnostic = raw["claims"][claim_id]["diagnostics"].get("conditional_sensitivity", {})
        by_dimension: dict[str, list[float]] = {}
        if diagnostic.get("status") == "computed":
            for item in diagnostic.get("conditional_extrema", []):
                by_dimension.setdefault(item["dimension"], []).extend(
                    [abs(float(item["rho_min"])), abs(float(item["rho_max"]))]
                )
        for dimension in DIMENSIONS:
            if diagnostic.get("status") != "computed":
                state = "not_computed"
            elif dimension not in by_dimension:
                state = "inactive"
            elif max(by_dimension[dimension], default=0.0) <= 1e-12:
                state = "active_zero"
            else:
                state = "active_nonzero"
            rows.append({"claim_id": claim_id, "dimension": dimension, "state": state})
    families = []
    for family in ("Grover", "HHL", "Recommendation", "QRU"):
        family_claims = [claim for claim in claims if claim["family"] == family]
        families.append({"id": family.lower(), "label": family, "claim_count": len(family_claims)})
    candidate_count = sum(len(claim["candidates"]) for claim in claims)
    payload = {
        "schema_version": DASHBOARD_SCHEMA_VERSION,
        "release": {
            "release_id": release_id,
            "source_date_epoch": source_date_epoch,
            "scientific_summary_hash": raw["summary_hash"],
            "claim_count": len(claims),
            "candidate_certificate_count": candidate_count,
            "offline": True,
            "semantic_authority": "outputs/release/scientific_summary.json",
        },
        "families": families,
        "dimensions": list(DIMENSIONS),
        "claims": claims,
        "dimension_activity": rows,
    }
    payload["dashboard_hash"] = content_hash(payload)
    return payload
