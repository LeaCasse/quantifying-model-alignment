from __future__ import annotations

from dataclasses import replace
from typing import Any

from .models import ComparisonModel
from .resources import ResourceAccountingContract, ResourceModelRegistry
from .scientific import ScientificClaim


def _effective_treatment(
    declared: str,
    model: ComparisonModel,
    *,
    kind: str,
) -> str:
    if declared != "claim_dependent_explicit":
        return declared
    if kind == "build":
        if model.preprocessing.build_cost_id is None:
            return "excluded_supplied"
        return "amortized" if model.preprocessing.amortization_count > 1 else "included"
    if model.preprocessing.memory_cost_id is None:
        return "excluded_supplied"
    return "included"


def _contract_view(
    contract: ResourceAccountingContract,
    model: ComparisonModel,
) -> dict[str, Any]:
    payload = contract.to_dict()
    payload["cost_model_id"] = model.cost_model_id
    payload["model_id"] = model.model_id
    payload["declared_resource_types"] = [item.value for item in model.resource_types]
    payload["effective_build_cost_treatment"] = _effective_treatment(
        contract.build_cost_treatment, model, kind="build"
    )
    payload["effective_memory_cost_treatment"] = _effective_treatment(
        contract.memory_cost_treatment, model, kind="memory"
    )
    payload["preprocessing"] = model.preprocessing.to_dict()
    return payload


def _contract_or_unavailable(
    registry: ResourceModelRegistry,
    model: ComparisonModel,
) -> tuple[ResourceAccountingContract | None, dict[str, Any]]:
    try:
        contract = registry.for_cost_model(model.cost_model_id)
    except KeyError:
        return None, {
            "resource_model_id": None,
            "cost_model_id": model.cost_model_id,
            "model_id": model.model_id,
            "technology_model": "unregistered",
            "accounting_scope": "undefined",
            "certification_ceiling": "qualitative_only",
            "units": {},
            "value_status": "unknown",
            "scalarization_allowed": False,
            "effective_build_cost_treatment": "unknown",
            "effective_memory_cost_treatment": "unknown",
            "declared_resource_types": [item.value for item in model.resource_types],
            "preprocessing": model.preprocessing.to_dict(),
            "availability": "missing_resource_accounting_contract",
        }
    return contract, _contract_view(contract, model)


def attach_resource_accounting(
    claim: ScientificClaim,
    registry: ResourceModelRegistry,
) -> ScientificClaim:
    quantum_source_contract = registry.for_cost_model(claim.quantum_model.cost_model_id)
    candidate_sources: list[dict[str, Any]] = []
    aligned_pairs: list[dict[str, Any]] = []
    active_contracts = [quantum_source_contract]

    for candidate in claim.classical_candidates:
        source_contract, source_view = _contract_or_unavailable(registry, candidate.model)
        if source_contract is not None:
            active_contracts.append(source_contract)
        candidate_sources.append(
            {
                "candidate_id": candidate.candidate_id,
                "admitted": candidate.admitted,
                "contract": source_view,
            }
        )
        result = candidate.admissibility.alignment_result
        if result is None:
            continue
        quantum_aligned_contract = registry.for_cost_model(result.quantum_aligned.cost_model_id)
        classical_aligned_contract = registry.for_cost_model(result.classical_aligned.cost_model_id)
        active_contracts.extend((quantum_aligned_contract, classical_aligned_contract))
        aligned_pairs.append(
            {
                "candidate_id": candidate.candidate_id,
                "quantum": _contract_view(quantum_aligned_contract, result.quantum_aligned),
                "classical": _contract_view(classical_aligned_contract, result.classical_aligned),
            }
        )

    qram_present = any(item.technology_model == "idealized_qram" for item in active_contracts)
    unknown_ft_present = any(
        item.technology_model == "fault_tolerant_placeholder" for item in active_contracts
    )
    accounting = {
        "registry_id": registry.registry_id,
        "quantum_source": _contract_view(quantum_source_contract, claim.quantum_model),
        "candidate_sources": candidate_sources,
        "aligned_pairs": aligned_pairs,
        "idealized_qram_present": qram_present,
        "fault_tolerant_placeholder_present": unknown_ft_present,
        "end_to_end_certification_allowed": not qram_present and not unknown_ft_present,
        "hardware_scalar_cost_certified": False,
        "hardware_scalar_cost_reason": (
            "The declared scalarization uses normalized model units, not a calibrated hardware "
            "cost function."
        ),
    }
    return replace(claim, resource_accounting=accounting)
