from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Any

from .canonical import content_hash
from .configuration import ConfigRegistry
from .enums import ParetoRelation, ResourceType

RESOURCE_UNITS: dict[ResourceType, str] = {
    ResourceType.ABSTRACT_COST: "declared_normalized_cost_unit",
    ResourceType.QUERY: "oracle_calls",
    ResourceType.GATE: "logical_gates",
    ResourceType.GATES_1Q: "single_qubit_gates",
    ResourceType.GATES_2Q: "two_qubit_gates",
    ResourceType.DEPTH: "logical_layers",
    ResourceType.SHOTS: "state_preparations",
    ResourceType.MEASUREMENTS: "measurements",
    ResourceType.MEMORY: "declared_memory_units",
    ResourceType.PREPROCESSING: "declared_operations",
    ResourceType.DATA_STRUCTURE_BUILD: "declared_operations",
    ResourceType.WALL_TIME: "seconds",
}

TECHNOLOGY_MODELS = {
    "abstract_model",
    "black_box_oracle",
    "idealized_sparse_oracle",
    "idealized_qram",
    "compiled_qrom",
    "fault_tolerant_placeholder",
    "classical_sample_query_structure",
    "classical_explicit_access",
    "empirical_state_preparation",
}
ACCOUNTING_SCOPES = {
    "abstract",
    "query_level",
    "logical_circuit",
    "end_to_end_model",
    "empirical_protocol",
}
CERTIFICATION_CEILINGS = {
    "qualitative_only",
    "query_level",
    "logical_circuit",
    "end_to_end_model",
    "empirical_only",
}
COST_TREATMENTS = {
    "not_applicable",
    "included",
    "amortized",
    "excluded_supplied",
    "claim_dependent_explicit",
    "unknown",
}

_MODEL_CEILING_RANK = {
    "qualitative_only": 0,
    "query_level": 1,
    "logical_circuit": 2,
    "end_to_end_model": 3,
}


def certification_ceiling_leq(left: str, right: str) -> bool:
    """Return whether ``left`` is no stronger than ``right``.

    ``empirical_only`` is a separate evidence branch: it is comparable only
    with itself and with the qualitative bottom element.
    """

    if left not in CERTIFICATION_CEILINGS or right not in CERTIFICATION_CEILINGS:
        raise ValueError("Unknown certification ceiling.")
    if left == right or left == "qualitative_only":
        return True
    if right == "qualitative_only":
        return False
    if "empirical_only" in {left, right}:
        return False
    return _MODEL_CEILING_RANK[left] <= _MODEL_CEILING_RANK[right]


def meet_certification_ceilings(*ceilings: str) -> str:
    """Greatest lower bound of active certification ceilings."""

    if not ceilings:
        raise ValueError("At least one certification ceiling is required.")
    if any(item not in CERTIFICATION_CEILINGS for item in ceilings):
        raise ValueError("Unknown certification ceiling.")
    unique = set(ceilings)
    if unique == {"empirical_only"}:
        return "empirical_only"
    if "empirical_only" in unique:
        return "qualitative_only"
    return min(unique, key=_MODEL_CEILING_RANK.__getitem__)


@dataclass(frozen=True)
class ResourceAccountingContract:
    resource_model_id: str
    cost_model_ids: tuple[str, ...]
    technology_model: str
    accounting_scope: str
    certification_ceiling: str
    units: Mapping[ResourceType | str, str]
    build_cost_treatment: str = "not_applicable"
    memory_cost_treatment: str = "not_applicable"
    value_status: str = "declared"
    scalarization_allowed: bool = True
    assumptions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.resource_model_id.strip():
            raise ValueError("resource_model_id must not be empty.")
        if self.technology_model not in TECHNOLOGY_MODELS:
            raise ValueError(f"Unknown technology_model: {self.technology_model}")
        if self.accounting_scope not in ACCOUNTING_SCOPES:
            raise ValueError(f"Unknown accounting_scope: {self.accounting_scope}")
        if self.certification_ceiling not in CERTIFICATION_CEILINGS:
            raise ValueError(f"Unknown certification_ceiling: {self.certification_ceiling}")
        if self.build_cost_treatment not in COST_TREATMENTS:
            raise ValueError(f"Unknown build_cost_treatment: {self.build_cost_treatment}")
        if self.memory_cost_treatment not in COST_TREATMENTS:
            raise ValueError(f"Unknown memory_cost_treatment: {self.memory_cost_treatment}")
        if self.value_status not in {"declared", "unknown"}:
            raise ValueError("value_status must be declared or unknown.")
        normalized_units: dict[ResourceType, str] = {}
        for axis, unit in self.units.items():
            resource = ResourceType.coerce(axis)
            if not str(unit).strip():
                raise ValueError(f"Resource unit for {resource.value} must not be empty.")
            normalized_units[resource] = str(unit)
        if not normalized_units:
            raise ValueError("A resource accounting contract requires at least one unit.")
        object.__setattr__(self, "units", normalized_units)
        object.__setattr__(self, "cost_model_ids", tuple(self.cost_model_ids))
        object.__setattr__(self, "assumptions", tuple(self.assumptions))
        if self.technology_model == "idealized_qram":
            if self.certification_ceiling != "query_level":
                raise ValueError("Idealized QRAM is restricted to query-level certification.")
            if self.accounting_scope != "query_level":
                raise ValueError("Idealized QRAM must remain a query-level accounting model.")
        if self.technology_model == "fault_tolerant_placeholder" and (
            self.value_status != "unknown" or self.scalarization_allowed
        ):
            raise ValueError("Fault-tolerant placeholders must be unknown and non-scalarizable.")
        if self.technology_model == "compiled_qrom" and self.accounting_scope != "logical_circuit":
            raise ValueError("Compiled QROM is a logical-circuit resource model.")

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "resource_model_id": self.resource_model_id,
            "cost_model_ids": list(self.cost_model_ids),
            "technology_model": self.technology_model,
            "accounting_scope": self.accounting_scope,
            "certification_ceiling": self.certification_ceiling,
            "units": {axis.value: unit for axis, unit in self.units.items()},
            "build_cost_treatment": self.build_cost_treatment,
            "memory_cost_treatment": self.memory_cost_treatment,
            "value_status": self.value_status,
            "scalarization_allowed": self.scalarization_allowed,
            "assumptions": list(self.assumptions),
        }
        payload["resource_model_hash"] = content_hash(payload)
        return payload


class ResourceModelRegistry:
    def __init__(self, registry_id: str, contracts: tuple[ResourceAccountingContract, ...]) -> None:
        if not registry_id.strip():
            raise ValueError("Resource registry id must not be empty.")
        model_ids = [item.resource_model_id for item in contracts]
        if len(model_ids) != len(set(model_ids)):
            raise ValueError("Duplicate resource_model_id values.")
        cost_ids = [cost_id for item in contracts for cost_id in item.cost_model_ids]
        if len(cost_ids) != len(set(cost_ids)):
            raise ValueError("Each cost model may map to only one resource contract.")
        self.registry_id = registry_id
        self.contracts = tuple(sorted(contracts, key=lambda item: item.resource_model_id))
        self._by_cost = {
            cost_id: contract for contract in self.contracts for cost_id in contract.cost_model_ids
        }

    def for_cost_model(self, cost_model_id: str) -> ResourceAccountingContract:
        try:
            return self._by_cost[cost_model_id]
        except KeyError as exc:
            raise KeyError(f"No resource accounting contract for '{cost_model_id}'.") from exc

    def validate_cost_models(self, registered_ids: tuple[str, ...]) -> None:
        missing = sorted(set(registered_ids) - set(self._by_cost))
        if missing:
            raise ValueError(f"Missing resource accounting contracts for cost models: {missing}")

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "registry_id": self.registry_id,
            "resource_models": [item.to_dict() for item in self.contracts],
        }
        payload["registry_hash"] = content_hash(payload)
        return payload


def build_resource_model_registry(configs: ConfigRegistry) -> ResourceModelRegistry:
    payload = configs.get("resource_models.json", consumer="build_resource_model_registry")
    contracts = tuple(
        ResourceAccountingContract(
            resource_model_id=str(item["resource_model_id"]),
            cost_model_ids=tuple(str(value) for value in item["cost_model_ids"]),
            technology_model=str(item["technology_model"]),
            accounting_scope=str(item["accounting_scope"]),
            certification_ceiling=str(item["certification_ceiling"]),
            units={ResourceType.coerce(key): str(value) for key, value in item["units"].items()},
            build_cost_treatment=str(item.get("build_cost_treatment", "not_applicable")),
            memory_cost_treatment=str(item.get("memory_cost_treatment", "not_applicable")),
            value_status=str(item.get("value_status", "declared")),
            scalarization_allowed=bool(item.get("scalarization_allowed", True)),
            assumptions=tuple(str(value) for value in item.get("assumptions", ())),
        )
        for item in payload["resource_models"]
    )
    return ResourceModelRegistry(str(payload["registry_id"]), contracts)


@dataclass(frozen=True)
class ResourceVector:
    abstract_cost: float | None = None
    query: float | None = None
    gate: float | None = None
    gates_1q: float | None = None
    gates_2q: float | None = None
    depth: float | None = None
    shots: float | None = None
    measurements: float | None = None
    memory: float | None = None
    preprocessing: float | None = None
    data_structure_build: float | None = None
    wall_time: float | None = None

    def __post_init__(self) -> None:
        present = 0
        for item in fields(self):
            value = getattr(self, item.name)
            if value is None:
                continue
            present += 1
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Resource '{item.name}' must be finite and non-negative.")
        if present == 0:
            raise ValueError("A resource vector must contain at least one value.")

    def value(self, resource: ResourceType) -> float | None:
        return getattr(self, resource.value)

    def to_dict(self) -> dict[str, float]:
        return {
            item.name: float(value)
            for item in fields(self)
            if (value := getattr(self, item.name)) is not None
        }


@dataclass(frozen=True)
class ScalarizationPolicy:
    weights: Mapping[ResourceType, float]
    policy_id: str = "anonymous_scalarization"
    description: str = "Declared dimensionless weighted sum over normalized resource axes."
    reference_scales: Mapping[ResourceType, float] = field(default_factory=dict)
    units: Mapping[ResourceType, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.policy_id.strip():
            raise ValueError("policy_id must not be empty.")
        if not self.weights:
            raise ValueError("At least one scalarization weight is required.")
        normalized: dict[ResourceType, float] = {}
        scales: dict[ResourceType, float] = {}
        units: dict[ResourceType, str] = {}
        for resource, weight in self.weights.items():
            coerced = ResourceType.coerce(resource)
            numeric = float(weight)
            if not math.isfinite(numeric) or numeric < 0:
                raise ValueError("Scalarization weights must be finite and non-negative.")
            normalized[coerced] = numeric
            scale = float(
                self.reference_scales.get(resource, self.reference_scales.get(coerced, 1.0))
            )
            if not math.isfinite(scale) or scale <= 0:
                raise ValueError("Scalarization reference scales must be positive and finite.")
            scales[coerced] = scale
            unit = self.units.get(resource, self.units.get(coerced, RESOURCE_UNITS[coerced]))
            if not str(unit).strip():
                raise ValueError("Scalarization units must not be empty.")
            units[coerced] = str(unit)
        if not any(weight > 0 for weight in normalized.values()):
            raise ValueError("At least one scalarization weight must be strictly positive.")
        object.__setattr__(self, "weights", normalized)
        object.__setattr__(self, "reference_scales", scales)
        object.__setattr__(self, "units", units)

    @classmethod
    def single_resource(
        cls, resource: ResourceType, *, policy_id: str | None = None
    ) -> ScalarizationPolicy:
        coerced = ResourceType.coerce(resource)
        return cls(
            weights={coerced: 1.0},
            reference_scales={coerced: 1.0},
            units={coerced: RESOURCE_UNITS[coerced]},
            policy_id=policy_id or f"single_{coerced.value}",
        )

    def scalarize(self, vector: ResourceVector) -> float:
        total = 0.0
        for resource, weight in self.weights.items():
            value = vector.value(resource)
            if value is None:
                raise ValueError(
                    f"Missing resource '{resource.value}' required by scalarization policy."
                )
            total += weight * value / self.reference_scales[resource]
        return total

    def to_dict(self) -> dict:
        payload = {
            "policy_id": self.policy_id,
            "description": self.description,
            "weights": {resource.value: weight for resource, weight in self.weights.items()},
            "reference_scales": {
                resource.value: value for resource, value in self.reference_scales.items()
            },
            "units": {resource.value: value for resource, value in self.units.items()},
            "formula": "sum_r weight_r * resource_r / reference_scale_r",
            "dimensionless_output": True,
        }
        payload["policy_hash"] = content_hash(payload)
        return payload


def pareto_dominates(left: ResourceVector, right: ResourceVector) -> bool:
    comparable = []
    for resource in ResourceType:
        left_value = left.value(resource)
        right_value = right.value(resource)
        if left_value is None or right_value is None:
            continue
        comparable.append((left_value, right_value))

    if not comparable:
        raise ValueError("Resource vectors have no comparable dimensions.")

    return all(left_value <= right_value for left_value, right_value in comparable) and any(
        left_value < right_value for left_value, right_value in comparable
    )


def pareto_relation(quantum: ResourceVector, classical: ResourceVector) -> ParetoRelation:
    q_dom = pareto_dominates(quantum, classical)
    c_dom = pareto_dominates(classical, quantum)
    if q_dom:
        return ParetoRelation.QUANTUM_DOMINATES
    if c_dom:
        return ParetoRelation.CLASSICAL_DOMINATES

    comparable = []
    for resource in ResourceType:
        q_value = quantum.value(resource)
        c_value = classical.value(resource)
        if q_value is not None and c_value is not None:
            comparable.append((q_value, c_value))
    if comparable and all(q == c for q, c in comparable):
        return ParetoRelation.EQUAL
    return ParetoRelation.INCOMPARABLE
