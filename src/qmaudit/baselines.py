from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .canonical import content_hash
from .configuration import ConfigRegistry
from .enums import AccessType, InputType, OracleType, OutputType, ResourceType
from .models import AccuracySpec, ComparisonModel, PreprocessingSpec


@dataclass(frozen=True)
class BaselineSpec:
    baseline_id: str
    case_family: str
    query_tasks: tuple[str, ...]
    input_type: InputType
    oracle_type: OracleType
    output_type: OutputType
    access_type: AccessType
    cost_model_id: str
    resource_types: tuple[ResourceType, ...]
    assumptions: tuple[str, ...]
    citations: tuple[str, ...]
    tags: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.baseline_id.strip() or not self.case_family.strip():
            raise ValueError("Baseline identifiers and case family must not be empty.")
        if not self.query_tasks or not self.cost_model_id.strip():
            raise ValueError("Baselines require query tasks and a cost model.")
        if not self.resource_types or not self.assumptions or not self.citations:
            raise ValueError("Baselines require resources, assumptions, and citations.")

    def instantiate(
        self,
        *,
        claim_id: str,
        task_id: str,
        parameters: dict[str, float],
        accuracy: AccuracySpec,
        preprocessing: PreprocessingSpec | None = None,
        model_id: str | None = None,
    ) -> ComparisonModel:
        return ComparisonModel(
            model_id=model_id or self.baseline_id,
            claim_id=claim_id,
            task_id=task_id,
            input_type=self.input_type,
            oracle_type=self.oracle_type,
            output_type=self.output_type,
            access_type=self.access_type,
            preprocessing=preprocessing or PreprocessingSpec(),
            accuracy=accuracy,
            resource_types=self.resource_types,
            cost_model_id=self.cost_model_id,
            assumptions=self.assumptions,
            citations=self.citations,
            parameters=parameters,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_id": self.baseline_id,
            "case_family": self.case_family,
            "query_tasks": list(self.query_tasks),
            "input_type": self.input_type.value,
            "oracle_type": self.oracle_type.value,
            "output_type": self.output_type.value,
            "access_type": self.access_type.value,
            "cost_model_id": self.cost_model_id,
            "resource_types": [item.value for item in self.resource_types],
            "assumptions": list(self.assumptions),
            "citations": list(self.citations),
            "tags": list(self.tags),
        }


@dataclass(frozen=True)
class BaselineQuery:
    case_family: str
    task: str
    required_output: OutputType | None = None
    required_tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.case_family.strip() or not self.task.strip():
            raise ValueError("Baseline queries require a case family and task.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_family": self.case_family,
            "task": self.task,
            "required_output": None if self.required_output is None else self.required_output.value,
            "required_tags": list(self.required_tags),
        }

    @property
    def query_hash(self) -> str:
        return content_hash(self.to_dict())


@dataclass(frozen=True)
class RepairPlan:
    repair_id: str
    candidate_id: str
    source_claim_id: str | None
    derived_claim_id: str
    quantum_conversions: tuple[str, ...]
    classical_conversions: tuple[str, ...]
    utility_target: str
    utility_preserving: bool
    executed: bool
    access_contract: str

    def __post_init__(self) -> None:
        required = (
            self.repair_id,
            self.candidate_id,
            self.derived_claim_id,
            self.utility_target,
            self.access_contract,
        )
        if any(not value.strip() for value in required):
            raise ValueError("Repair plans require identifiers, utility, and access contracts.")
        if self.executed and not (self.quantum_conversions or self.classical_conversions):
            raise ValueError("Executed repair plans require at least one conversion.")

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "repair_id": self.repair_id,
            "candidate_id": self.candidate_id,
            "source_claim_id": self.source_claim_id,
            "derived_claim_id": self.derived_claim_id,
            "quantum_conversions": list(self.quantum_conversions),
            "classical_conversions": list(self.classical_conversions),
            "utility_target": self.utility_target,
            "utility_preserving": self.utility_preserving,
            "executed": self.executed,
            "access_contract": self.access_contract,
        }
        payload["repair_hash"] = content_hash(payload)
        return payload


@dataclass(frozen=True)
class ClaimLineage:
    source_claim_id: str | None
    derivation_type: str
    utility_target: str
    quantum_transform: tuple[str, ...] = ()
    classical_transform: tuple[str, ...] = ()
    preserves_original_claim: bool = False

    def __post_init__(self) -> None:
        if not self.derivation_type.strip() or not self.utility_target.strip():
            raise ValueError("Claim lineage requires a derivation type and utility target.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_claim_id": self.source_claim_id,
            "derivation_type": self.derivation_type,
            "utility_target": self.utility_target,
            "quantum_transform": list(self.quantum_transform),
            "classical_transform": list(self.classical_transform),
            "preserves_original_claim": self.preserves_original_claim,
        }


@dataclass(frozen=True)
class BaselineSearchOutcome:
    candidate_id: str
    disposition: str
    admitted: bool
    direct_match: bool
    rejection_dimensions: tuple[str, ...] = ()
    repair_ids: tuple[str, ...] = ()
    structured_reasons: tuple[dict[str, Any], ...] = ()
    required_conversions: tuple[str, ...] = ()
    executed_conversions: tuple[str, ...] = ()
    missing_cost_model_ids: tuple[str, ...] = ()
    domain_failures: tuple[dict[str, Any], ...] = ()
    classical_set_scope: str = "declared_subset"

    def __post_init__(self) -> None:
        allowed = {"admitted", "rejected", "repairable_not_executed"}
        if self.disposition not in allowed:
            raise ValueError(f"Unknown baseline-search disposition: {self.disposition}")
        if self.admitted and self.disposition != "admitted":
            raise ValueError("Admitted baseline outcomes must use disposition='admitted'.")
        if not self.admitted and self.disposition == "admitted":
            raise ValueError("Rejected baseline outcomes cannot use disposition='admitted'.")
        if self.direct_match and not self.admitted:
            raise ValueError("Only admitted outcomes can be direct matches.")
        allowed_scopes = {
            "complete_under_declared_model",
            "declared_subset",
            "registry_relative_empty",
        }
        if self.classical_set_scope not in allowed_scopes:
            raise ValueError(f"Unknown classical_set_scope: {self.classical_set_scope}")
        if self.direct_match and self.executed_conversions:
            raise ValueError("Direct matches cannot carry executed conversions.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "disposition": self.disposition,
            "admitted": self.admitted,
            "direct_match": self.direct_match,
            "rejection_dimensions": list(self.rejection_dimensions),
            "repair_ids": list(self.repair_ids),
            "decision": (
                "admitted_direct"
                if self.direct_match
                else "admitted_after_conversion"
                if self.admitted
                else "rejected"
            ),
            "structured_reasons": list(self.structured_reasons),
            "required_conversions": list(self.required_conversions),
            "executed_conversions": list(self.executed_conversions),
            "missing_cost_model_ids": list(self.missing_cost_model_ids),
            "domain_failures": list(self.domain_failures),
            "classical_set_scope": self.classical_set_scope,
        }


@dataclass(frozen=True)
class BaselineSearchResult:
    registry_id: str
    registry_hash: str
    query: BaselineQuery
    retrieved_candidate_ids: tuple[str, ...]
    outcomes: tuple[BaselineSearchOutcome, ...]
    repair_plans: tuple[RepairPlan, ...]
    coverage_status: str
    completeness_basis: str

    def __post_init__(self) -> None:
        retrieved = set(self.retrieved_candidate_ids)
        outcome_ids = {item.candidate_id for item in self.outcomes}
        if len(retrieved) != len(self.retrieved_candidate_ids):
            raise ValueError("Baseline search retrieval contains duplicate candidate ids.")
        if len(outcome_ids) != len(self.outcomes) or retrieved != outcome_ids:
            raise ValueError("Every retrieved baseline must have exactly one search outcome.")
        repair_ids = [item.repair_id for item in self.repair_plans]
        if len(repair_ids) != len(set(repair_ids)):
            raise ValueError("Baseline search contains duplicate repair ids.")
        if any(item.candidate_id not in retrieved for item in self.repair_plans):
            raise ValueError("Repair plans must target retrieved candidates.")
        allowed = {
            "complete_under_declared_model",
            "declared_registry_subset",
            "registry_relative_empty",
        }
        if self.coverage_status not in allowed:
            raise ValueError(f"Unknown coverage_status: {self.coverage_status}")
        if not self.completeness_basis.strip():
            raise ValueError("completeness_basis must not be empty.")

    @property
    def admitted_ids(self) -> tuple[str, ...]:
        return tuple(item.candidate_id for item in self.outcomes if item.admitted)

    @property
    def rejected_ids(self) -> tuple[str, ...]:
        return tuple(item.candidate_id for item in self.outcomes if not item.admitted)

    def to_dict(self) -> dict[str, Any]:
        return {
            "registry_id": self.registry_id,
            "registry_hash": self.registry_hash,
            "query": {**self.query.to_dict(), "query_hash": self.query.query_hash},
            "retrieved_candidate_ids": list(self.retrieved_candidate_ids),
            "admitted_candidate_ids": list(self.admitted_ids),
            "rejected_candidate_ids": list(self.rejected_ids),
            "outcomes": [item.to_dict() for item in self.outcomes],
            "repair_plans": [item.to_dict() for item in self.repair_plans],
            "coverage_status": self.coverage_status,
            "completeness_basis": self.completeness_basis,
        }


class BaselineRegistry:
    def __init__(self, registry_id: str, specs: tuple[BaselineSpec, ...]) -> None:
        if not registry_id.strip():
            raise ValueError("registry_id must not be empty.")
        ids = [spec.baseline_id for spec in specs]
        if len(ids) != len(set(ids)):
            raise ValueError("Baseline registry contains duplicate baseline ids.")
        self.registry_id = registry_id
        self._specs = tuple(sorted(specs, key=lambda item: item.baseline_id))
        self._by_id = {item.baseline_id: item for item in self._specs}

    @property
    def registry_hash(self) -> str:
        return content_hash(self.to_dict(include_hash=False))

    @property
    def specs(self) -> tuple[BaselineSpec, ...]:
        return self._specs

    def get(self, baseline_id: str) -> BaselineSpec:
        try:
            return self._by_id[baseline_id]
        except KeyError as exc:
            raise KeyError(f"Unknown baseline '{baseline_id}'.") from exc

    def query(self, query: BaselineQuery) -> tuple[BaselineSpec, ...]:
        """Return candidates matching the query metadata for non-semantic views.

        Scientific claim construction must use :meth:`discover` so that candidates
        failing task/output screening are recorded rather than silently removed.
        """
        required_tags = set(query.required_tags)
        return tuple(
            spec
            for spec in self._specs
            if spec.case_family == query.case_family
            and query.task in spec.query_tasks
            and (query.required_output is None or spec.output_type is query.required_output)
            and required_tags.issubset(spec.tags)
        )

    def discover(self, query: BaselineQuery) -> tuple[BaselineSpec, ...]:
        """Return the declared candidate universe without task/output pre-rejection.

        Task, output, access, oracle, and tag mismatches are scientific screening
        outcomes and must remain visible in the candidate certificate.  The case
        family is the only registry-level universe selector.
        """
        return tuple(spec for spec in self._specs if spec.case_family == query.case_family)

    def validate_cost_models(self, registered_ids: tuple[str, ...]) -> None:
        unknown = sorted(
            spec.cost_model_id for spec in self._specs if spec.cost_model_id not in registered_ids
        )
        if unknown:
            raise ValueError(f"Baseline registry references unregistered cost models: {unknown}")

    def to_dict(self, *, include_hash: bool = True) -> dict[str, Any]:
        payload = {
            "registry_id": self.registry_id,
            "baselines": [item.to_dict() for item in self._specs],
        }
        if include_hash:
            payload["registry_hash"] = self.registry_hash
        return payload


def build_baseline_registry(configs: ConfigRegistry) -> BaselineRegistry:
    payload = configs.get("baselines.json", consumer="build_baseline_registry")
    specs: list[BaselineSpec] = []
    for item in payload["baselines"]:
        specs.append(
            BaselineSpec(
                baseline_id=str(item["baseline_id"]),
                case_family=str(item["case_family"]),
                query_tasks=tuple(str(value) for value in item["query_tasks"]),
                input_type=InputType.coerce(item["input_type"]),
                oracle_type=OracleType.coerce(item["oracle_type"]),
                output_type=OutputType.coerce(item["output_type"]),
                access_type=AccessType.coerce(item["access_type"]),
                cost_model_id=str(item["cost_model_id"]),
                resource_types=tuple(
                    ResourceType.coerce(value) for value in item["resource_types"]
                ),
                assumptions=tuple(str(value) for value in item["assumptions"]),
                citations=tuple(str(value) for value in item["citations"]),
                tags=tuple(str(value) for value in item["tags"]),
            )
        )
    return BaselineRegistry(str(payload["registry_id"]), tuple(specs))
