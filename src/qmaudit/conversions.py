from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .canonical import content_hash
from .cost_registry import CostEvaluation, CostRegistry
from .enums import (
    AccessType,
    AlignmentDimension,
    ConversionKind,
    EvidenceType,
    InputType,
    OracleType,
    OutputType,
    ResourceType,
)
from .models import AccuracySpec, ComparisonModel, PreprocessingSpec, model_differences


@dataclass(frozen=True)
class ConversionExecution:
    sequence_index: int
    side: str
    conversion_id: str
    kind: ConversionKind
    dimension: AlignmentDimension
    source_model: dict[str, Any]
    target_model: dict[str, Any]
    changed_fields: tuple[str, ...]
    cost_before: tuple[float, ...]
    cost_after: tuple[float, ...]
    cost_before_evidence: EvidenceType
    cost_after_evidence: EvidenceType
    conversion_evidence: EvidenceType
    cost_transform_id: str
    error_transform_id: str
    error_before: dict[str, Any]
    error_after: dict[str, Any]
    domain_valid: bool
    domain_message: str
    assumptions: tuple[str, ...]
    citations: tuple[str, ...]
    component_evidence: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "sequence_index": self.sequence_index,
            "side": self.side,
            "conversion_id": self.conversion_id,
            "kind": self.kind.value,
            "dimension": self.dimension.value,
            "source_model": self.source_model,
            "target_model": self.target_model,
            "source_model_hash": content_hash(self.source_model),
            "target_model_hash": content_hash(self.target_model),
            "changed_fields": list(self.changed_fields),
            "cost_before": list(self.cost_before),
            "cost_after": list(self.cost_after),
            "cost_before_evidence": self.cost_before_evidence.value,
            "cost_after_evidence": self.cost_after_evidence.value,
            "conversion_evidence": self.conversion_evidence.value,
            "cost_transform_id": self.cost_transform_id,
            "error_transform_id": self.error_transform_id,
            "error_before": self.error_before,
            "error_after": self.error_after,
            "domain": {"valid": self.domain_valid, "message": self.domain_message},
            "assumptions": list(self.assumptions),
            "citations": list(self.citations),
            "component_evidence": self.component_evidence,
        }
        payload["execution_hash"] = content_hash(payload)
        return payload


@dataclass(frozen=True)
class ConversionEdge:
    conversion_id: str
    dimension: AlignmentDimension
    source_value: str
    target_value: str
    cost_transform_id: str
    evidence_type: EvidenceType
    assumptions: tuple[str, ...] = ()
    error_transform: str = "identity"
    citations: tuple[str, ...] = ()
    kind: ConversionKind = ConversionKind.MODEL
    target_cost_model_id: str | None = None
    target_accuracy: AccuracySpec | None = None
    target_preprocessing: PreprocessingSpec | None = None
    target_resource_types: tuple[ResourceType, ...] | None = None
    target_parameters: dict[str, float] | None = None
    component_evidence: dict[str, Any] | None = None

    @property
    def trace_row(self) -> dict[str, str]:
        return {
            "conversion_id": self.conversion_id,
            "kind": self.kind.value,
            "dimension": self.dimension.value,
            "source_value": self.source_value,
            "target_value": self.target_value,
            "cost_transform_id": self.cost_transform_id,
            "target_cost_model_id": self.target_cost_model_id or "",
            "evidence_type": self.evidence_type.value,
            "error_transform": self.error_transform,
            "assumptions": "; ".join(self.assumptions),
            "citations": "; ".join(self.citations),
        }

    def execute(
        self,
        model: ComparisonModel,
        *,
        side: str,
        sequence_index: int,
        problem_sizes: np.ndarray,
        registry: CostRegistry,
        previous_evaluation: CostEvaluation | None = None,
    ) -> tuple[ComparisonModel, CostEvaluation, ConversionExecution]:
        if side not in {"quantum", "classical"}:
            raise ValueError("Conversion side must be quantum or classical.")
        before_eval = previous_evaluation or registry.evaluate(model, problem_sizes)
        self._validate_source(model)
        target = self._transform_model(model)
        differences = model_differences(model, target)
        allowed = self._allowed_changed_fields()
        illegal = set(differences) - allowed
        if illegal:
            raise ValueError(
                f"Conversion '{self.conversion_id}' changed undeclared fields: {sorted(illegal)}."
            )
        after_eval = registry.evaluate(target, problem_sizes)
        execution = ConversionExecution(
            sequence_index=sequence_index,
            side=side,
            conversion_id=self.conversion_id,
            kind=self.kind,
            dimension=self.dimension,
            source_model=model.to_dict(),
            target_model=target.to_dict(),
            changed_fields=tuple(sorted(differences)),
            cost_before=tuple(float(value) for value in before_eval.values),
            cost_after=tuple(float(value) for value in after_eval.values),
            cost_before_evidence=before_eval.evidence_type,
            cost_after_evidence=after_eval.evidence_type,
            conversion_evidence=self.evidence_type,
            cost_transform_id=self.cost_transform_id,
            error_transform_id=self.error_transform,
            error_before=model.accuracy.to_dict(),
            error_after=target.accuracy.to_dict(),
            domain_valid=True,
            domain_message="Source and target cost domains validated by CostRegistry.",
            assumptions=self.assumptions,
            citations=self.citations,
            component_evidence=self.component_evidence,
        )
        return target, after_eval, execution

    def _validate_source(self, model: ComparisonModel) -> None:
        if self.dimension is AlignmentDimension.INPUT:
            actual = model.input_type.value
        elif self.dimension is AlignmentDimension.ORACLE:
            actual = model.oracle_type.value
        elif self.dimension is AlignmentDimension.OUTPUT:
            actual = model.output_type.value
        elif self.dimension is AlignmentDimension.ACCESS:
            actual = model.access_type.value
        elif self.dimension is AlignmentDimension.PREPROCESSING:
            actual = "build" if model.preprocessing.build_cost_id else "none"
        elif self.dimension is AlignmentDimension.RESOURCES:
            actual = "native_query" if model.resource_types == (ResourceType.QUERY,) else "declared"
        elif self.dimension in {
            AlignmentDimension.ACCURACY,
            AlignmentDimension.FAILURE_PROBABILITY,
        }:
            actual = "declared"
        else:
            raise ValueError(f"Unsupported alignment dimension {self.dimension.value}.")
        if actual != self.source_value:
            raise ValueError(
                f"Conversion '{self.conversion_id}' expected source {self.source_value!r} "
                f"but model '{model.model_id}' has {actual!r}."
            )

    def _transform_model(self, model: ComparisonModel) -> ComparisonModel:
        updates: dict[str, Any] = {}
        if self.dimension is AlignmentDimension.INPUT:
            updates["input_type"] = InputType.coerce(self.target_value)
        elif self.dimension is AlignmentDimension.ORACLE:
            updates["oracle_type"] = OracleType.coerce(self.target_value)
        elif self.dimension is AlignmentDimension.OUTPUT:
            updates["output_type"] = OutputType.coerce(self.target_value)
        elif self.dimension is AlignmentDimension.ACCESS:
            updates["access_type"] = AccessType.coerce(self.target_value)
        elif self.dimension is AlignmentDimension.PREPROCESSING:
            if self.target_preprocessing is None:
                raise ValueError("Preprocessing conversion requires target_preprocessing.")
            updates["preprocessing"] = self.target_preprocessing
        elif self.dimension is AlignmentDimension.RESOURCES:
            if self.target_resource_types is None:
                raise ValueError("Resource transformation requires target_resource_types.")
            updates["resource_types"] = self.target_resource_types
        elif (
            self.dimension
            in {
                AlignmentDimension.ACCURACY,
                AlignmentDimension.FAILURE_PROBABILITY,
            }
            and self.target_accuracy is None
        ):
            raise ValueError("Accuracy conversion requires target_accuracy.")
        if self.target_accuracy is not None:
            updates["accuracy"] = self.target_accuracy
        if self.target_cost_model_id is not None:
            updates["cost_model_id"] = self.target_cost_model_id
        if self.target_parameters is not None:
            updates["parameters"] = self.target_parameters
        return replace(model, **updates)

    def _allowed_changed_fields(self) -> set[str]:
        mapping = {
            AlignmentDimension.INPUT: {"input_type"},
            AlignmentDimension.ORACLE: {"oracle_type"},
            AlignmentDimension.OUTPUT: {"output_type"},
            AlignmentDimension.ACCESS: {"access_type"},
            AlignmentDimension.PREPROCESSING: {"preprocessing"},
            AlignmentDimension.RESOURCES: {"resource_types"},
            AlignmentDimension.ACCURACY: {"accuracy"},
            AlignmentDimension.FAILURE_PROBABILITY: {"accuracy"},
        }
        fields = set(mapping[self.dimension])
        if self.target_cost_model_id is not None:
            fields.add("cost_model_id")
        if self.target_accuracy is not None:
            fields.add("accuracy")
        if self.target_parameters is not None:
            fields.add("parameters")
        return fields


def _identity_edge(dimension: AlignmentDimension, value: str) -> ConversionEdge:
    return ConversionEdge(
        conversion_id=f"identity:{dimension.value}:{value}",
        dimension=dimension,
        source_value=value,
        target_value=value,
        cost_transform_id="identity",
        evidence_type=EvidenceType.EXACT,
        assumptions=("No semantic or accounting change in this dimension.",),
    )


def make_conversion_edge(
    dimension: AlignmentDimension,
    source: str,
    target: str,
    **overrides: Any,
) -> ConversionEdge:
    if source == target:
        return _identity_edge(dimension, source)
    cid = f"{dimension.value}:{source}->{target}"
    payload: dict[str, Any] = {
        "conversion_id": cid,
        "dimension": dimension,
        "source_value": source,
        "target_value": target,
    }
    if dimension is AlignmentDimension.OUTPUT and source == "quantum_state":
        if target in {"sample", "classical_sample"}:
            payload.update(
                cost_transform_id="measure_solution_state_or_sample_query_solution",
                evidence_type=EvidenceType.STYLIZED_PROXY,
                assumptions=(
                    "The relaxed task returns a classical sample, not the quantum state itself.",
                ),
                error_transform="state_error_to_distributional_sample_error",
                citations=("harrow2009quantum", "childs2017qlsa"),
            )
        elif target in {"classical_vector", "full_classical_vector"}:
            payload.update(
                target_value=(
                    OutputType.FULL_CLASSICAL_VECTOR.value
                    if target == "full_classical_vector"
                    else target
                ),
                cost_transform_id="quantum_state_to_full_classical_vector_lower_bound",
                evidence_type=EvidenceType.LOWER_BOUND,
                assumptions=(
                    "An explicit-output lower bound is recorded separately from total state reconstruction cost.",
                    "The component bound alone does not produce a valid interval for total aligned cost.",
                ),
                error_transform="state_error_to_vector_reconstruction_error_unresolved",
                citations=("harrow2009quantum", "childs2017qlsa", "haah2017tomography"),
                component_evidence={
                    "target": "full_classical_vector",
                    "type": "lower_bound",
                    "expression": "Omega(N) explicit-output writes",
                    "promotable_to_claim_interval": False,
                },
            )
        elif target in {"classical_vector_k", "classical_scalar", "expectation_value"}:
            payload.update(
                cost_transform_id=(
                    "k_entry_recovery_from_solution_state"
                    if target == "classical_vector_k"
                    else "bounded_observable_estimation"
                ),
                evidence_type=EvidenceType.STYLIZED_PROXY,
                assumptions=(
                    "The conversion requires an explicit output-error and failure budget.",
                ),
                error_transform="state_error_to_declared_output_error_budget",
                citations=("harrow2009quantum", "childs2017qlsa"),
            )
        else:
            raise ValueError(f"Unsupported quantum-state output conversion to {target!r}.")
    elif (
        dimension is AlignmentDimension.OUTPUT
        and source == OutputType.CLASSICAL_SCALAR.value
        and target == OutputType.QUANTUM_STATE.value
    ):
        payload.update(
            cost_transform_id="measure_estimate_and_reprepare_quantum_control",
            evidence_type=EvidenceType.EMPIRICAL,
            assumptions=(
                "The classical estimate is encoded into a fresh quantum control register.",
                "This repair matches the reduced downstream control task but does not restore coherence with the original QRU branch.",
            ),
            error_transform="scalar_estimation_error_to_reprepared_control_infidelity",
            citations=(
                "brassard2002amplitude",
                "rall2021faster",
            ),
        )
    elif (
        dimension is AlignmentDimension.ACCESS
        and source == AccessType.SEQUENTIAL.value
        and target == AccessType.QUANTUM_ORACLE.value
    ):
        payload.update(
            cost_transform_id="activate_reprepared_quantum_control",
            evidence_type=EvidenceType.EMPIRICAL,
            assumptions=(
                "Each downstream use consumes a freshly prepared control state from the classical estimate.",
                "No claim of channel-level coherence preservation is attached to this repaired baseline.",
            ),
            error_transform="identity_reprepared_control_error_budget",
            citations=("rall2021faster",),
        )
    elif (
        dimension is AlignmentDimension.OUTPUT
        and source == OutputType.FULL_CLASSICAL_VECTOR.value
        and target
        in {
            OutputType.CLASSICAL_SCALAR.value,
            OutputType.CLASSICAL_VECTOR_K.value,
            OutputType.SAMPLE.value,
        }
    ):
        payload.update(
            cost_transform_id="classical_full_solution_postprocessing",
            evidence_type=EvidenceType.UPPER_BOUND,
            assumptions=(
                "The classical solver first produces the full solution; the requested output is then computed within the declared total upper bound.",
            ),
            error_transform="full_solution_error_to_declared_output_error",
            citations=("childs2017qlsa",),
        )
    elif dimension is AlignmentDimension.INPUT and target == "sample_query_structure":
        payload.update(
            cost_transform_id="build_sample_query_structure_with_memory",
            evidence_type=EvidenceType.STYLIZED_PROXY,
            assumptions=(
                "Construction time and memory are explicit resources and may be amortized only when declared.",
            ),
            error_transform="identity_data_representation_error",
            citations=("tang2019recommendation", "chia2020quantumInspired"),
        )
    elif dimension is AlignmentDimension.ACCESS and target == "sample_query":
        payload.update(
            cost_transform_id="activate_sample_query_interface",
            evidence_type=EvidenceType.STYLIZED_PROXY,
            assumptions=("Sample/query access is an explicit interface, not free random access.",),
            citations=("tang2019recommendation", "chia2020quantumInspired"),
        )
    elif dimension is AlignmentDimension.ORACLE and target == "sample_query_oracle":
        payload.update(
            cost_transform_id="activate_sample_query_oracle",
            evidence_type=EvidenceType.STYLIZED_PROXY,
            assumptions=("The sample/query primitive must be supplied or built explicitly.",),
            citations=("tang2019recommendation", "chia2020quantumInspired"),
        )
    elif dimension is AlignmentDimension.ORACLE and (
        (source == "boolean_predicate" and target == "reversible_predicate")
        or (source == "reversible_predicate" and target == "phase_oracle")
        or target == "phase_or_predicate_oracle"
    ):
        payload.update(
            cost_transform_id=(
                "boolean_predicate_to_reversible_circuit"
                if target == "reversible_predicate"
                else "phase_kickback_or_interface_embedding"
            ),
            evidence_type=EvidenceType.UPPER_BOUND,
            assumptions=(
                "The predicate interface conversion is explicit; reversible synthesis and ancillas are accounted when non-unit costs are declared.",
            ),
            error_transform="identity_boolean_function",
            citations=("grover1996fast", "zalka1999groverOptimal"),
        )
    elif dimension is AlignmentDimension.PREPROCESSING:
        payload.update(
            cost_transform_id="declared_build_cost_and_amortization",
            evidence_type=EvidenceType.STYLIZED_PROXY,
            assumptions=("Build cost, memory and amortization count are explicit.",),
            citations=("tang2019recommendation", "chia2020quantumInspired"),
        )
    elif dimension is AlignmentDimension.RESOURCES:
        payload.update(
            cost_transform_id="query_to_end_to_end_resource_accounting",
            evidence_type=EvidenceType.EXACT,
            assumptions=("This is an accounting transformation, not a semantic model conversion.",),
            kind=ConversionKind.RESOURCE_ACCOUNTING,
            citations=("dalzell2023endToEnd",),
        )
    else:
        raise ValueError(
            f"Missing executable conversion edge for {dimension.value}: {source!r} -> {target!r}."
        )
    payload.update(overrides)
    return ConversionEdge(**payload)
