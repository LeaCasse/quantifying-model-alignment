from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Protocol

from .enums import AccessType, AlignmentDimension, OracleType, OutputType, ResourceType
from .models import ComparisonModel
from .conversions import ConversionEdge, make_conversion_edge


@dataclass(frozen=True)
class AlignedModelPair:
    quantum_native: ComparisonModel
    classical_native: ComparisonModel
    quantum_aligned: ComparisonModel
    classical_aligned: ComparisonModel
    policy_id: str
    aligned_dimensions: tuple[str, ...]
    conversion_trace: tuple[ConversionEdge, ...] = ()


class AlignmentPolicy(Protocol):
    policy_id: str

    def align(
        self,
        quantum: ComparisonModel,
        classical: ComparisonModel,
    ) -> AlignedModelPair:
        ...


@dataclass(frozen=True)
class NativeQueryPolicy:
    policy_id: str = "native_query"

    def align(self, quantum: ComparisonModel, classical: ComparisonModel) -> AlignedModelPair:
        if ResourceType.QUERY not in quantum.resource_types or ResourceType.QUERY not in classical.resource_types:
            raise ValueError("NativeQueryPolicy requires query cost on both models.")
        allowed_access = {AccessType.BLACK_BOX, AccessType.QUANTUM_ORACLE}
        if quantum.access_type not in allowed_access or classical.access_type not in allowed_access:
            raise ValueError("NativeQueryPolicy requires black-box/oracle access on both models.")
        q = replace(quantum, resource_types=(ResourceType.QUERY,))
        c = replace(classical, resource_types=(ResourceType.QUERY,))
        return AlignedModelPair(quantum, classical, q, c, self.policy_id, ())


@dataclass(frozen=True)
class MatchedAccessPolicy:
    target_access: AccessType
    policy_id: str = "matched_access"

    def align(self, quantum: ComparisonModel, classical: ComparisonModel) -> AlignedModelPair:
        target_oracle = OracleType.SAMPLE_QUERY_ORACLE if self.target_access is AccessType.SAMPLE_QUERY else None
        q = replace(quantum, access_type=self.target_access, oracle_type=(target_oracle or quantum.oracle_type))
        c = replace(classical, access_type=self.target_access, oracle_type=(target_oracle or classical.oracle_type))
        dimensions = () if (quantum.access_type == classical.access_type == self.target_access) else ("access",)
        access_edges = tuple(
            make_conversion_edge(AlignmentDimension.ACCESS, model.access_type.value, self.target_access.value)
            for model in (quantum, classical)
            if model.access_type != self.target_access
        )
        oracle_edges = ()
        if target_oracle is not None:
            oracle_edges = tuple(
                make_conversion_edge(AlignmentDimension.ORACLE, model.oracle_type.value, target_oracle.value)
                for model in (quantum, classical)
                if model.oracle_type != target_oracle
            )
        edges = access_edges + oracle_edges
        return AlignedModelPair(quantum, classical, q, c, self.policy_id, dimensions, edges)


@dataclass(frozen=True)
class FullOutputPolicy:
    target_output: OutputType = OutputType.CLASSICAL_VECTOR
    policy_id: str = "full_output"

    def align(self, quantum: ComparisonModel, classical: ComparisonModel) -> AlignedModelPair:
        q_changed = quantum.output_type != self.target_output
        c_changed = classical.output_type != self.target_output
        q = replace(
            quantum,
            output_type=self.target_output,
            cost_model_id=(f"{quantum.cost_model_id}+full_output" if q_changed else quantum.cost_model_id),
        )
        c = replace(
            classical,
            output_type=self.target_output,
            cost_model_id=(f"{classical.cost_model_id}+full_output" if c_changed else classical.cost_model_id),
        )
        dimensions = ("output",) if q_changed or c_changed else ()
        edges = tuple(
            make_conversion_edge(AlignmentDimension.OUTPUT, model.output_type.value, self.target_output.value)
            for model in (quantum, classical)
            if model.output_type != self.target_output
        )
        return AlignedModelPair(quantum, classical, q, c, self.policy_id, dimensions, edges)


@dataclass(frozen=True)
class EndToEndPolicy:
    policy_id: str = "end_to_end"

    def align(self, quantum: ComparisonModel, classical: ComparisonModel) -> AlignedModelPair:
        required = (ResourceType.PREPROCESSING, ResourceType.WALL_TIME)

        def add_required(model: ComparisonModel) -> ComparisonModel:
            resources = tuple(dict.fromkeys((*model.resource_types, *required)))
            return replace(model, resource_types=resources)

        q = add_required(quantum)
        c = add_required(classical)
        dimensions = () if (q.resource_types == quantum.resource_types and c.resource_types == classical.resource_types) else (
            "resources",
            "preprocessing",
        )
        edges = ()
        if dimensions:
            edges = (make_conversion_edge(AlignmentDimension.RESOURCES, "native_query", "end_to_end_resource"),)
        return AlignedModelPair(quantum, classical, q, c, self.policy_id, dimensions, edges)
