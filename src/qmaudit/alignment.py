from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Protocol

import numpy as np

from .canonical import content_hash
from .conversions import ConversionEdge, ConversionExecution, make_conversion_edge
from .cost_registry import CostEvaluation, CostRegistry
from .enums import AccessType, AlignmentDimension, OracleType, OutputType, ResourceType
from .models import ComparisonModel


@dataclass(frozen=True)
class AlignmentResult:
    quantum_source: ComparisonModel
    classical_source: ComparisonModel
    quantum_aligned: ComparisonModel
    classical_aligned: ComparisonModel
    policy_id: str
    aligned_dimensions: tuple[str, ...]
    conversion_trace: tuple[ConversionExecution, ...] = ()
    execution_complete: bool = False

    def __post_init__(self) -> None:
        if not self.policy_id.strip():
            raise ValueError("policy_id must not be empty.")
        ordered = sorted(self.conversion_trace, key=lambda execution: execution.sequence_index)
        if list(self.conversion_trace) != ordered:
            raise ValueError("Conversion executions must be stored in sequence order.")
        indices = [execution.sequence_index for execution in self.conversion_trace]
        if indices and indices != list(range(len(indices))):
            raise ValueError("Conversion execution indices must be contiguous from zero.")
        for side in ("quantum", "classical"):
            side_trace = [
                execution for execution in self.conversion_trace if execution.side == side
            ]
            for previous, current in pairwise(side_trace):
                if previous.target_model != current.source_model:
                    raise ValueError(
                        f"Non-contiguous {side} conversion trace between "
                        f"{previous.conversion_id} and {current.conversion_id}."
                    )
        if self.execution_complete:
            final_by_side = {
                "quantum": self.quantum_source.to_dict(),
                "classical": self.classical_source.to_dict(),
            }
            for execution in self.conversion_trace:
                final_by_side[execution.side] = execution.target_model
            if final_by_side["quantum"] != self.quantum_aligned.to_dict():
                raise ValueError("Quantum trace does not terminate at quantum_aligned.")
            if final_by_side["classical"] != self.classical_aligned.to_dict():
                raise ValueError("Classical trace does not terminate at classical_aligned.")

    # Backward-compatible names used by existing callers.
    @property
    def quantum_native(self) -> ComparisonModel:
        return self.quantum_source

    @property
    def classical_native(self) -> ComparisonModel:
        return self.classical_source

    def to_dict(self) -> dict:
        payload = {
            "policy_id": self.policy_id,
            "execution_complete": self.execution_complete,
            "aligned_dimensions": list(self.aligned_dimensions),
            "quantum_source": self.quantum_source.to_dict(),
            "classical_source": self.classical_source.to_dict(),
            "quantum_aligned": self.quantum_aligned.to_dict(),
            "classical_aligned": self.classical_aligned.to_dict(),
            "conversion_trace": [execution.to_dict() for execution in self.conversion_trace],
        }
        payload["alignment_hash"] = content_hash(payload)
        return payload


# Old name retained as a compatibility alias.
AlignedModelPair = AlignmentResult


class AlignmentPolicy(Protocol):
    policy_id: str

    def align(
        self,
        quantum: ComparisonModel,
        classical: ComparisonModel,
        *,
        registry: CostRegistry | None = None,
        problem_sizes: np.ndarray | None = None,
    ) -> AlignmentResult: ...


@dataclass(frozen=True)
class ComposedAlignmentPolicy:
    policy_id: str
    quantum_edges: tuple[ConversionEdge, ...] = ()
    classical_edges: tuple[ConversionEdge, ...] = ()

    def align(
        self,
        quantum: ComparisonModel,
        classical: ComparisonModel,
        *,
        registry: CostRegistry | None = None,
        problem_sizes: np.ndarray | None = None,
    ) -> AlignmentResult:
        if (registry is None) != (problem_sizes is None):
            raise ValueError("registry and problem_sizes must be provided together.")
        execution_complete = registry is not None
        q_model = quantum
        c_model = classical
        q_eval: CostEvaluation | None = None
        c_eval: CostEvaluation | None = None
        executions: list[ConversionExecution] = []
        sequence = 0

        for side, edges in (("quantum", self.quantum_edges), ("classical", self.classical_edges)):
            model = q_model if side == "quantum" else c_model
            evaluation = q_eval if side == "quantum" else c_eval
            for edge in edges:
                if execution_complete:
                    assert registry is not None and problem_sizes is not None
                    model, evaluation, execution = edge.execute(
                        model,
                        side=side,
                        sequence_index=sequence,
                        problem_sizes=problem_sizes,
                        registry=registry,
                        previous_evaluation=evaluation,
                    )
                    executions.append(execution)
                    sequence += 1
                else:
                    edge._validate_source(model)
                    model = edge._transform_model(model)
            if side == "quantum":
                q_model, q_eval = model, evaluation
            else:
                c_model, c_eval = model, evaluation

        dimensions = tuple(
            dict.fromkeys(
                edge.dimension.value for edge in (*self.quantum_edges, *self.classical_edges)
            )
        )
        return AlignmentResult(
            quantum_source=quantum,
            classical_source=classical,
            quantum_aligned=q_model,
            classical_aligned=c_model,
            policy_id=self.policy_id,
            aligned_dimensions=dimensions,
            conversion_trace=tuple(executions),
            execution_complete=execution_complete,
        )


@dataclass(frozen=True)
class NativeQueryPolicy:
    policy_id: str = "native_query"

    def align(
        self,
        quantum: ComparisonModel,
        classical: ComparisonModel,
        *,
        registry: CostRegistry | None = None,
        problem_sizes: np.ndarray | None = None,
    ) -> AlignmentResult:
        if (
            ResourceType.QUERY not in quantum.resource_types
            or ResourceType.QUERY not in classical.resource_types
        ):
            raise ValueError("NativeQueryPolicy requires query cost on both models.")
        allowed_access = {AccessType.BLACK_BOX, AccessType.QUANTUM_ORACLE}
        if quantum.access_type not in allowed_access or classical.access_type not in allowed_access:
            raise ValueError("NativeQueryPolicy requires black-box/oracle access on both models.")
        q = replace(quantum, resource_types=(ResourceType.QUERY,))
        c = replace(classical, resource_types=(ResourceType.QUERY,))
        return AlignmentResult(q, c, q, c, self.policy_id, (), (), registry is not None)


@dataclass(frozen=True)
class MatchedAccessPolicy:
    target_access: AccessType
    policy_id: str = "matched_access"

    def align(
        self,
        quantum: ComparisonModel,
        classical: ComparisonModel,
        *,
        registry: CostRegistry | None = None,
        problem_sizes: np.ndarray | None = None,
    ) -> AlignmentResult:
        target_oracle = (
            OracleType.SAMPLE_QUERY_ORACLE
            if self.target_access is AccessType.SAMPLE_QUERY
            else None
        )
        q_edges: list[ConversionEdge] = []
        c_edges: list[ConversionEdge] = []
        for model, edges in ((quantum, q_edges), (classical, c_edges)):
            if model.access_type != self.target_access:
                edges.append(
                    make_conversion_edge(
                        AlignmentDimension.ACCESS,
                        model.access_type.value,
                        self.target_access.value,
                    )
                )
            if target_oracle is not None and model.oracle_type != target_oracle:
                edges.append(
                    make_conversion_edge(
                        AlignmentDimension.ORACLE,
                        model.oracle_type.value,
                        target_oracle.value,
                    )
                )
        return ComposedAlignmentPolicy(self.policy_id, tuple(q_edges), tuple(c_edges)).align(
            quantum, classical, registry=registry, problem_sizes=problem_sizes
        )


@dataclass(frozen=True)
class FullOutputPolicy:
    target_output: OutputType = OutputType.CLASSICAL_VECTOR
    policy_id: str = "full_output"

    def align(
        self,
        quantum: ComparisonModel,
        classical: ComparisonModel,
        *,
        registry: CostRegistry | None = None,
        problem_sizes: np.ndarray | None = None,
    ) -> AlignmentResult:
        q_edges: tuple[ConversionEdge, ...] = ()
        c_edges: tuple[ConversionEdge, ...] = ()
        if quantum.output_type != self.target_output:
            q_edges = (
                make_conversion_edge(
                    AlignmentDimension.OUTPUT,
                    quantum.output_type.value,
                    self.target_output.value,
                    target_cost_model_id=f"{quantum.cost_model_id}+full_output",
                ),
            )
        if classical.output_type != self.target_output:
            c_edges = (
                make_conversion_edge(
                    AlignmentDimension.OUTPUT,
                    classical.output_type.value,
                    self.target_output.value,
                    target_cost_model_id=f"{classical.cost_model_id}+full_output",
                ),
            )
        return ComposedAlignmentPolicy(self.policy_id, q_edges, c_edges).align(
            quantum, classical, registry=registry, problem_sizes=problem_sizes
        )


@dataclass(frozen=True)
class EndToEndPolicy:
    policy_id: str = "end_to_end"

    def align(
        self,
        quantum: ComparisonModel,
        classical: ComparisonModel,
        *,
        registry: CostRegistry | None = None,
        problem_sizes: np.ndarray | None = None,
    ) -> AlignmentResult:
        required = (ResourceType.ABSTRACT_COST, ResourceType.PREPROCESSING)

        def edge_for(model: ComparisonModel) -> tuple[ConversionEdge, ...]:
            if all(resource in model.resource_types for resource in required):
                return ()
            resources = tuple(dict.fromkeys((*model.resource_types, *required)))
            return (
                make_conversion_edge(
                    AlignmentDimension.RESOURCES,
                    "native_query" if model.resource_types == (ResourceType.QUERY,) else "declared",
                    "end_to_end_resource",
                    target_resource_types=resources,
                ),
            )

        return ComposedAlignmentPolicy(
            self.policy_id, edge_for(quantum), edge_for(classical)
        ).align(quantum, classical, registry=registry, problem_sizes=problem_sizes)
