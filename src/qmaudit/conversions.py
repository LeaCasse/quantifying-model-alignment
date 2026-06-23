from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .enums import AlignmentDimension, ConversionKind, EvidenceType
from .reporting import write_csv


@dataclass(frozen=True)
class ConversionEdge:
    conversion_id: str
    dimension: AlignmentDimension
    source_value: str
    target_value: str
    cost_transform_id: str
    evidence_type: EvidenceType
    assumptions: tuple[str, ...] = ()
    error_transform: str = "identity_or_declared"

    @property
    def trace_row(self) -> dict[str, str]:
        return {
            "conversion_id": self.conversion_id,
            "dimension": self.dimension.value,
            "source_value": self.source_value,
            "target_value": self.target_value,
            "cost_transform_id": self.cost_transform_id,
            "evidence_type": self.evidence_type.value,
            "error_transform": self.error_transform,
            "assumptions": "; ".join(self.assumptions),
        }


def identity_edge(dimension: AlignmentDimension, value: str) -> ConversionEdge:
    return ConversionEdge(
        conversion_id=f"identity:{dimension.value}:{value}",
        dimension=dimension,
        source_value=value,
        target_value=value,
        cost_transform_id="identity",
        evidence_type=EvidenceType.EXACT,
        assumptions=("No semantic change in this dimension.",),
    )


def make_conversion_edge(dimension: AlignmentDimension, source: str, target: str) -> ConversionEdge:
    if source == target:
        return identity_edge(dimension, source)
    cid = f"{dimension.value}:{source}->{target}"
    if dimension is AlignmentDimension.OUTPUT and source == "quantum_state" and target == "classical_vector":
        return ConversionEdge(
            cid,
            dimension,
            source,
            target,
            "quantum_state_to_full_classical_vector_lower_bound",
            EvidenceType.LOWER_BOUND,
            ("At least the explicit output size must be paid; tomography is not assumed equivalent.",),
        )
    if dimension is AlignmentDimension.OUTPUT and source == "quantum_state" and target in {"classical_scalar", "expectation_value"}:
        return ConversionEdge(
            cid,
            dimension,
            source,
            target,
            "bounded_observable_estimation",
            EvidenceType.UPPER_BOUND,
            ("Observable estimation requires an explicit precision/failure budget.",),
        )
    if dimension is AlignmentDimension.ACCESS and target == "sample_query":
        return ConversionEdge(
            cid,
            dimension,
            source,
            target,
            "build_sample_query_structure",
            EvidenceType.STYLIZED_PROXY,
            ("Sample/query construction cost must be declared and amortized separately.",),
        )
    if dimension is AlignmentDimension.ORACLE and target == "sample_query_oracle":
        return ConversionEdge(
            cid,
            dimension,
            source,
            target,
            "declare_sample_query_oracle_interface",
            EvidenceType.STYLIZED_PROXY,
            ("The structured-access interface is treated as an explicit sample/query primitive under the matched-access policy.",),
        )
    if dimension is AlignmentDimension.ORACLE and source in {"boolean_predicate", "reversible_predicate"} and target in {"reversible_predicate", "phase_oracle"}:
        return ConversionEdge(
            cid,
            dimension,
            source,
            target,
            "reversible_or_phase_oracle_conversion",
            EvidenceType.UPPER_BOUND,
            ("Predicate-to-oracle conversion requires reversible implementation accounting.",),
        )
    if dimension is AlignmentDimension.RESOURCES:
        return ConversionEdge(
            cid,
            dimension,
            source,
            target,
            "resource_vector_embedding",
            EvidenceType.EXACT,
            ("Resource vectors are embedded with declared zero/absent dimensions only when explicit.",),
        )
    raise ValueError(f"Missing costed conversion edge for {dimension.value}: {source!r} -> {target!r}.")


def export_conversion_edges(outputs_root: Path) -> None:
    examples = [
        make_conversion_edge(AlignmentDimension.OUTPUT, "quantum_state", "classical_scalar"),
        make_conversion_edge(AlignmentDimension.OUTPUT, "quantum_state", "classical_vector"),
        make_conversion_edge(AlignmentDimension.ACCESS, "explicit", "sample_query"),
        make_conversion_edge(AlignmentDimension.ORACLE, "boolean_predicate", "reversible_predicate"),
        make_conversion_edge(AlignmentDimension.ORACLE, "reversible_predicate", "phase_oracle"),
        make_conversion_edge(AlignmentDimension.RESOURCES, "native_query", "end_to_end_resource"),
    ]
    write_csv(outputs_root / "tables" / "conversion_edges.csv", [edge.trace_row for edge in examples])
