from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .cost_registry import CostRegistry
from .resources import ResourceModelRegistry, meet_certification_ceilings
from .scientific import CandidateAudit, ScientificClaim, ScientificSummary


@dataclass(frozen=True)
class CostInterval:
    """Positive partial interval for one cost quantity.

    A missing endpoint denotes that the corresponding bound is not certified.
    Defined endpoints must be finite and strictly positive.
    """

    lower: float | None = None
    upper: float | None = None

    def __post_init__(self) -> None:
        for name in ("lower", "upper"):
            value = getattr(self, name)
            if value is None:
                continue
            numeric = float(value)
            if not math.isfinite(numeric) or numeric <= 0.0:
                raise ValueError(f"{name} must be finite and strictly positive when defined.")
            object.__setattr__(self, name, numeric)
        if self.lower is not None and self.upper is not None and self.lower > self.upper:
            raise ValueError("Cost interval lower bound cannot exceed its upper bound.")

    @classmethod
    def exact(cls, value: float) -> CostInterval:
        return cls(value, value)

    def to_dict(self) -> dict[str, float | None]:
        return {"lower": self.lower, "upper": self.upper}


def ratio_interval(classical: CostInterval, quantum: CostInterval) -> CostInterval:
    """Propagate positive cost intervals through ``C_classical / C_quantum``."""

    lower = None
    upper = None
    if classical.lower is not None and quantum.upper is not None:
        lower = classical.lower / quantum.upper
    if classical.upper is not None and quantum.lower is not None:
        upper = classical.upper / quantum.lower
    return CostInterval(lower=lower, upper=upper)


def sum_cost_intervals(intervals: Iterable[CostInterval]) -> CostInterval:
    values = tuple(intervals)
    if not values:
        raise ValueError("At least one component interval is required.")
    lower = (
        None if any(item.lower is None for item in values) else sum(item.lower for item in values)
    )
    upper = (
        None if any(item.upper is None for item in values) else sum(item.upper for item in values)
    )
    return CostInterval(lower=lower, upper=upper)


@dataclass(frozen=True)
class AlignmentSoundnessCertificate:
    claim_id: str
    candidate_id: str
    native_quantum_cost: tuple[float, ...]
    native_classical_cost: tuple[float, ...]
    aligned_quantum_cost: tuple[float, ...]
    aligned_classical_cost: tuple[float, ...]
    quantum_multiplier: tuple[float, ...]
    classical_multiplier: tuple[float, ...]
    native_ratio: tuple[float, ...]
    transported_ratio: tuple[float, ...]
    aligned_ratio: tuple[float, ...]
    pairwise_ratio_residual: float
    transport_residual: float
    pairwise_ratio_relative_residual: float
    transport_relative_residual: float
    certification_ceiling: str
    conversion_count: int

    def __post_init__(self) -> None:
        arrays = [
            self.native_quantum_cost,
            self.native_classical_cost,
            self.aligned_quantum_cost,
            self.aligned_classical_cost,
            self.quantum_multiplier,
            self.classical_multiplier,
            self.native_ratio,
            self.transported_ratio,
            self.aligned_ratio,
        ]
        lengths = {len(values) for values in arrays}
        if lengths == {0} or len(lengths) != 1:
            raise ValueError("All certificate series must be non-empty and have equal length.")
        if any(
            any(not math.isfinite(value) or value <= 0.0 for value in series) for series in arrays
        ):
            raise ValueError("Alignment soundness series must be positive and finite.")
        for residual in (
            self.pairwise_ratio_residual,
            self.transport_residual,
            self.pairwise_ratio_relative_residual,
            self.transport_relative_residual,
        ):
            if not math.isfinite(residual) or residual < 0.0:
                raise ValueError("Certificate residuals must be finite and non-negative.")

    @property
    def passed(self) -> bool:
        return (
            self.pairwise_ratio_relative_residual <= 1e-12
            and self.transport_relative_residual <= 1e-12
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "candidate_id": self.candidate_id,
            "native_quantum_cost": list(self.native_quantum_cost),
            "native_classical_cost": list(self.native_classical_cost),
            "aligned_quantum_cost": list(self.aligned_quantum_cost),
            "aligned_classical_cost": list(self.aligned_classical_cost),
            "quantum_multiplier": list(self.quantum_multiplier),
            "classical_multiplier": list(self.classical_multiplier),
            "native_ratio": list(self.native_ratio),
            "transported_ratio": list(self.transported_ratio),
            "aligned_ratio": list(self.aligned_ratio),
            "pairwise_ratio_residual": self.pairwise_ratio_residual,
            "transport_residual": self.transport_residual,
            "pairwise_ratio_relative_residual": self.pairwise_ratio_relative_residual,
            "transport_relative_residual": self.transport_relative_residual,
            "certification_ceiling": self.certification_ceiling,
            "conversion_count": self.conversion_count,
            "passed": self.passed,
        }


def certify_executed_alignment(
    claim: ScientificClaim,
    candidate: CandidateAudit,
    cost_registry: CostRegistry,
    resource_registry: ResourceModelRegistry,
) -> AlignmentSoundnessCertificate:
    if not candidate.admitted or candidate.admissibility.alignment_result is None:
        raise ValueError("An admitted candidate with an executed alignment is required.")
    if not claim.problem_sizes:
        raise ValueError("A numeric evaluation grid is required.")
    result = candidate.admissibility.alignment_result
    if not result.execution_complete:
        raise ValueError("Alignment execution must be complete.")

    sizes = np.asarray(claim.problem_sizes, dtype=float)
    q_native = cost_registry.evaluate(result.quantum_source, sizes).values
    c_native = cost_registry.evaluate(result.classical_source, sizes).values
    q_aligned = cost_registry.evaluate(result.quantum_aligned, sizes).values
    c_aligned = cost_registry.evaluate(result.classical_aligned, sizes).values

    q_multiplier = q_aligned / q_native
    c_multiplier = c_aligned / c_native
    native_ratio = c_native / q_native
    transported_ratio = native_ratio * c_multiplier / q_multiplier
    aligned_ratio = c_aligned / q_aligned

    pairwise = np.asarray(candidate.pairwise_ratio, dtype=float)
    if pairwise.shape != aligned_ratio.shape:
        raise ValueError("Candidate pairwise ratio does not match the evaluation grid.")

    ceilings = (
        resource_registry.for_cost_model(
            result.quantum_aligned.cost_model_id
        ).certification_ceiling,
        resource_registry.for_cost_model(
            result.classical_aligned.cost_model_id
        ).certification_ceiling,
    )
    return AlignmentSoundnessCertificate(
        claim_id=claim.claim_id,
        candidate_id=candidate.candidate_id,
        native_quantum_cost=tuple(float(value) for value in q_native),
        native_classical_cost=tuple(float(value) for value in c_native),
        aligned_quantum_cost=tuple(float(value) for value in q_aligned),
        aligned_classical_cost=tuple(float(value) for value in c_aligned),
        quantum_multiplier=tuple(float(value) for value in q_multiplier),
        classical_multiplier=tuple(float(value) for value in c_multiplier),
        native_ratio=tuple(float(value) for value in native_ratio),
        transported_ratio=tuple(float(value) for value in transported_ratio),
        aligned_ratio=tuple(float(value) for value in aligned_ratio),
        pairwise_ratio_residual=float(np.max(np.abs(pairwise - aligned_ratio))),
        transport_residual=float(np.max(np.abs(transported_ratio - aligned_ratio))),
        pairwise_ratio_relative_residual=float(
            np.max(np.abs(pairwise - aligned_ratio) / np.maximum(np.abs(aligned_ratio), 1.0))
        ),
        transport_relative_residual=float(
            np.max(
                np.abs(transported_ratio - aligned_ratio) / np.maximum(np.abs(aligned_ratio), 1.0)
            )
        ),
        certification_ceiling=meet_certification_ceilings(*ceilings),
        conversion_count=len(result.conversion_trace),
    )


def build_alignment_soundness_report(
    summary: ScientificSummary,
    cost_registry: CostRegistry,
    resource_registry: ResourceModelRegistry,
) -> tuple[AlignmentSoundnessCertificate, ...]:
    certificates: list[AlignmentSoundnessCertificate] = []
    for claim in summary.claims:
        if not claim.problem_sizes:
            continue
        for candidate in claim.classical_candidates:
            if candidate.admitted:
                certificates.append(
                    certify_executed_alignment(claim, candidate, cost_registry, resource_registry)
                )
    return tuple(certificates)


def hhl_total_interval_gate(claim: ScientificClaim) -> dict[str, Any]:
    """Return the executable non-promotion certificate for HHL full-vector evidence."""

    if claim.claim_id != "hhl:full_vector":
        raise ValueError("The HHL total-interval gate is defined only for hhl:full_vector.")
    components = tuple(claim.diagnostics.get("component_evidence", ()))
    promotable = [item for item in components if item.get("promotable_to_claim_interval") is True]
    global_evidence = claim.global_evidence
    passed = (
        not promotable
        and global_evidence.lower is None
        and global_evidence.upper is None
        and global_evidence.point is None
        and global_evidence.tau.value == "indeterminate"
    )
    return {
        "claim_id": claim.claim_id,
        "required_total_scope": "full_aligned_end_to_end_cost",
        "component_evidence_count": len(components),
        "promotable_component_count": len(promotable),
        "global_tau": global_evidence.tau.value,
        "passed": passed,
        "reason": (
            "No component bound has a compatible total-cost scope; the global ratio remains "
            "indeterminate."
        ),
    }
