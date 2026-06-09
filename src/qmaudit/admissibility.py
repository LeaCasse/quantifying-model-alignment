from __future__ import annotations

from dataclasses import dataclass

from .alignment import AlignedModelPair, AlignmentPolicy
from .models import ComparisonModel


@dataclass(frozen=True)
class AdmissibilityViolation:
    dimension: str
    quantum_value: str
    classical_value: str
    reason: str


@dataclass(frozen=True)
class AdmissibilityReport:
    admissible: bool
    violations: tuple[AdmissibilityViolation, ...]
    aligned_pair: AlignedModelPair | None = None


def assess_admissibility(
    quantum: ComparisonModel,
    classical: ComparisonModel,
    policy: AlignmentPolicy,
) -> AdmissibilityReport:
    try:
        pair = policy.align(quantum, classical)
    except ValueError as error:
        return AdmissibilityReport(
            admissible=False,
            violations=(
                AdmissibilityViolation(
                    dimension="policy",
                    quantum_value=quantum.model_id,
                    classical_value=classical.model_id,
                    reason=str(error),
                ),
            ),
            aligned_pair=None,
        )

    q = pair.quantum_aligned
    c = pair.classical_aligned
    violations: list[AdmissibilityViolation] = []

    if q.task_id != c.task_id:
        violations.append(
            AdmissibilityViolation("task", q.task_id, c.task_id, "Aligned models must solve the same task.")
        )
    if q.output_type != c.output_type:
        violations.append(
            AdmissibilityViolation(
                "output",
                q.output_type.value,
                c.output_type.value,
                "Aligned models must expose the same output type.",
            )
        )
    if q.accuracy.epsilon != c.accuracy.epsilon:
        violations.append(
            AdmissibilityViolation(
                "epsilon",
                str(q.accuracy.epsilon),
                str(c.accuracy.epsilon),
                "Aligned models must use the same accuracy tolerance.",
            )
        )
    if q.accuracy.delta != c.accuracy.delta:
        violations.append(
            AdmissibilityViolation(
                "delta",
                str(q.accuracy.delta),
                str(c.accuracy.delta),
                "Aligned models must use the same failure probability.",
            )
        )
    if q.access_type != c.access_type:
        violations.append(
            AdmissibilityViolation(
                "access",
                q.access_type.value,
                c.access_type.value,
                "Aligned models must use the same access interface.",
            )
        )
    if set(q.resource_types) != set(c.resource_types):
        violations.append(
            AdmissibilityViolation(
                "resources",
                ",".join(resource.value for resource in q.resource_types),
                ",".join(resource.value for resource in c.resource_types),
                "Aligned models must count the same resource dimensions.",
            )
        )
    if q.preprocessing.reusable and q.preprocessing.build_cost_id is None:
        violations.append(
            AdmissibilityViolation(
                "preprocessing",
                "missing build cost",
                "declared",
                "Reusable quantum preprocessing requires a declared build cost.",
            )
        )
    if c.preprocessing.reusable and c.preprocessing.build_cost_id is None:
        violations.append(
            AdmissibilityViolation(
                "preprocessing",
                "declared",
                "missing build cost",
                "Reusable classical preprocessing requires a declared build cost.",
            )
        )

    return AdmissibilityReport(admissible=not violations, violations=tuple(violations), aligned_pair=pair)
