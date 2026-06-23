from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .alignment import AlignedModelPair, AlignmentPolicy
from .enums import AlignmentDimension
from .models import ComparisonModel
from .reporting import write_csv, write_json


@dataclass(frozen=True)
class AdmissibilityViolation:
    dimension: str
    quantum_value: str
    classical_value: str
    reason: str
    required_conversion: str = ""
    missing_cost_model_id: str = ""

    def to_row(self, quantum_model_id: str = "", classical_model_id: str = "", policy_id: str = "") -> dict[str, str]:
        return {
            "quantum_model_id": quantum_model_id,
            "classical_model_id": classical_model_id,
            "policy_id": policy_id,
            "dimension": self.dimension,
            "quantum_value": self.quantum_value,
            "classical_value": self.classical_value,
            "reason": self.reason,
            "required_conversion": self.required_conversion,
            "missing_cost_model_id": self.missing_cost_model_id,
        }


@dataclass(frozen=True)
class AdmissibilityReport:
    admissible: bool
    violations: tuple[AdmissibilityViolation, ...]
    aligned_pair: AlignedModelPair | None = None


def _converted(pair: AlignedModelPair, dimension: AlignmentDimension) -> bool:
    return any(edge.dimension is dimension for edge in pair.conversion_trace)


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
                    required_conversion="policy_conversion_edge",
                ),
            ),
            aligned_pair=None,
        )

    q = pair.quantum_aligned
    c = pair.classical_aligned
    violations: list[AdmissibilityViolation] = []

    if q.task_id != c.task_id:
        violations.append(AdmissibilityViolation("task", q.task_id, c.task_id, "Aligned models must solve the same task."))
    if q.input_type != c.input_type and not _converted(pair, AlignmentDimension.INPUT):
        violations.append(AdmissibilityViolation(
            "input", q.input_type.value, c.input_type.value,
            "Aligned models must use compatible input representation unless a costed conversion is declared.",
            required_conversion="input_conversion_edge",
            missing_cost_model_id=f"input:{q.input_type.value}->{c.input_type.value}",
        ))
    if q.oracle_type != c.oracle_type and not _converted(pair, AlignmentDimension.ORACLE):
        # NONE on the classical side is allowed only if the task is explicitly non-oracular after policy alignment.
        if q.oracle_type.value != "none" or c.oracle_type.value != "none":
            violations.append(AdmissibilityViolation(
                "oracle", q.oracle_type.value, c.oracle_type.value,
                "Oracle primitives differ without a declared reversible/oracle conversion cost.",
                required_conversion="oracle_conversion_edge",
                missing_cost_model_id=f"oracle:{q.oracle_type.value}->{c.oracle_type.value}",
            ))
    if q.output_type != c.output_type:
        violations.append(AdmissibilityViolation(
            "output", q.output_type.value, c.output_type.value,
            "Aligned models must expose the same output type.", required_conversion="output_conversion_edge"
        ))
    if q.accuracy.epsilon != c.accuracy.epsilon:
        violations.append(AdmissibilityViolation("epsilon", str(q.accuracy.epsilon), str(c.accuracy.epsilon), "Aligned models must use the same accuracy tolerance."))
    if q.accuracy.delta != c.accuracy.delta:
        violations.append(AdmissibilityViolation("delta", str(q.accuracy.delta), str(c.accuracy.delta), "Aligned models must use the same failure probability."))
    if q.access_type != c.access_type:
        violations.append(AdmissibilityViolation(
            "access", q.access_type.value, c.access_type.value,
            "Aligned models must use the same access interface.", required_conversion="access_conversion_edge"
        ))
    if set(q.resource_types) != set(c.resource_types):
        violations.append(AdmissibilityViolation(
            "resources",
            ",".join(resource.value for resource in q.resource_types),
            ",".join(resource.value for resource in c.resource_types),
            "Aligned models must count the same resource dimensions.",
            required_conversion="resource_conversion_edge",
        ))
    if q.preprocessing.reusable and q.preprocessing.build_cost_id is None:
        violations.append(AdmissibilityViolation("preprocessing", "missing build cost", "declared", "Reusable quantum preprocessing requires a declared build cost."))
    if c.preprocessing.reusable and c.preprocessing.build_cost_id is None:
        violations.append(AdmissibilityViolation("preprocessing", "declared", "missing build cost", "Reusable classical preprocessing requires a declared build cost."))

    return AdmissibilityReport(admissible=not violations, violations=tuple(violations), aligned_pair=pair)


def export_admissibility_rejections(outputs_root: Path, rows: list[dict[str, str]]) -> None:
    write_csv(outputs_root / "tables" / "admissibility_rejections.csv", rows)
    write_json(outputs_root / "reports" / "admissibility_rejections.json", {"rows": rows})
