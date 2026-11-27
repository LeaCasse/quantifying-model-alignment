from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .alignment import AlignmentPolicy, AlignmentResult
from .cost_registry import CostRegistry
from .models import ComparisonModel, model_differences


@dataclass(frozen=True)
class AdmissibilityViolation:
    dimension: str
    quantum_value: str
    classical_value: str
    reason: str
    required_conversion: str = ""
    missing_cost_model_id: str = ""
    code: str = "MODEL_MISMATCH"
    category: str = "admissibility"
    domain_predicate: str = ""
    observed_parameters: tuple[tuple[str, str], ...] = ()

    def to_row(
        self,
        quantum_model_id: str = "",
        classical_model_id: str = "",
        policy_id: str = "",
    ) -> dict[str, str]:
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
            "code": self.code,
            "category": self.category,
            "domain_predicate": self.domain_predicate,
            "observed_parameters": ";".join(
                f"{key}={value}" for key, value in self.observed_parameters
            ),
        }


@dataclass(frozen=True)
class AdmissibilityReport:
    admissible: bool
    violations: tuple[AdmissibilityViolation, ...]
    aligned_pair: AlignmentResult | None = None

    @property
    def alignment_result(self) -> AlignmentResult | None:
        return self.aligned_pair

    def to_dict(self) -> dict:
        return {
            "admissible": self.admissible,
            "violations": [violation.to_row() for violation in self.violations],
            "alignment_result": (
                None if self.aligned_pair is None else self.aligned_pair.to_dict()
            ),
        }


def _model_parameters(model: ComparisonModel) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((str(key), str(value)) for key, value in model.parameters.items()))


def _execution_failure_violation(
    error: Exception,
    quantum: ComparisonModel,
    classical: ComparisonModel,
) -> AdmissibilityViolation:
    message = str(error)
    missing = re.search(r"Unregistered cost model ['\"]([^'\"]+)['\"]", message)
    if missing:
        cost_model_id = missing.group(1)
        side = (
            "quantum"
            if quantum.cost_model_id == cost_model_id
            else "classical"
            if classical.cost_model_id == cost_model_id
            else "aligned_or_conversion_target"
        )
        return AdmissibilityViolation(
            dimension="cost_model",
            quantum_value=quantum.cost_model_id,
            classical_value=classical.cost_model_id,
            reason=message,
            required_conversion="registered_executable_cost_model",
            missing_cost_model_id=cost_model_id,
            code="MISSING_COST_MODEL",
            category="cost",
            observed_parameters=(("side", side),),
        )
    if " domain:" in message or message.startswith(
        ("Grover domain:", "HHL domain:", "Recommendation domain:", "QRU empirical domain:")
    ):
        return AdmissibilityViolation(
            dimension="domain",
            quantum_value=quantum.model_id,
            classical_value=classical.model_id,
            reason=message,
            required_conversion="domain_valid_cost_evaluation",
            code="COST_DOMAIN_FAILURE",
            category="domain",
            domain_predicate=message,
            observed_parameters=(
                *((f"quantum.{key}", value) for key, value in _model_parameters(quantum)),
                *((f"classical.{key}", value) for key, value in _model_parameters(classical)),
            ),
        )
    return AdmissibilityViolation(
        dimension="policy",
        quantum_value=quantum.model_id,
        classical_value=classical.model_id,
        reason=message,
        required_conversion="executable_policy_conversion",
        code="ALIGNMENT_EXECUTION_FAILURE",
        category="alignment",
    )


def _value(model: ComparisonModel, name: str) -> str:
    value = getattr(model, name)
    if hasattr(value, "value"):
        return value.value
    if isinstance(value, tuple):
        return ",".join(getattr(item, "value", str(item)) for item in value)
    return str(value)


def _validate_trace_coverage(pair: AlignmentResult) -> list[AdmissibilityViolation]:
    """Require every model mutation to be explicitly recorded by an executed edge."""
    violations: list[AdmissibilityViolation] = []
    for side, source, target in (
        ("quantum", pair.quantum_source, pair.quantum_aligned),
        ("classical", pair.classical_source, pair.classical_aligned),
    ):
        differences = model_differences(source, target)
        side_executions = [
            execution for execution in pair.conversion_trace if execution.side == side
        ]
        covered_fields = {
            field for execution in side_executions for field in execution.changed_fields
        }
        for field in sorted(differences):
            if field not in covered_fields:
                violations.append(
                    AdmissibilityViolation(
                        dimension="trace",
                        quantum_value=side if side == "quantum" else "",
                        classical_value=side if side == "classical" else "",
                        reason=(
                            f"{side} field '{field}' changed without an executed conversion "
                            "whose trace records that field."
                        ),
                        required_conversion=f"executed_conversion_covering_{field}",
                    )
                )
        for execution in side_executions:
            actual_changed = {
                key
                for key in execution.source_model
                if execution.source_model.get(key) != execution.target_model.get(key)
            }
            undeclared = set(execution.changed_fields) - actual_changed
            if undeclared:
                violations.append(
                    AdmissibilityViolation(
                        dimension="trace",
                        quantum_value=execution.conversion_id,
                        classical_value=side,
                        reason=(
                            "Conversion trace declares fields that did not change: "
                            + ", ".join(sorted(undeclared))
                        ),
                    )
                )
    return violations


def assess_admissibility(
    quantum: ComparisonModel,
    classical: ComparisonModel,
    policy: AlignmentPolicy,
    *,
    registry: CostRegistry | None = None,
    problem_sizes: np.ndarray | None = None,
    require_executed_trace: bool = False,
) -> AdmissibilityReport:
    try:
        pair = policy.align(
            quantum,
            classical,
            registry=registry,
            problem_sizes=problem_sizes,
        )
    except (KeyError, ValueError) as error:
        return AdmissibilityReport(
            admissible=False,
            violations=(_execution_failure_violation(error, quantum, classical),),
            aligned_pair=None,
        )

    q = pair.quantum_aligned
    c = pair.classical_aligned
    violations: list[AdmissibilityViolation] = []

    if require_executed_trace and not pair.execution_complete:
        violations.append(
            AdmissibilityViolation(
                "trace",
                q.model_id,
                c.model_id,
                "Scientific claims require an executed conversion trace.",
                required_conversion="executed_alignment_result",
            )
        )
    if pair.execution_complete:
        violations.extend(_validate_trace_coverage(pair))
        for execution in pair.conversion_trace:
            if not execution.domain_valid:
                violations.append(
                    AdmissibilityViolation(
                        dimension="domain",
                        quantum_value=execution.conversion_id,
                        classical_value=execution.side,
                        reason=execution.domain_message,
                        required_conversion="domain_valid_conversion",
                        code="CONVERSION_DOMAIN_FAILURE",
                        category="domain",
                        domain_predicate=execution.domain_message,
                    )
                )
            if not execution.error_transform_id:
                violations.append(
                    AdmissibilityViolation(
                        "accuracy",
                        execution.conversion_id,
                        execution.side,
                        "Every conversion requires an explicit error transformation.",
                    )
                )

    if registry is not None and problem_sizes is not None:
        for side, model in (("quantum", q), ("classical", c)):
            try:
                registry.evaluate(model, problem_sizes)
            except (KeyError, ValueError) as error:
                violation = _execution_failure_violation(error, q, c)
                violations.append(
                    AdmissibilityViolation(
                        dimension=violation.dimension,
                        quantum_value=violation.quantum_value,
                        classical_value=violation.classical_value,
                        reason=violation.reason,
                        required_conversion=violation.required_conversion,
                        missing_cost_model_id=violation.missing_cost_model_id,
                        code=violation.code,
                        category=violation.category,
                        domain_predicate=violation.domain_predicate,
                        observed_parameters=(
                            *violation.observed_parameters,
                            ("failed_side", side),
                        ),
                    )
                )

    comparisons = (
        ("task", "task_id", "Aligned models must solve the same task."),
        (
            "input",
            "input_type",
            "Aligned models must expose the same input representation after conversion.",
        ),
        (
            "oracle",
            "oracle_type",
            "Aligned models must expose the same oracle interface after conversion.",
        ),
        (
            "output",
            "output_type",
            "Aligned models must expose the same output type after conversion.",
        ),
        (
            "access",
            "access_type",
            "Aligned models must expose the same access interface after conversion.",
        ),
    )
    for dimension, field, reason in comparisons:
        if getattr(q, field) != getattr(c, field):
            violations.append(
                AdmissibilityViolation(
                    dimension,
                    _value(q, field),
                    _value(c, field),
                    reason,
                    required_conversion=f"executed_{dimension}_conversion",
                )
            )

    if q.accuracy.semantic_key() != c.accuracy.semantic_key():
        violations.append(
            AdmissibilityViolation(
                "accuracy",
                str(q.accuracy.to_dict()),
                str(c.accuracy.to_dict()),
                "Aligned models must use the same error metric, norm, tolerance and success event.",
                required_conversion="executed_accuracy_conversion",
            )
        )
    if set(q.resource_types) != set(c.resource_types):
        violations.append(
            AdmissibilityViolation(
                "resources",
                _value(q, "resource_types"),
                _value(c, "resource_types"),
                "Aligned models must expose the same resource axes before scalar or Pareto comparison.",
                required_conversion="executed_resource_accounting",
            )
        )
    for side, model in (("quantum", q), ("classical", c)):
        if model.preprocessing.reusable and model.preprocessing.build_cost_id is None:
            violations.append(
                AdmissibilityViolation(
                    "preprocessing",
                    side,
                    "missing build cost",
                    "Reusable preprocessing requires a declared build cost.",
                )
            )

    return AdmissibilityReport(
        admissible=not violations,
        violations=tuple(violations),
        aligned_pair=pair,
    )
