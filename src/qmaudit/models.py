from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from .canonical import to_primitive
from .enums import AccessType, InputType, OracleType, OutputType, ResourceType


@dataclass(frozen=True)
class AccuracySpec:
    epsilon: float
    delta: float
    epsilon_exponent: float = 0.0
    delta_exponent: float = 0.0
    metric: str = "unspecified_positive_error"
    norm: str = "unspecified"
    error_type: str = "absolute"
    output_space: str = "declared_output"
    normalization: str = "declared"
    success_event: str = "error_at_most_epsilon"

    def __post_init__(self) -> None:
        if not math.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("epsilon must be finite and strictly positive.")
        if not math.isfinite(self.delta) or not 0 < self.delta < 1:
            raise ValueError("delta must satisfy 0 < delta < 1.")
        if not math.isfinite(self.epsilon_exponent) or self.epsilon_exponent < 0:
            raise ValueError("epsilon_exponent must be finite and non-negative.")
        if not math.isfinite(self.delta_exponent) or self.delta_exponent < 0:
            raise ValueError("delta_exponent must be finite and non-negative.")
        for name in (
            "metric",
            "norm",
            "error_type",
            "output_space",
            "normalization",
            "success_event",
        ):
            if not str(getattr(self, name)).strip():
                raise ValueError(f"{name} must not be empty.")
        if self.error_type not in {"absolute", "relative", "distributional", "state"}:
            raise ValueError(
                "error_type must be one of absolute, relative, distributional, or state."
            )

    def semantic_key(self) -> tuple[object, ...]:
        return (
            self.epsilon,
            self.delta,
            self.epsilon_exponent,
            self.delta_exponent,
            self.metric,
            self.norm,
            self.error_type,
            self.output_space,
            self.normalization,
            self.success_event,
        )

    def to_dict(self) -> dict:
        return to_primitive(self)


@dataclass(frozen=True)
class PreprocessingSpec:
    build_cost_id: str | None = None
    reusable: bool = False
    amortization_count: int = 1
    memory_cost_id: str | None = None

    def __post_init__(self) -> None:
        if self.amortization_count < 1:
            raise ValueError("amortization_count must be at least one.")
        if self.reusable and self.build_cost_id is None:
            raise ValueError("Reusable preprocessing requires a build_cost_id.")

    def to_dict(self) -> dict:
        return to_primitive(self)


@dataclass(frozen=True)
class ComparisonModel:
    model_id: str
    claim_id: str
    task_id: str
    input_type: InputType | str
    oracle_type: OracleType | str | None
    output_type: OutputType | str
    access_type: AccessType | str
    preprocessing: PreprocessingSpec
    accuracy: AccuracySpec
    resource_types: tuple[ResourceType | str, ...]
    cost_model_id: str
    assumptions: tuple[str, ...] = ()
    citations: tuple[str, ...] = ()
    parameters: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("model_id", "claim_id", "task_id", "cost_model_id"):
            if not str(getattr(self, name)).strip():
                raise ValueError(f"{name} must not be empty.")
        object.__setattr__(self, "input_type", InputType.coerce(self.input_type))
        oracle = (
            OracleType.NONE if self.oracle_type is None else OracleType.coerce(self.oracle_type)
        )
        object.__setattr__(self, "oracle_type", oracle)
        object.__setattr__(self, "output_type", OutputType.coerce(self.output_type))
        object.__setattr__(self, "access_type", AccessType.coerce(self.access_type))
        object.__setattr__(
            self,
            "resource_types",
            tuple(ResourceType.coerce(resource) for resource in self.resource_types),
        )
        if not self.resource_types:
            raise ValueError("At least one resource type must be declared.")
        if len(set(self.resource_types)) != len(self.resource_types):
            raise ValueError("resource_types must not contain duplicates.")
        validated_parameters: dict[str, float] = {}
        for key, value in self.parameters.items():
            if not key:
                raise ValueError("Parameter names must not be empty.")
            if not math.isfinite(float(value)):
                raise ValueError(f"Parameter '{key}' must be finite.")
            validated_parameters[key] = float(value)
        object.__setattr__(self, "parameters", MappingProxyType(validated_parameters))
        object.__setattr__(
            self,
            "assumptions",
            tuple(str(item) for item in self.assumptions if str(item).strip()),
        )
        object.__setattr__(
            self,
            "citations",
            tuple(str(item) for item in self.citations if str(item).strip()),
        )

    def parameter(self, name: str, default: float) -> float:
        """Return a validated numeric parameter or its declared default."""
        return float(self.parameters.get(name, default))

    def to_dict(self) -> dict:
        return {
            "model_id": self.model_id,
            "claim_id": self.claim_id,
            "task_id": self.task_id,
            "input_type": self.input_type.value,
            "oracle_type": self.oracle_type.value,
            "output_type": self.output_type.value,
            "access_type": self.access_type.value,
            "preprocessing": self.preprocessing.to_dict(),
            "accuracy": self.accuracy.to_dict(),
            "resource_types": [resource.value for resource in self.resource_types],
            "cost_model_id": self.cost_model_id,
            "assumptions": list(self.assumptions),
            "citations": list(self.citations),
            "parameters": dict(self.parameters),
        }


def model_differences(
    left: ComparisonModel, right: ComparisonModel
) -> dict[str, tuple[object, object]]:
    """Return semantic fields changed between two model snapshots."""
    differences: dict[str, tuple[object, object]] = {}
    fields = (
        "task_id",
        "input_type",
        "oracle_type",
        "output_type",
        "access_type",
        "preprocessing",
        "accuracy",
        "resource_types",
        "cost_model_id",
        "parameters",
    )
    for name in fields:
        before = getattr(left, name)
        after = getattr(right, name)
        if before != after:
            differences[name] = (before, after)
    return differences
