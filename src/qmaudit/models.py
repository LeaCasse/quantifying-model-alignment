from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

from .enums import AccessType, InputType, OracleType, OutputType, ResourceType


@dataclass(frozen=True)
class AccuracySpec:
    epsilon: float
    delta: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("epsilon must be finite and strictly positive.")
        if not math.isfinite(self.delta) or not 0 < self.delta < 1:
            raise ValueError("delta must satisfy 0 < delta < 1.")


@dataclass(frozen=True)
class PreprocessingSpec:
    build_cost_id: str | None = None
    reusable: bool = False
    amortization_count: int = 1

    def __post_init__(self) -> None:
        if self.amortization_count < 1:
            raise ValueError("amortization_count must be at least one.")
        if self.reusable and self.build_cost_id is None:
            raise ValueError("Reusable preprocessing requires a build_cost_id.")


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
        oracle = OracleType.NONE if self.oracle_type is None else OracleType.coerce(self.oracle_type)
        object.__setattr__(self, "oracle_type", oracle)
        object.__setattr__(self, "output_type", OutputType.coerce(self.output_type))
        object.__setattr__(self, "access_type", AccessType.coerce(self.access_type))
        object.__setattr__(self, "resource_types", tuple(ResourceType.coerce(r) for r in self.resource_types))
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
