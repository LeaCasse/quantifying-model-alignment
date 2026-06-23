from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Mapping

from .enums import ResourceType


@dataclass(frozen=True)
class ResourceVector:
    query: float | None = None
    gate: float | None = None
    gates_1q: float | None = None
    gates_2q: float | None = None
    depth: float | None = None
    shots: float | None = None
    measurements: float | None = None
    memory: float | None = None
    preprocessing: float | None = None
    data_structure_build: float | None = None
    wall_time: float | None = None

    def __post_init__(self) -> None:
        present = 0
        for field in fields(self):
            value = getattr(self, field.name)
            if value is None:
                continue
            present += 1
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Resource '{field.name}' must be finite and non-negative.")
        if present == 0:
            raise ValueError("A resource vector must contain at least one value.")

    def value(self, resource: ResourceType) -> float | None:
        return getattr(self, resource.value)


@dataclass(frozen=True)
class ScalarizationPolicy:
    weights: Mapping[ResourceType, float]

    def __post_init__(self) -> None:
        if not self.weights:
            raise ValueError("At least one scalarization weight is required.")
        if any((not math.isfinite(weight) or weight < 0) for weight in self.weights.values()):
            raise ValueError("Scalarization weights must be finite and non-negative.")
        if not any(weight > 0 for weight in self.weights.values()):
            raise ValueError("At least one scalarization weight must be strictly positive.")

    @classmethod
    def single_resource(cls, resource: ResourceType) -> "ScalarizationPolicy":
        return cls(weights={resource: 1.0})

    def scalarize(self, vector: ResourceVector) -> float:
        total = 0.0
        for resource, weight in self.weights.items():
            value = vector.value(resource)
            if value is None:
                raise ValueError(f"Missing resource '{resource.value}' required by scalarization policy.")
            total += weight * value
        return total


def pareto_dominates(left: ResourceVector, right: ResourceVector) -> bool:
    comparable = []
    for resource in ResourceType:
        left_value = left.value(resource)
        right_value = right.value(resource)
        if left_value is None or right_value is None:
            continue
        comparable.append((left_value, right_value))

    if not comparable:
        raise ValueError("Resource vectors have no comparable dimensions.")

    return all(left_value <= right_value for left_value, right_value in comparable) and any(
        left_value < right_value for left_value, right_value in comparable
    )
