from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Mapping

CostFn = Callable[[float], float]


@dataclass(frozen=True)
class ComparisonModel:
    """Explicit cost model for one side of an advantage claim."""

    name: str
    task: str
    output: str
    access: str
    resources: tuple[str, ...]
    cost: CostFn
    assumptions: tuple[str, ...] = ()


@dataclass(frozen=True)
class AuditResult:
    """Minimal serialisable audit result."""

    case: str
    quantum_model: str
    classical_model: str
    robust_status: str
    dominant_penalty: str
    penalties: Mapping[str, float] = field(default_factory=dict)
    notes: str = ""

    def to_row(self) -> Dict[str, str | float]:
        row: Dict[str, str | float] = {
            "case": self.case,
            "quantum_model": self.quantum_model,
            "classical_model": self.classical_model,
            "robust_status": self.robust_status,
            "dominant_penalty": self.dominant_penalty,
            "notes": self.notes,
        }
        for key, value in self.penalties.items():
            row[f"penalty_{key}"] = value
        return row
