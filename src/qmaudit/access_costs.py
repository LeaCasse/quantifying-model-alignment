from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .enums import EvidenceType
from .reporting import write_csv


@dataclass(frozen=True)
class AccessCostModel:
    access_model_id: str
    build_cost: float | None
    query_cost: float | None
    storage_cost: float | None
    update_cost: float | None
    amortization_count: int
    evidence_type: EvidenceType

    def amortized_build(self) -> float | None:
        if self.build_cost is None:
            return None
        if self.amortization_count < 1:
            raise ValueError("amortization_count must be >= 1.")
        return self.build_cost / self.amortization_count

    def to_row(self) -> dict[str, str | float]:
        return {
            "access_model_id": self.access_model_id,
            "build_cost": "" if self.build_cost is None else self.build_cost,
            "query_cost": "" if self.query_cost is None else self.query_cost,
            "storage_cost": "" if self.storage_cost is None else self.storage_cost,
            "update_cost": "" if self.update_cost is None else self.update_cost,
            "amortization_count": self.amortization_count,
            "amortized_build": "" if self.amortized_build() is None else self.amortized_build(),
            "evidence_type": self.evidence_type.value,
        }


def access_model_cost_rows() -> list[dict[str, str | float]]:
    models = [
        AccessCostModel("idealized_qram_query", None, 1.0, None, None, 1, EvidenceType.STYLIZED_PROXY),
        AccessCostModel("qrom_lookup_table", 1.0, 1.0, 1.0, 0.0, 1, EvidenceType.STYLIZED_PROXY),
        AccessCostModel("classical_sample_query_build", 1.0, 1.0, 1.0, 0.0, 1, EvidenceType.STYLIZED_PROXY),
    ]
    return [model.to_row() for model in models]


def export_access_model_costs(outputs_root: Path) -> None:
    write_csv(outputs_root / "tables" / "access_model_costs.csv", access_model_cost_rows())
