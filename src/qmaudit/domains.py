from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable, Iterable

from .models import ComparisonModel
from .reporting import write_csv, write_json


@dataclass(frozen=True)
class DomainCheck:
    cost_model_id: str
    task_family: str
    evidence_type: str
    constraints: tuple[str, ...]


def _param(model: ComparisonModel, name: str, default: float) -> float:
    return float(model.parameters.get(name, default))


def validate_cost_domain(model: ComparisonModel) -> None:
    cid = model.cost_model_id
    p = model.parameters
    if cid == "grover_search_cost":
        if _param(model, "build_coefficient", 0.0) < 0 or _param(model, "evaluation_coefficient", 1.0) <= 0:
            raise ValueError("Grover domain: build coefficient must be non-negative and evaluation coefficient positive.")
        if _param(model, "query_coefficient", 1.0) <= 0 or _param(model, "repetitions", 1.0) < 1:
            raise ValueError("Grover domain: query coefficient positive and repetitions >= 1 required.")
        return
    if cid.startswith("hhl_") or cid in {"dense_solver_proxy", "cg_sparse_spd_upper_bound", "low_rank_sq_scalar_proxy", "low_rank_sq_k_entry_proxy", "low_rank_sq_full_proxy"}:
        if _param(model, "sparsity_coefficient", 1.0) <= 0:
            raise ValueError("HHL domain: sparsity coefficient must be positive.")
        if _param(model, "kappa_coefficient", 1.0) < 1.0:
            raise ValueError("HHL domain: kappa coefficient must be >= 1.")
        if _param(model, "state_precision", model.accuracy.epsilon) <= 0 or _param(model, "output_precision", model.accuracy.epsilon) <= 0:
            raise ValueError("HHL domain: precisions must be positive.")
        if not 0 < _param(model, "failure_probability", model.accuracy.delta) < 1:
            raise ValueError("HHL domain: failure probability must lie in (0,1).")
        return
    if cid.startswith("recommendation_"):
        if _param(model, "rank_coefficient", 1.0) <= 0 or _param(model, "precision", model.accuracy.epsilon) <= 0:
            raise ValueError("Recommendation domain: rank coefficient and precision must be positive.")
        if _param(model, "precision", model.accuracy.epsilon) >= 1:
            raise ValueError("Recommendation domain: precision epsilon must be < 1.")
        return


def domain_registry_rows() -> list[dict[str, str]]:
    rows = [
        {
            "cost_model_id": "grover_search_cost",
            "task_family": "Grover",
            "evidence_type": "exact",
            "constraints": "N>0; build_coefficient>=0; evaluation_coefficient>0; query_coefficient>0; repetitions>=1",
        },
        {
            "cost_model_id": "hhl_state_proxy|hhl_observable_proxy|hhl_k_entry_proxy",
            "task_family": "HHL",
            "evidence_type": "stylized_proxy",
            "constraints": "N>1; 1<=s(N)<=N; kappa(N)>=1; precisions>0; 0<delta<1",
        },
        {
            "cost_model_id": "hhl_full_output_size_lower_bound",
            "task_family": "HHL",
            "evidence_type": "lower_bound",
            "constraints": "N explicit classical output entries; no tomography equivalence assumed",
        },
        {
            "cost_model_id": "cg_sparse_spd_upper_bound",
            "task_family": "HHL",
            "evidence_type": "upper_bound",
            "constraints": "sparse SPD matrix; A-norm error; exact-arithmetic CG iteration bound",
        },
        {
            "cost_model_id": "recommendation_structured_quantum|recommendation_structured_classical_sq",
            "task_family": "Recommendation",
            "evidence_type": "stylized_proxy",
            "constraints": "D>1; 1<=rank(D)<=D; 0<epsilon<1; sample/query access declared",
        },
    ]
    return rows


def export_cost_model_domains(outputs_root: Path) -> None:
    rows = domain_registry_rows()
    write_csv(outputs_root / "tables" / "cost_model_domains.csv", rows)
    write_json(outputs_root / "reports" / "cost_model_domains.json", {"rows": rows})
