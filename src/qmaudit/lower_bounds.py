from __future__ import annotations

from pathlib import Path

from .reporting import write_csv


def lower_bound_registry_rows() -> list[dict[str, str]]:
    return [
        {
            "bound_id": "grover_classical_randomized_query_lower_bound",
            "case_family": "Grover",
            "expression": "Omega(N)",
            "scope": "unstructured black-box search",
            "certification_use": "lower certificate for complete declared query model",
        },
        {
            "bound_id": "grover_quantum_query_upper_lower_scaling",
            "case_family": "Grover",
            "expression": "Theta(sqrt(N))",
            "scope": "unstructured black-box search",
            "certification_use": "matched black-box query separation",
        },
        {
            "bound_id": "explicit_full_vector_output_lower_bound",
            "case_family": "HHL/output",
            "expression": "Omega(N)",
            "scope": "return N classical entries",
            "certification_use": "prevents state-output cost from being used for full classical output",
        },
        {
            "bound_id": "explicit_k_entry_output_lower_bound",
            "case_family": "HHL/output",
            "expression": "Omega(k)",
            "scope": "return k classical entries",
            "certification_use": "minimum output-size accounting for k-entry tasks",
        },
    ]


def export_lower_bound_registry(outputs_root: Path) -> None:
    write_csv(outputs_root / "tables" / "lower_bound_registry.csv", lower_bound_registry_rows())
