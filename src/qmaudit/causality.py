from __future__ import annotations

from pathlib import Path
from typing import Any

from .canonical import content_hash, file_hash
from .configuration import ConfigRegistry
from .constants import SCHEMA_VERSION
from .io import write_json
from .project import ProjectPaths

FAMILY_DEPENDENCIES: dict[str, list[str]] = {
    "baselines": [
        "outputs/registry/baseline_registry.json",
        "outputs/audit/baseline_search.csv",
        "outputs/audit/baseline_coverage.csv",
        "outputs/audit/repair_plans.csv",
        "outputs/audit/repair_routes.csv",
        "outputs/audit/claim_lineage.csv",
        "outputs/release/scientific_summary.json",
        "paper/tables/baseline_search_summary.tex",
    ],
    "grover": [
        "outputs/cases/grover/*.csv",
        "outputs/audit/claims.csv",
        "outputs/release/scientific_values.json",
        "paper/figures/grover_finite_vs_asymptotic.pdf",
        "paper/figures/cross_case_audit.pdf",
    ],
    "hhl": [
        "outputs/cases/hhl/*.csv",
        "outputs/audit/claims.csv",
        "outputs/release/scientific_values.json",
        "paper/figures/cross_case_audit.pdf",
        "paper/tables/output_interface_audit.tex",
    ],
    "qru": [
        "outputs/cases/qru/*.csv",
        "outputs/audit/claims.csv",
        "outputs/release/scientific_values.json",
        "paper/figures/qru_coherent_signed_interface.pdf",
        "paper/figures/qru_alignment_evidence.pdf",
        "paper/figures/cross_case_audit.pdf",
        "paper/tables/output_interface_audit.tex",
    ],
    "recommendation": [
        "outputs/cases/recommendation/*.csv",
        "outputs/audit/claims.csv",
        "outputs/release/scientific_values.json",
        "paper/figures/cross_case_audit.pdf",
    ],
    "release": ["outputs/manifests/run_manifest.json"],
    "manuscript_claims": ["outputs/release/claim_provenance.json"],
}


def _files_hash(paths: list[Path], root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): file_hash(path)
        for path in sorted(paths)
        if path.is_file()
    }


def build_causality_signatures(project: ProjectPaths, configs: ConfigRegistry) -> dict[str, Any]:
    family_files = {
        "baselines": [
            project.registry / "baseline_registry.json",
            project.audit / "baseline_search.csv",
            project.audit / "baseline_coverage.csv",
            project.audit / "repair_plans.csv",
            project.audit / "repair_routes.csv",
            project.audit / "claim_lineage.csv",
            project.release / "scientific_summary.json",
        ],
        "grover": sorted(project.case("grover").glob("*.csv")),
        "hhl": sorted(project.case("hhl").glob("*.csv")),
        "recommendation": sorted(project.case("recommendation").glob("*.csv")),
        "qru": sorted(project.case("qru").glob("*.csv")),
    }
    signatures: dict[str, Any] = {}
    for family, files in family_files.items():
        config_paths = [
            path
            for path in configs.paths()
            if path.name == f"{family}.json" or f"configs/{family}/" in path.as_posix()
        ]
        config_hashes = _files_hash(config_paths, project.root)
        output_hashes = _files_hash(files, project.root)
        signatures[family] = {
            "schema_version": SCHEMA_VERSION,
            "config_hashes": config_hashes,
            "case_output_hashes": output_hashes,
            "signature_hash": content_hash(
                {"config_hashes": config_hashes, "case_output_hashes": output_hashes}
            ),
            "declared_dependents": FAMILY_DEPENDENCIES[family],
        }
    payload = {"schema_version": SCHEMA_VERSION, "families": signatures}
    write_json(project.reports / "causality_signatures.json", payload)
    return payload


def write_consumption_report(project: ProjectPaths, configs: ConfigRegistry) -> dict[str, Any]:
    payload = configs.write_report(
        project.reports / "config_consumption.json",
        FAMILY_DEPENDENCIES,
    )
    return payload
