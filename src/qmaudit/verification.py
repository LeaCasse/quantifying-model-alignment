from __future__ import annotations

import json
import re
from typing import Any

from .canonical import file_hash
from .constants import SCHEMA_VERSION
from .figures.common import EVIDENCE_STYLES
from .figures.cross_case import build_cross_case_figure_trace
from .io import write_json
from .project import ProjectPaths


def generate_figure_trace(project: ProjectPaths) -> dict[str, Any]:
    summary = json.loads((project.release / "scientific_summary.json").read_text(encoding="utf-8"))
    trace = build_cross_case_figure_trace(summary["claims"])
    payload = {
        "schema_version": SCHEMA_VERSION,
        "evidence_styles": EVIDENCE_STYLES,
        "trace": trace,
    }
    write_json(project.release / "figure_semantics.json", payload)
    return payload


def generate_citation_audit(project: ProjectPaths) -> dict[str, Any]:
    bibliography = (project.root / "references.bib").read_text(encoding="utf-8")
    entries = set(re.findall(r"@\w+\{([^,]+),", bibliography))
    summary = json.loads((project.release / "scientific_summary.json").read_text(encoding="utf-8"))
    cited = set()
    for claim in summary["claims"].values():
        cited.update(claim["domain_and_provenance"]["citations"])
        for candidate in claim.get("models", {}).get("classical_candidates", []):
            cited.update(candidate.get("model", {}).get("citations", []))
    for baseline in summary.get("metadata", {}).get("baseline_registry", {}).get("baselines", []):
        cited.update(baseline.get("citations", []))
    missing = sorted(cited - entries)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "bibliography_keys": sorted(entries),
        "scientific_citation_keys": sorted(cited),
        "missing_scientific_entries": missing,
        "status": "failed" if missing else "ok",
    }
    write_json(project.reports / "citation_audit.json", payload)
    if missing:
        raise RuntimeError(f"Missing references for scientific claims: {missing}")
    return payload


def build_publication_map(project: ProjectPaths) -> dict[str, Any]:
    """Record the final paper artifacts without maintaining a duplicate staging tree."""
    rows = []
    for path in project.paper_artifacts():
        if not path.is_file():
            raise FileNotFoundError(f"Missing paper artifact: {path}")
        rows.append(
            {
                "path": path.relative_to(project.root).as_posix(),
                "sha256": file_hash(path),
            }
        )
    payload = {"schema_version": SCHEMA_VERSION, "artifacts": rows}
    write_json(project.release / "publication_map.json", payload)
    return payload


def audit_generated_inventory(project: ProjectPaths) -> dict[str, Any]:
    selected = {path.resolve() for path in project.paper_artifacts()}
    generated = {
        path.resolve()
        for path in [
            *project.figures.glob("*"),
            *project.tables.glob("*"),
            *project.generated.glob("*"),
        ]
        if path.is_file()
    }
    unexpected = sorted(path.relative_to(project.root).as_posix() for path in generated - selected)
    missing = sorted(path.relative_to(project.root).as_posix() for path in selected - generated)
    qru = sorted(
        path.relative_to(project.root).as_posix()
        for path in project.paper_artifacts()
        if path.is_file() and "qru" in path.name.lower()
    )
    legacy_paths = [
        project.root / "figures",
        project.root / "tables",
        project.root / "generated",
        project.release / "stage",
    ]
    legacy = sorted(
        path.relative_to(project.root).as_posix() for path in legacy_paths if path.exists()
    )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "selected": sorted(path.relative_to(project.root).as_posix() for path in selected),
        "unexpected_generated_root_files": unexpected,
        "missing_selected_files": missing,
        "qru_artifacts": qru,
        "legacy_generated_paths": legacy,
        "status": "ok" if not unexpected and not missing and not legacy else "failed",
    }
    write_json(project.release / "generated_inventory.json", payload)
    if payload["status"] != "ok":
        raise RuntimeError(f"Generated inventory audit failed: {payload}")
    return payload
