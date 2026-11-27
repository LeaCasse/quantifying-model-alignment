from __future__ import annotations

import importlib.metadata
import json
import platform
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .canonical import file_hash
from .constants import SCHEMA_VERSION


def _git_commit(root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def _hashes(root: Path, paths: Iterable[str | Path]) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in paths:
        path = Path(item).resolve()
        if path.is_file() and path.is_relative_to(root):
            result[path.relative_to(root).as_posix()] = file_hash(path)
    return dict(sorted(result.items()))


def build_run_manifest(
    root: str | Path,
    config_paths: Iterable[str | Path],
    schema_paths: Iterable[str | Path],
    generated_paths: Iterable[str | Path],
    *,
    paper_artifacts: Iterable[str | Path] = (),
    source_assets: Iterable[str | Path] = (),
    source_files: Iterable[str | Path] = (),
    release_metadata: dict[str, Any],
    config_consumption: dict[str, Any],
    causality_signatures: dict[str, Any],
    claim_provenance: dict[str, Any],
    publication_map: dict[str, Any],
    citation_audit: dict[str, Any],
    inventory_audit: dict[str, Any],
    figure_semantics: dict[str, Any],
    dashboard: dict[str, Any],
) -> dict[str, Any]:
    root = Path(root).resolve()
    package_versions: dict[str, str] = {}
    for package in (
        "numpy",
        "matplotlib",
        "jsonschema",
        "pillow",
        "fonttools",
        "scipy",
        "qiskit",
        "python-flint",
        "pytest",
        "ruff",
    ):
        try:
            package_versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue

    qru_artifacts = inventory_audit.get("qru_artifacts", [])
    return {
        "manifest_schema_version": SCHEMA_VERSION,
        "release_id": release_metadata["release_id"],
        "include_qru_case": release_metadata["include_qru_case"],
        "source_date_epoch": release_metadata["source_date_epoch"],
        "build_command": "qmaudit release",
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "git_commit": _git_commit(root),
        "package_versions": package_versions,
        "schema_versions": dict.fromkeys(_hashes(root, schema_paths), SCHEMA_VERSION),
        "schema_hashes": _hashes(root, schema_paths),
        "config_hashes": _hashes(root, config_paths),
        "source_asset_hashes": _hashes(root, source_assets),
        "source_file_hashes": _hashes(root, source_files),
        "selected_paper_artifact_hashes": _hashes(root, paper_artifacts),
        "generated_file_hashes": _hashes(root, generated_paths),
        "config_consumption": {
            "all_release_fields_consumed": config_consumption["all_release_fields_consumed"],
            "report": "outputs/reports/config_consumption.json",
        },
        "causality_signatures": causality_signatures,
        "claims": claim_provenance,
        "publication_map": publication_map,
        "figure_semantics": {
            "style_registry": figure_semantics["evidence_styles"],
            "trace": "outputs/release/figure_semantics.json",
        },
        "citation_audit": citation_audit,
        "generated_inventory": inventory_audit,
        "qru_artifacts": qru_artifacts,
        "dashboard": dashboard,
    }


def write_run_manifest(path: str | Path, payload: dict[str, Any]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
