from __future__ import annotations

import hashlib
import json
from pathlib import Path

from qmaudit.project import PAPER_FIGURES, PAPER_MACROS, PAPER_TABLES

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "outputs" / "manifests" / "run_manifest.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest() -> dict:
    assert MANIFEST.is_file(), "run qmaudit release before pytest"
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def test_manifest_config_and_schema_hashes_match_current_files():
    manifest = _manifest()
    for section in ("config_hashes", "schema_hashes"):
        for relative, digest in manifest[section].items():
            path = ROOT / relative
            assert path.is_file(), relative
            assert _sha256(path) == digest


def test_manifest_generated_hashes_match_current_files():
    manifest = _manifest()
    for relative, digest in manifest["generated_file_hashes"].items():
        path = ROOT / relative
        assert path.is_file(), relative
        assert _sha256(path) == digest


def test_manifest_records_exact_selected_artifacts():
    manifest = _manifest()
    expected = {
        *(f"paper/figures/{name}" for name in PAPER_FIGURES),
        *(f"paper/tables/{name}" for name in PAPER_TABLES),
        *(f"paper/generated/{name}" for name in PAPER_MACROS),
    }
    assert set(manifest["selected_paper_artifact_hashes"]) == expected
    for relative, digest in manifest["selected_paper_artifact_hashes"].items():
        assert _sha256(ROOT / relative) == digest
        assert manifest["generated_file_hashes"][relative] == digest


def test_manifest_records_source_assets_and_integrated_release_guards():
    manifest = _manifest()
    required_qru_sources = {
        "results/ablation/features.csv",
        "results/ablation/geometry.csv",
        "results/ablation/coherence.csv",
        "results/coherent/register_tasks.csv",
        "results/coherent/interface_summary.json",
        "results/geometric/benchmark_summary.json",
    }
    assert required_qru_sources <= set(manifest["source_asset_hashes"])
    for relative, digest in manifest["source_asset_hashes"].items():
        assert _sha256(ROOT / relative) == digest
    assert manifest["include_qru_case"] is True
    assert set(manifest["qru_artifacts"]) == {
        "paper/figures/qru_alignment_evidence.pdf",
        "paper/figures/qru_coherent_signed_interface.pdf",
    }
    assert manifest["config_consumption"]["all_release_fields_consumed"] is True
    assert set(manifest["causality_signatures"]["families"]) == {
        "baselines",
        "grover",
        "hhl",
        "qru",
        "recommendation",
    }
    assert manifest["citation_audit"]["status"] == "ok"


def test_manifest_hashes_release_and_verification_sources():
    manifest = _manifest()
    expected = {
        "references.bib",
        ".github/workflows/test.yml",
        "tests/test_release_contract.py",
        "src/qmaudit/pipeline.py",
        "src/qmaudit/studies/qru.py",
    }
    assert expected <= set(manifest["source_file_hashes"])
    for relative in expected:
        assert manifest["source_file_hashes"][relative] == _sha256(ROOT / relative)
