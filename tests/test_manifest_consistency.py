from __future__ import annotations

import hashlib
import json
from pathlib import Path

from qmaudit.config_schema import build_config_causality_signature

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "outputs" / "manifests" / "run_manifest.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest() -> dict:
    assert MANIFEST.is_file(), "run run_all.py --clean before pytest"
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def test_manifest_config_hashes_match_current_files():
    manifest = _manifest()
    for relative, digest in manifest["config_files"].items():
        path = ROOT / relative
        assert path.is_file(), relative
        assert _sha256(path) == digest


def test_manifest_generated_hashes_match_current_files():
    manifest = _manifest()
    for relative, digest in manifest["generated_file_hashes"].items():
        path = ROOT / relative
        assert path.is_file(), relative
        assert _sha256(path) == digest


def test_manifest_paper_figures_are_synced_from_outputs():
    manifest = _manifest()
    expected = {
        "figures/survival_audit_plot.png",
        "figures/alignment_fragility_atlas.png",
        "figures/grover_finite_vs_asymptotic.png",
    }
    assert set(manifest["paper_figure_sources"]) == expected
    for relative, record in manifest["paper_figure_sources"].items():
        assert record["hash_matches_source"] is True
        assert _sha256(ROOT / relative) == _sha256(ROOT / record["source"])


def test_manifest_records_current_config_causality_signature():
    manifest = _manifest()
    current = build_config_causality_signature(ROOT / "configs")
    assert manifest["config_causality"]["signature_hash"] == current["signature_hash"]
    assert manifest["config_causality"]["probe_count"] == current["probe_count"]


def test_manifest_paper_tables_are_synced_from_outputs():
    manifest = _manifest()
    expected = {
        "tables/hhl_output_task_audit.tex",
        "tables/case_study_audit_summary.tex",
        "tables/symbol_table.tex",
    }
    assert set(manifest["paper_table_sources"]) == expected
    for relative, record in manifest["paper_table_sources"].items():
        assert record["hash_matches_source"] is True
        assert _sha256(ROOT / relative) == _sha256(ROOT / record["source"])
