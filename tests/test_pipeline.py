from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from qmaudit.project import PAPER_FIGURES, PAPER_MACROS, PAPER_TABLES

ROOT = Path(__file__).resolve().parents[1]


def _assert_finite_json(value) -> None:
    if isinstance(value, dict):
        for item in value.values():
            _assert_finite_json(item)
    elif isinstance(value, list):
        for item in value:
            _assert_finite_json(item)
    elif isinstance(value, float):
        assert np.isfinite(value)


def test_build_from_clean_output_tree():
    expected = {
        *(ROOT / "paper" / "figures" / name for name in PAPER_FIGURES),
        *(ROOT / "paper" / "tables" / name for name in PAPER_TABLES),
        *(ROOT / "paper" / "generated" / name for name in PAPER_MACROS),
        ROOT / "outputs" / "audit" / "claims.csv",
        ROOT / "outputs" / "audit" / "dimension_activity_matrix.csv",
        ROOT / "outputs" / "audit" / "dimension_activity_matrix.pdf",
        ROOT / "outputs" / "cases" / "qru" / "summary.csv",
        ROOT / "outputs" / "release" / "claim_provenance.json",
        ROOT / "outputs" / "release" / "figure_semantics.json",
        ROOT / "outputs" / "release" / "scientific_summary.json",
        ROOT / "outputs" / "reports" / "config_consumption.json",
        ROOT / "outputs" / "reports" / "causality_signatures.json",
        ROOT / "outputs" / "manifests" / "run_manifest.json",
    }
    for path in expected:
        assert path.is_file(), path
        assert path.stat().st_size > 0

    assert {path.name for path in (ROOT / "paper" / "figures").iterdir()} == set(PAPER_FIGURES)
    assert {path.name for path in (ROOT / "paper" / "tables").iterdir()} == set(PAPER_TABLES)
    assert {path.name for path in (ROOT / "paper" / "generated").iterdir()} == set(PAPER_MACROS)
    assert {path.name for path in (ROOT / "outputs" / "registry").iterdir()} == {
        "baseline_registry.json",
        "resource_model_registry.json",
        "symbol_table.csv",
    }
    assert list((ROOT / "paper" / "figures").glob("*.png")) == []

    for legacy in ("figures", "tables", "generated", "outputs/release/stage"):
        assert not (ROOT / legacy).exists()

    for path in (ROOT / "outputs").rglob("*.json"):
        _assert_finite_json(json.loads(path.read_text(encoding="utf-8")))


def test_release_tree_has_no_legacy_mirrors_or_latex_intermediates():
    legacy = (
        "outputs/reports/config_causality_report.json",
        "outputs/reports/scientific_summary.json",
        "outputs/release/claim_provenance.csv",
        "outputs/release/figure_trace_cross_case.csv",
        "outputs/audit/hhl_output_tasks.csv",
    )
    assert all(not (ROOT / relative).exists() for relative in legacy)

    forbidden_suffixes = {
        ".aux",
        ".bbl",
        ".blg",
        ".fdb_latexmk",
        ".fls",
        ".log",
        ".out",
        ".synctex.gz",
    }
    paper_files = [path.name for path in (ROOT / "paper").iterdir() if path.is_file()]
    assert not any(name.endswith(tuple(forbidden_suffixes)) for name in paper_files)
