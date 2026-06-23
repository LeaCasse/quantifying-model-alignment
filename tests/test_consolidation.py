from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _ensure_outputs() -> None:
    target = ROOT / "outputs" / "reports" / "audit_matrix.json"
    if target.is_file():
        return
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "run_all.py")], cwd=ROOT, env=env, check=True)


def test_global_audit_matrix_is_generated_from_case_outputs():
    _ensure_outputs()
    report_path = ROOT / "outputs" / "reports" / "audit_matrix.json"
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    rows = payload["rows"]
    assert len(rows) == 10
    by_id = {row["claim_id"]: row for row in rows}

    assert by_id["hhl:state_output"]["admissible"] is False
    assert by_id["recommendation:matched_sample_query"]["admissible"] is True
    assert by_id["recommendation:theorem_class_access"]["claim_status"] == "THEOREM_CLASS"
    assert by_id["grover:black_box_shared"]["scaling_status"] == "quantum_advantage"
    assert by_id["grover:asymmetric_oracle_build"]["scaling_status"] == "classical_advantage"
    assert by_id["recommendation:matched_sample_query"]["scaling_status"] == "ratio_constant_in_dimension"


def test_fragility_matrix_contains_only_finite_values_or_empty_cells():
    _ensure_outputs()
    path = ROOT / "outputs" / "tables" / "fragility_matrix.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 9
    for row in rows:
        for key, value in row.items():
            if key == "claim_id" or value == "nan":
                continue
            assert np.isfinite(float(value))


def test_generated_latex_table_escapes_identifiers():
    _ensure_outputs()
    text = (ROOT / "outputs" / "tables" / "audit_matrix.tex").read_text(encoding="utf-8")
    assert "grover:black\\_box\\_shared" in text
    assert "recommendation:matched\\_sample\\_query" in text


def test_global_matrix_exposes_result_semantics():
    _ensure_outputs()
    payload = json.loads((ROOT / "outputs" / "reports" / "audit_matrix.json").read_text(encoding="utf-8"))
    by_id = {row["claim_id"]: row for row in payload["rows"]}
    assert by_id["hhl:state_output"]["global_raa_relation"] == "undefined"
    assert by_id["grover:black_box_shared"]["global_raa_relation"] == "exact"
    assert by_id["grover:asymmetric_oracle_build"]["global_raa_relation"] == "upper_bound_on_global_raa"
    assert by_id["hhl:observable"]["ratio_evidence"] == "stylized_estimate"
    assert by_id["hhl:full_vector"]["ratio_evidence"] == "upper_bound"
    assert by_id["recommendation:matched_sample_query"]["ratio_evidence"] == "stylized_estimate"
    assert by_id["hhl:full_vector"]["finite_status"] == "inconclusive_from_upper_bound_at_max_N"
    assert by_id["recommendation:matched_sample_query"]["finite_status"] == "quantum_cheaper_in_declared_scenario_at_max_N"


def test_result_semantics_figure_is_generated():
    _ensure_outputs()
    for suffix in ("pdf", "png"):
        path = ROOT / "outputs" / "figures" / f"audit_result_semantics.{suffix}"
        assert path.is_file() and path.stat().st_size > 0
