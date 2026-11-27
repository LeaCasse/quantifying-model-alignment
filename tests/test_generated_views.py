from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from qmaudit.project import PAPER_TABLES

ROOT = Path(__file__).resolve().parents[1]


def test_global_audit_matrix_is_generated_from_all_four_case_families():
    report_path = ROOT / "outputs" / "audit" / "claims.csv"
    with report_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    by_id = {row["claim_id"]: row for row in rows}
    assert set(by_id) == {
        "grover:amortized_oracle_build",
        "grover:asymmetric_oracle_build",
        "grover:black_box_shared",
        "grover:shared_predicate_e2e",
        "hhl:state_output",
        "hhl:solution_sample",
        "hhl:observable",
        "hhl:k_entry",
        "hhl:full_vector",
        "recommendation:theorem_class_access",
        "recommendation:matched_sample_query",
        "recommendation:shared_build_amortized",
        "recommendation:shared_build_one_shot",
        "qru:coherent_interface_repair",
    }

    assert by_id["hhl:state_output"]["admissible"] == "False"
    assert by_id["recommendation:matched_sample_query"]["admissible"] == "True"
    assert by_id["hhl:solution_sample"]["admissible"] == "True"
    assert by_id["qru:coherent_interface_repair"]["admissible"] == "True"
    assert by_id["qru:coherent_interface_repair"]["ratio_evidence"] == "empirical_estimate"
    assert (
        by_id["qru:coherent_interface_repair"]["scaling_status"]
        == "no_asymptotic_advantage_claim_from_empirical_fit"
    )
    assert by_id["recommendation:theorem_class_access"]["claim_status"] == "THEOREM_CLASS"
    assert by_id["grover:black_box_shared"]["scaling_status"] == "quantum_advantage"
    assert by_id["grover:asymmetric_oracle_build"]["scaling_status"] == "classical_advantage"


def test_fragility_matrix_contains_only_finite_values_or_empty_cells():
    path = ROOT / "outputs" / "audit" / "fragility.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    by_id = {row["claim_id"]: row for row in rows}
    assert "qru:coherent_interface_repair" in by_id
    assert float(by_id["hhl:full_vector"]["output"]) < 0
    assert (
        float(by_id["recommendation:shared_build_one_shot"]["preprocessing"])
        > float(by_id["recommendation:shared_build_amortized"]["preprocessing"])
        > 0
    )
    for row in rows:
        for key, value in row.items():
            if key == "claim_id" or value == "nan":
                continue
            assert np.isfinite(float(value))


def test_only_selected_reader_facing_tables_are_generated_for_the_paper():
    table_names = {path.name for path in (ROOT / "paper" / "tables").iterdir() if path.is_file()}
    assert table_names == set(PAPER_TABLES)
    search = (ROOT / "paper" / "tables" / "baseline_search_summary.tex").read_text(encoding="utf-8")
    assert "HHL state" in search and "QRU interface" in search
    assert "6/0/6" in search and "registry empty" in search
    output = (ROOT / "paper" / "tables" / "output_interface_audit.tex").read_text(encoding="utf-8")
    assert "HHL: full vector" in output
    assert "QRU: signed control" in output
    ledger = (ROOT / "paper" / "tables" / "claim_evidence_ledger.tex").read_text(encoding="utf-8")
    assert "QRU: repair" in ledger
    assert "empirical" in ledger


def test_global_matrix_exposes_result_semantics():
    with (ROOT / "outputs" / "audit" / "claims.csv").open(newline="", encoding="utf-8") as handle:
        by_id = {row["claim_id"]: row for row in csv.DictReader(handle)}
    assert by_id["hhl:state_output"]["global_raa_relation"] == "undefined"
    assert by_id["grover:black_box_shared"]["global_raa_relation"] == "exact"
    assert (
        by_id["grover:asymmetric_oracle_build"]["global_raa_relation"]
        == "upper_bound_on_global_raa"
    )
    assert by_id["hhl:solution_sample"]["ratio_evidence"] == "stylized_estimate"
    assert by_id["hhl:full_vector"]["ratio_evidence"] == "indeterminate"
    assert by_id["qru:coherent_interface_repair"]["global_raa_relation"] == "declared_scenario_only"
    assert float(by_id["qru:coherent_interface_repair"]["raa"]) > 1


def test_cross_case_figure_is_the_single_promoted_synthesis():
    path = ROOT / "paper" / "figures" / "cross_case_audit.pdf"
    assert path.is_file() and path.read_bytes().startswith(b"%PDF")
    assert not (ROOT / "paper" / "figures" / "survival_audit_plot.pdf").exists()
    assert not (ROOT / "paper" / "figures" / "alignment_fragility_atlas.pdf").exists()
