from pathlib import Path
import csv

from qmaudit.candidate_admissibility import build_admissibility_candidate_tables

ROOT = Path(__file__).resolve().parents[1]


def test_candidate_enumeration_has_admitted_and_rejected_pairs():
    candidates, rejections = build_admissibility_candidate_tables()
    assert any(row["admissible"] == "true" for row in candidates)
    assert any(row["admissible"] == "false" for row in candidates)
    rejected_ids = {row["candidate_id"] for row in rejections}
    assert "amplitude_state_vs_explicit_vector_rejected" in rejected_ids
    assert "block_encoding_vs_sparse_matrix_rejected" in rejected_ids
    assert "explicit_scan_vs_sample_query_rejected" in rejected_ids


def test_rejection_dimensions_are_from_assessment_not_static_text():
    candidates, rejections = build_admissibility_candidate_tables()
    by_candidate = {row["candidate_id"]: row for row in candidates}
    assert "input" in by_candidate["amplitude_state_vs_explicit_vector_rejected"]["violation_dimensions"]
    dims = {row["dimension"] for row in rejections if row["candidate_id"] == "block_encoding_vs_sparse_matrix_rejected"}
    assert {"input", "oracle"}.issubset(dims)


def test_generated_admissibility_outputs_match_candidate_enumeration():
    expected_candidates, expected_rejections = build_admissibility_candidate_tables()
    with (ROOT / "outputs" / "tables" / "admissibility_candidates.csv").open(newline="", encoding="utf-8") as handle:
        candidates = list(csv.DictReader(handle))
    with (ROOT / "outputs" / "tables" / "admissibility_rejections.csv").open(newline="", encoding="utf-8") as handle:
        rejections = list(csv.DictReader(handle))
    assert len(candidates) == len(expected_candidates)
    assert len(rejections) == len(expected_rejections)
    assert {row["candidate_id"] for row in candidates} == {row["candidate_id"] for row in expected_candidates}
