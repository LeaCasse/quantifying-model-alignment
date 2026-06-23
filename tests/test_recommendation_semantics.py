from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parents[1]


def test_recommendation_theorem_class_is_not_numeric_proxy():
    with (ROOT / "outputs" / "tables" / "audit_matrix.csv").open(newline="", encoding="utf-8") as handle:
        rows = {row["claim_id"]: row for row in csv.DictReader(handle)}
    theorem = rows["recommendation:theorem_class_access"]
    numeric = rows["recommendation:matched_sample_query"]
    assert theorem["claim_status"] == "THEOREM_CLASS"
    assert theorem["claim_target"] == "scaling_exponent"
    assert theorem["ratio_evidence"] == "undefined"
    assert theorem["raa"] == ""
    assert numeric["claim_status"] == "STYLIZED_SCENARIO"
    assert numeric["ratio_evidence"] == "stylized_estimate"


def test_recommendation_scaling_statement_is_qualified():
    with (ROOT / "outputs" / "reports" / "scientific_summary.json").open(encoding="utf-8") as handle:
        import json
        rows = {row["claim_id"]: row for row in json.load(handle)["rows"]}
    statement = rows["recommendation:theorem_class_access"]
    assert "ambient_dimension" in statement["scaling_status"]
    assert statement["declared_raa"] == ""
