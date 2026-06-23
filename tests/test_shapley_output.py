from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parents[1]


def test_shapley_output_is_diagnostic_not_claimed_as_subset_shapley():
    path = ROOT / "outputs" / "tables" / "shapley_fragility.csv"
    assert path.is_file()
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    finite = [row for row in rows if row["status"] == "additive_singleton_diagnostic"]
    assert finite
    assert all("subset-cost Shapley not yet claimed" in row["note"] for row in finite)


def test_scientific_summary_receives_shapley_top_dimension():
    path = ROOT / "outputs" / "reports" / "scientific_summary.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    by_claim = {row["claim_id"]: row for row in payload["rows"]}
    assert by_claim["grover:asymmetric_oracle_build"]["shapley_top_dimension"] == "preprocessing"
    assert by_claim["recommendation:matched_sample_query"]["shapley_top_dimension"] == "access"
