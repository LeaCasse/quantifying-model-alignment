from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parents[1]


def test_survival_audit_keeps_bound_and_proxy_semantics():
    path = ROOT / "outputs" / "tables" / "survival_audit_summary.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = {row["claim_id"]: row for row in csv.DictReader(handle)}
    assert rows["hhl:full_vector"]["ratio_evidence"] == "upper_bound"
    assert rows["hhl:full_vector"]["ratio_upper_bound"] == "44.0"
    assert rows["hhl:full_vector"]["ratio_point_estimate"] in {"", "nan"}
    assert rows["recommendation:matched_sample_query"]["ratio_evidence"] == "stylized_estimate"
    assert rows["recommendation:matched_sample_query"]["ratio_point_estimate"] == "128.0"
