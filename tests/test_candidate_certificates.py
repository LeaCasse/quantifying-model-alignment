from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _summary() -> dict:
    return json.loads((ROOT / "outputs/release/scientific_summary.json").read_text())


def test_every_retrieved_candidate_has_exactly_one_structured_certificate():
    summary = _summary()
    certificates = json.loads((ROOT / "outputs/audit/candidate_certificates.json").read_text())[
        "certificates"
    ]
    expected = {
        (claim_id, candidate_id)
        for claim_id, claim in summary["claims"].items()
        for candidate_id in claim["baseline_search"]["retrieved_candidate_ids"]
    }
    actual = {(item["claim_id"], item["candidate_id"]) for item in certificates}
    assert actual == expected
    assert len(actual) == len(certificates)
    for certificate in certificates:
        assert certificate["decision"] in {
            "admitted_direct",
            "admitted_after_conversion",
            "rejected",
        }
        assert certificate["reasons"]
        if certificate["decision"] == "admitted_after_conversion":
            assert certificate["required_conversions"]
            assert certificate["executed_conversions"]
        if certificate["decision"] == "rejected":
            assert certificate["proof_eligibility"]["ratio_defined"] is False
            assert certificate["proof_eligibility"]["cost_defined"] is False


def test_hhl_task_mismatches_are_visible_instead_of_filtered_out():
    summary = _summary()
    for claim_id in ("hhl:solution_sample", "hhl:observable", "hhl:k_entry", "hhl:full_vector"):
        outcomes = summary["claims"][claim_id]["baseline_search"]["outcomes"]
        assert len(outcomes) == 6
        rejected_codes = {
            reason["code"]
            for outcome in outcomes
            if not outcome["admitted"]
            for reason in outcome["structured_reasons"]
        }
        assert "TASK_NOT_DECLARED" in rejected_codes


def test_flat_certificate_projection_matches_json_certificates():
    certificates = json.loads((ROOT / "outputs/audit/candidate_certificates.json").read_text())[
        "certificates"
    ]
    with (ROOT / "outputs/audit/candidate_certificates.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(certificates)
    assert {(row["claim_id"], row["candidate_id"]) for row in rows} == {
        (item["claim_id"], item["candidate_id"]) for item in certificates
    }
