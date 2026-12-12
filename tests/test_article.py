"""Cross-check the short paper against the supporting measurements."""

import csv
import json
from pathlib import Path

from scripts.run_all import article

ROOT = Path(__file__).resolve().parents[1]


def test_short_paper_outputs(tmp_path):
    article(ROOT, tmp_path)
    for i, name in enumerate(("evidence", "grover", "matched_pricing"), 1):
        assert (tmp_path / f"figure_{i}.pdf").read_bytes() == (
            ROOT / "paper/figures" / f"publication_{name}.pdf"
        ).read_bytes()
    with (tmp_path / "table_1.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [(r["labels"], r["ratio_min"], r["ratio_max"]) for r in rows] == [
        ("arbitrary", "2037/26", ""),
        ("affine", "", "30/26"),
    ]


def test_pricing_samples_match_the_reported_coverage():
    folder = ROOT / "experiments/matched_pricing/results"
    summary = json.loads((folder / "summary.json").read_text())
    target = json.loads((folder.parent / "contract.json").read_text())["target"]
    lo, hi = summary["classical"]["verification_only"]["interval_usd"]
    with (folder / "simulated_qae.csv").open() as f:
        rows = list(csv.DictReader(f))
    hits = 0
    for row in rows:
        price = float(row["price_usd"])
        success = max(abs(price - lo), abs(price - hi)) <= target["absolute_error_usd"]
        assert str(success) == row["succeeds_throughout_reference_interval"]
        hits += success
    record = summary["ideal_qae_simulation"]
    assert len(rows) == record["runs"]
    assert hits / len(rows) == record["success_fraction_lower_from_reference_interval"]
