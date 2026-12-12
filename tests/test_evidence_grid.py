"""Cross-check the interpretation of Figure 1 without floating-point costs."""

import csv
from collections import Counter
from fractions import Fraction
from itertools import product
from math import inf
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_decisions_from_individual_intervals():
    reports = []
    for r in map(Fraction, ("0.2", "0.6", "0.9", "1", "1.1", "1.4", "2")):
        reports.extend(
            [
                (r, "exact", r, r, r),
                (r, "lower", 4 * r / 5, 4 * r / 5, inf),
                (r, "upper", 5 * r / 4, 0, 5 * r / 4),
                (r, "proxy", 2 / r, 0, inf),
            ]
        )
    decisions = Counter()
    for trial in product(reports, repeat=3):
        truth, tags, shown, lo, hi = zip(*trial, strict=True)
        r, low, high = min(truth), min(lo), min(hi)
        assert low <= r <= high
        pooled_quantum = (
            "proxy" not in tags and ("lower" in tags or set(tags) == {"exact"}) and min(shown) > 1
        )
        if pooled_quantum and r > 1 and low <= 1:
            # Even a correct guess is not justified if the reports permit a cheaper method.
            assert low < 1 < high
            decisions["lucky"] += 1
        if low > 1:
            assert pooled_quantum
        decisions["pooled_correct"] += pooled_quantum and r > 1
        decisions["pooled_error"] += pooled_quantum and r <= 1
        decisions["classical"] += high < 1
        decisions["quantum"] += low > 1
        decisions["parity"] += low == high == 1
        decisions["unresolved"] += low <= 1 <= high and low != high
    assert (decisions["classical"], decisions["quantum"]) == (28**3 - 23**3, 5**3)
    assert (decisions["parity"], decisions["unresolved"]) == (6**3 - 5**3, 11951)
    assert decisions["lucky"] == 198
    path = ROOT / "experiments" / "aligned_evidence" / "results" / "stress_test.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        pooled, separate = csv.DictReader(stream)
    assert int(pooled["valid_quantum"]) == decisions["pooled_correct"]
    assert int(pooled["false_quantum"]) == decisions["pooled_error"]
    assert int(separate["valid_quantum"]) == decisions["quantum"]
    assert int(separate["valid_classical"]) == decisions["classical"]
    assert int(separate["evaluations"]) == sum(
        decisions[k] for k in ["classical", "quantum", "parity", "unresolved"]
    )
