"""Simultaneous two-sided fixed-grid certification. No monotonicity assumption."""

import csv
import json
from math import comb
from pathlib import Path

from qmaudit.budgets import Interval, capped_minimum

ROOT = Path(__file__).parent / "results"


def cutoffs(n, m):
    # Compare integer numerators under p0=19/20 to 20^n/(2*m*20).
    masses = [comb(n, k) * 19**k for k in range(n + 1)]
    scale = 2 * m * 20
    reject = max(j for j in range(n + 1) if scale * sum(masses[: j + 1]) <= 20**n)
    accept = min(j for j in range(n + 1) if scale * sum(masses[j:]) <= 20**n)
    return reject, accept


def summarize(suffix=""):
    with (ROOT / f"decoder{suffix}.csv").open() as f:
        rows = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(f)]
    assert len({(r["period"], r["shots"]) for r in rows}) == len(rows) == 60
    assert {r["groups"] for r in rows} == {512}
    lo, hi = cutoffs(512, 2 * len(rows))
    results = {}
    registry = {}
    for k in sorted({r["shots"] for r in rows}):
        subset = [r for r in rows if r["shots"] == k]
        values = [r["soft"] for r in subset]
        assert len(values) == 15
        results[k] = {
            "strict": sum(r["strict"] for r in subset),
            "soft": sum(values),
            "minimum": min(values),
            "total": 512 * len(values),
            "pass_count": sum(x >= hi for x in values),
            "threshold": hi,
            "fail_count": sum(x <= lo for x in values),
            "fail_threshold": lo,
        }
        # Discrete constraint: any circuit below target? Unknown constraints stay open.
        registry[str(k)] = {
            "shots": Interval(k, k),
            "violation": Interval(int(min(values) <= lo), int(min(values) < hi)),
        }
    best = capped_minimum(registry, "shots", {"violation": 0})
    # Report the data-dependent interval, including unresolved feasibility.
    envelope = {
        "possible": best.possible,
        "guaranteed": best.guaranteed,
        "minimum_lower": best.best.lo if best.best else None,
        "minimum_upper": (int(best.best.hi) if best.witness else None),
    }
    (ROOT / f"envelope{suffix}.json").write_text(json.dumps(envelope, indent=2) + "\n")
    (ROOT / f"decoder{suffix}.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results)


if __name__ == "__main__":
    summarize()
    summarize("_holdout")
