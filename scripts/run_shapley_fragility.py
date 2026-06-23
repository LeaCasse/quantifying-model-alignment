from __future__ import annotations

import csv
import json
from pathlib import Path

from qmaudit.shapley import additive_shapley_from_isolated_fragilities
from qmaudit.io import ensure_output_tree
from qmaudit.reporting import write_csv

ROOT = Path(__file__).resolve().parents[1]
DIMENSIONS = ("input", "oracle", "output", "access", "preprocessing", "resources", "accuracy", "failure_probability")


def _float_or_none(value: str) -> float | None:
    if value in {"", "nan", "NaN", "None"}:
        return None
    try:
        x = float(value)
    except ValueError:
        return None
    if x != x:
        return None
    return x


def main() -> None:
    paths = ensure_output_tree(ROOT)
    source = ROOT / "outputs" / "tables" / "fragility_matrix.csv"
    with source.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    out = []
    for row in rows:
        isolated = {d: _float_or_none(row.get(d, "")) for d in DIMENSIONS}
        result = additive_shapley_from_isolated_fragilities(isolated)
        if not result.values:
            out.append({
                "claim_id": row["claim_id"],
                "dimension": "",
                "shapley_value": "",
                "status": "not_computable_without_isolated_fragility",
                "efficiency_error": "",
                "note": "no isolated finite fragility in current audit",
            })
            continue
        for dimension, value in sorted(result.values.items()):
            out.append({
                "claim_id": row["claim_id"],
                "dimension": dimension,
                "shapley_value": value,
                "status": "additive_singleton_diagnostic",
                "efficiency_error": result.efficiency_error,
                "note": "exact Shapley for additive singleton fragility; subset-cost Shapley not yet claimed",
            })
    write_csv(paths["tables"] / "shapley_fragility.csv", out)

    # Keep the machine-readable scientific summary aligned with the generated
    # Shapley diagnostic without creating another narrative artifact.
    top_by_claim: dict[str, str] = {}
    for claim_id in {row["claim_id"] for row in out}:
        finite = [
            row for row in out
            if row["claim_id"] == claim_id and row["status"] == "additive_singleton_diagnostic"
        ]
        if not finite:
            top_by_claim[claim_id] = "not_computable"
        else:
            top = max(finite, key=lambda r: abs(float(r["shapley_value"])))
            top_by_claim[claim_id] = "none_nonzero" if abs(float(top["shapley_value"])) < 1e-12 else top["dimension"]

    summary_path = paths["reports"] / "scientific_summary.json"
    if summary_path.is_file():
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        for item in payload.get("rows", []):
            item["shapley_top_dimension"] = top_by_claim.get(item["claim_id"], "not_computed")
        summary_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
