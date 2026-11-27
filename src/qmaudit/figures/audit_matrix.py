from __future__ import annotations

import csv
import json
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from ..project import ProjectPaths
from .common import QMA_ACCENT, QMA_MUTED, QMA_NA, apply_qma_style, save_pdf
from .cross_case import CLAIM_ORDER, LABELS

DIMENSIONS = ("input", "oracle", "output", "access", "preprocessing", "resources", "accuracy")


def _matrix(claims: dict[str, dict[str, Any]]) -> tuple[np.ndarray, list[dict[str, str]]]:
    values = np.zeros((len(CLAIM_ORDER), len(DIMENSIONS)), dtype=int)
    rows: list[dict[str, str]] = []
    for i, claim_id in enumerate(CLAIM_ORDER):
        diagnostic = claims[claim_id]["diagnostics"].get("conditional_sensitivity", {})
        if diagnostic.get("status") != "computed":
            values[i, :] = -1
        else:
            extrema = diagnostic.get("conditional_extrema", [])
            by_dimension: dict[str, list[float]] = {}
            for item in extrema:
                by_dimension.setdefault(item["dimension"], []).extend(
                    [abs(float(item["rho_min"])), abs(float(item["rho_max"]))]
                )
            for j, dimension in enumerate(DIMENSIONS):
                if dimension not in by_dimension:
                    values[i, j] = 0
                elif max(by_dimension[dimension], default=0.0) <= 1e-12:
                    values[i, j] = 1
                else:
                    values[i, j] = 2
        for j, dimension in enumerate(DIMENSIONS):
            rows.append(
                {
                    "claim_id": claim_id,
                    "dimension": dimension,
                    "state": {
                        "-1": "not_computed",
                        "0": "inactive",
                        "1": "active_zero",
                        "2": "active_nonzero",
                    }[str(values[i, j])],
                }
            )
    return values, rows


def render_dimension_activity_matrix(project: ProjectPaths) -> None:
    payload = json.loads((project.release / "scientific_summary.json").read_text(encoding="utf-8"))
    matrix, rows = _matrix(payload["claims"])
    csv_path = project.audit / "dimension_activity_matrix.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("claim_id", "dimension", "state"))
        writer.writeheader()
        writer.writerows(rows)

    apply_qma_style()
    figure, axis = plt.subplots(figsize=(8.7, 5.3))
    cmap = ListedColormap([QMA_NA, "white", QMA_MUTED, QMA_ACCENT])
    axis.imshow(matrix + 1, cmap=cmap, vmin=0, vmax=3, aspect="auto", interpolation="nearest")
    axis.set_xticks(np.arange(len(DIMENSIONS)), DIMENSIONS, rotation=28, ha="right", fontsize=8)
    axis.set_yticks(
        np.arange(len(CLAIM_ORDER)), [LABELS[item] for item in CLAIM_ORDER], fontsize=7.5
    )
    axis.set_xticks(np.arange(-0.5, len(DIMENSIONS), 1), minor=True)
    axis.set_yticks(np.arange(-0.5, len(CLAIM_ORDER), 1), minor=True)
    axis.grid(which="minor", color="white", linewidth=1.1)
    axis.tick_params(which="minor", bottom=False, left=False)
    axis.spines[:].set_visible(False)
    axis.legend(
        handles=(
            Patch(facecolor=QMA_ACCENT, label="active, non-zero"),
            Patch(facecolor=QMA_MUTED, label="active, zero"),
            Patch(facecolor="white", edgecolor=QMA_MUTED, label="inactive"),
            Patch(facecolor=QMA_NA, label="not computed"),
        ),
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=4,
        frameon=False,
        fontsize=7.3,
    )
    figure.subplots_adjust(left=0.28, right=0.985, top=0.985, bottom=0.22)
    save_pdf(figure, project.audit / "dimension_activity_matrix.pdf")
    plt.close(figure)
