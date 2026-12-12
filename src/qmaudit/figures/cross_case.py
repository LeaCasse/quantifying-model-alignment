from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..project import ProjectPaths
from .common import (
    EVIDENCE_STYLES,
    NATIVE_REFERENCE_STYLE,
    QMA_ACCENT,
    QMA_INK,
    QMA_LIGHT,
    QMA_MUTED,
    QMA_NA,
    apply_qma_style,
    save_pdf,
)

CLAIM_ORDER = (
    "grover:black_box_shared",
    "grover:shared_predicate_e2e",
    "grover:amortized_oracle_build",
    "grover:asymmetric_oracle_build",
    "qru:coherent_interface_repair",
    "hhl:state_output",
    "hhl:solution_sample",
    "hhl:observable",
    "hhl:k_entry",
    "hhl:full_vector",
    "recommendation:matched_sample_query",
    "recommendation:shared_build_amortized",
    "recommendation:shared_build_one_shot",
)

LABELS = {
    "grover:black_box_shared": "Grover: black box",
    "grover:shared_predicate_e2e": "Grover: shared predicate",
    "grover:amortized_oracle_build": "Grover: amortized build",
    "grover:asymmetric_oracle_build": "Grover: one-shot build",
    "qru:coherent_interface_repair": "QRU: coherent repair",
    "hhl:state_output": "HHL: state",
    "hhl:solution_sample": "HHL: sample",
    "hhl:observable": "HHL: observable",
    "hhl:k_entry": "HHL: $k$ entries",
    "hhl:full_vector": "HHL: full vector",
    "recommendation:matched_sample_query": "Rec.: matched S/Q",
    "recommendation:shared_build_amortized": "Rec.: amortized build",
    "recommendation:shared_build_one_shot": "Rec.: one-shot build",
}

PENALTY_LABELS = {
    ("grover:shared_predicate_e2e", "quantum", "resources"): "Grover shared: Q resource",
    ("grover:shared_predicate_e2e", "classical", "resources"): "Grover shared: C resource",
    ("grover:amortized_oracle_build", "quantum", "resources"): "Grover amortized: Q build",
    ("grover:asymmetric_oracle_build", "quantum", "resources"): "Grover one-shot: Q build",
    ("hhl:full_vector", "quantum", "output"): "HHL full vector: output",
    ("hhl:k_entry", "quantum", "output"): "HHL $k$ entries: output",
    ("hhl:observable", "quantum", "output"): "HHL observable: output",
    ("qru:coherent_interface_repair", "classical", "output"): "QRU repair: reprepare",
}

DIMENSION_STYLES = {
    "oracle": {"color": QMA_MUTED, "label": "oracle"},
    "preprocessing": {"color": "#80B9B4", "label": "preprocessing"},
    "resources": {"color": QMA_ACCENT, "label": "resources"},
    "output": {"color": QMA_INK, "label": "output"},
    "access": {"color": "#74899A", "label": "access"},
}


def _last(value: Any) -> float | None:
    if isinstance(value, list):
        value = value[-1] if value else None
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if np.isfinite(numeric) else None


def _rows(claims: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for claim_id in CLAIM_ORDER:
        claim = claims[claim_id]
        global_evidence = claim["evidence"]["global_claim"]
        tau = global_evidence["tau"]
        target = {
            "exact": global_evidence["p"],
            "stylized_estimate": global_evidence["p"],
            "empirical_estimate": global_evidence["p"],
            "upper_bound": global_evidence["U_Pi"],
            "lower_bound": global_evidence["L_Pi"],
        }.get(tau)
        rows.append(
            {
                "claim_id": claim_id,
                "case_family": claim["case_family"],
                "native": _last(claim["numeric_series"].get("native_advantage")),
                "target": _last(target),
                "tau": tau,
                "coverage_status": claim["baseline_search"]["coverage_status"],
                "conditional_sensitivity": claim["diagnostics"].get("conditional_sensitivity", {}),
            }
        )
    return rows


def _group_separators(axis: plt.Axes, rows: list[dict[str, Any]]) -> None:
    for index in range(1, len(rows)):
        if rows[index]["case_family"] != rows[index - 1]["case_family"]:
            axis.axhline(index - 0.5, color=QMA_MUTED, linewidth=0.85, zorder=0)


def _plot_evidence(axis: plt.Axes, rows: list[dict[str, Any]]) -> None:
    y = np.arange(len(rows))
    numeric = [
        value
        for row in rows
        for value in (row["native"], row["target"])
        if value is not None and value > 0
    ]
    xmin = min(numeric) / 4.0
    xmax = max(numeric) * 4.0

    axis.axvspan(xmin, 1.0, color=QMA_NA, alpha=0.72, zorder=0)
    axis.axvspan(1.0, xmax, color=QMA_LIGHT, alpha=0.58, zorder=0)
    axis.axvline(1.0, color=QMA_INK, linewidth=1.0, linestyle="--", alpha=0.85)
    _group_separators(axis, rows)

    for index, row in enumerate(rows):
        native = row["native"]
        target = row["target"]
        if native is not None and target is not None and native > 0 and target > 0:
            axis.plot([native, target], [index, index], color=QMA_MUTED, linewidth=0.9, zorder=2)
        if native is not None and native > 0:
            axis.scatter(
                native,
                index,
                zorder=4,
                **{
                    key: value
                    for key, value in NATIVE_REFERENCE_STYLE.items()
                    if key != "marker_id"
                },
            )
        if target is None or target <= 0:
            label = (
                "registry-empty"
                if row["coverage_status"] == "registry_relative_empty"
                else row["tau"]
            )
            axis.text(
                0.015,
                index,
                label,
                transform=axis.get_yaxis_transform(),
                ha="left",
                va="center",
                fontsize=7.2,
                fontstyle="italic",
                color=QMA_ACCENT,
            )
            continue
        style = EVIDENCE_STYLES[row["tau"]]
        if style["marker"] is not None:
            axis.scatter(
                target,
                index,
                zorder=5,
                **{key: value for key, value in style.items() if key != "marker_id"},
            )

    axis.set_xscale("log")
    axis.set_xlim(xmin, xmax)
    axis.set_ylim(len(rows) - 0.5, -0.5)
    axis.set_yticks(y, [LABELS[row["claim_id"]] for row in rows], fontsize=7.75)
    axis.set_xlabel(r"Classical / quantum cost $C_C/C_Q$")
    axis.grid(True, axis="x", which="major", color=QMA_MUTED, alpha=0.43, linewidth=0.6)
    axis.grid(True, axis="x", which="minor", color=QMA_MUTED, alpha=0.18, linewidth=0.35)
    axis.spines[["top", "right"]].set_visible(False)
    axis.text(
        0.12,
        1.018,
        "classical cheaper",
        transform=axis.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.5,
        fontweight="bold",
    )
    axis.text(
        0.80,
        1.018,
        "quantum cheaper",
        transform=axis.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.5,
        fontweight="bold",
        color=QMA_ACCENT,
    )


def _visible_conditional_extrema(row: dict[str, Any]) -> list[dict[str, Any]]:
    diagnostic = row["conditional_sensitivity"]
    if diagnostic.get("status") != "computed":
        return []
    canonical = {
        item["factor_id"]: float(item["rho_canonical_path"])
        for item in diagnostic["canonical_path"]
    }
    singleton = {
        item["factor_id"]: float(item["rho_singleton"])
        for item in diagnostic["additive_singleton"]["rows"]
    }
    visible: list[dict[str, Any]] = []
    for item in diagnostic["conditional_extrema"]:
        enriched = {
            **item,
            "rho_canonical_path": canonical.get(item["factor_id"]),
            "rho_singleton": singleton.get(item["factor_id"]),
        }
        values = (
            float(enriched["rho_min"]),
            float(enriched["rho_max"]),
            float(enriched["rho_canonical_path"] or 0.0),
            float(enriched["rho_singleton"] or 0.0),
        )
        if max(abs(value) for value in values) > 1e-12:
            visible.append(enriched)
    return visible


def _conditional_penalty_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in rows:
        for item in _visible_conditional_extrema(row):
            key = (row["claim_id"], item["side"], item["dimension"])
            records.append(
                {
                    **item,
                    "claim_id": row["claim_id"],
                    "case_family": row["case_family"],
                    "label": PENALTY_LABELS.get(
                        key,
                        f"{LABELS[row['claim_id']]}: {item['dimension']}",
                    ),
                }
            )
    family_order = {"Grover": 0, "HHL": 1, "QRU": 2, "Recommendation": 3}
    return sorted(
        records,
        key=lambda item: (
            family_order.get(item["case_family"], 99),
            CLAIM_ORDER.index(item["claim_id"]),
            int(item["sequence_index"]),
            item["side"],
        ),
    )


def _plot_conditional_penalty(axis: plt.Axes, rows: list[dict[str, Any]]) -> None:
    records = _conditional_penalty_rows(rows)
    numeric = [
        float(value)
        for item in records
        for value in (
            item["rho_min"],
            item["rho_max"],
            item.get("rho_canonical_path"),
            item.get("rho_singleton"),
        )
        if value is not None
    ]
    bound = max((abs(value) for value in numeric), default=1.0) * 1.10
    axis.axvline(0.0, color=QMA_INK, linewidth=1.0, alpha=0.85)

    for index, item in enumerate(records):
        lower = float(item["rho_min"])
        upper = float(item["rho_max"])
        midpoint = 0.5 * (lower + upper)
        style = DIMENSION_STYLES.get(item["dimension"], DIMENSION_STYLES["resources"])
        axis.errorbar(
            midpoint,
            index,
            xerr=[[midpoint - lower], [upper - midpoint]],
            fmt="none",
            ecolor=style["color"],
            elinewidth=2.1,
            capsize=3.0,
            capthick=1.0,
            zorder=2,
        )
        canonical = item.get("rho_canonical_path")
        if canonical is not None:
            axis.scatter(
                float(canonical),
                index - 0.075,
                marker="o",
                s=17,
                color=style["color"],
                zorder=5,
            )
        singleton = item.get("rho_singleton")
        if singleton is not None:
            axis.scatter(
                float(singleton),
                index + 0.075,
                marker="o",
                s=27,
                facecolor="white",
                edgecolor=style["color"],
                linewidth=1.0,
                zorder=4,
            )

    for index in range(1, len(records)):
        if records[index]["case_family"] != records[index - 1]["case_family"]:
            axis.axhline(index - 0.5, color=QMA_MUTED, linewidth=0.75, zorder=0)

    axis.set_xlim(-bound, bound)
    axis.set_ylim(len(records) - 0.5, -0.5)
    axis.set_yticks(
        np.arange(len(records)),
        [item["label"] for item in records],
        fontsize=7.15,
    )
    axis.set_xlabel(r"Conditional log penalty $\rho_{k\mid S}$")
    axis.grid(True, axis="x", color=QMA_MUTED, alpha=0.32, linewidth=0.5)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0, pad=2)
    axis.text(
        0.14,
        1.018,
        "strengthens Q",
        transform=axis.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.3,
        fontweight="bold",
        color=QMA_ACCENT,
    )
    axis.text(
        0.86,
        1.018,
        "weakens Q",
        transform=axis.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.3,
        fontweight="bold",
    )


def _plot_cross_case_audit(claims: dict[str, dict[str, Any]], path: Path) -> None:
    """Plot claim evidence and context-conditional alignment penalties."""
    rows = _rows(claims)
    apply_qma_style()
    figure, (evidence_axis, penalty_axis) = plt.subplots(
        1,
        2,
        figsize=(11.25, 6.0),
        gridspec_kw={"width_ratios": [1.48, 1.02], "wspace": 0.49},
    )
    _plot_evidence(evidence_axis, rows)
    _plot_conditional_penalty(penalty_axis, rows)
    evidence_axis.text(
        0.0,
        1.055,
        "(a)",
        transform=evidence_axis.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
    )
    penalty_axis.text(
        0.0,
        1.055,
        "(b)",
        transform=penalty_axis.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
    )

    evidence_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="white",
            markeredgecolor=QMA_INK,
            markersize=5.0,
            label="native",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            color="none",
            markerfacecolor=QMA_INK,
            markeredgecolor=QMA_INK,
            markersize=5.0,
            label="model-exact",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            color="none",
            markerfacecolor="white",
            markeredgecolor=QMA_ACCENT,
            markersize=5.0,
            label="proxy",
        ),
        Line2D(
            [0],
            [0],
            marker="^",
            color="none",
            markerfacecolor="white",
            markeredgecolor=QMA_ACCENT,
            markersize=5.2,
            label="empirical",
        ),
        Line2D(
            [0],
            [0],
            marker="<",
            color="none",
            markerfacecolor=QMA_ACCENT,
            markeredgecolor=QMA_INK,
            markersize=5.0,
            label="upper bound",
        ),
    ]
    evidence_axis.legend(
        handles=evidence_handles,
        loc="upper center",
        bbox_to_anchor=(0.50, -0.135),
        ncol=5,
        frameon=False,
        fontsize=7.1,
        handletextpad=0.35,
        columnspacing=1.0,
    )
    penalty_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color=QMA_INK,
            markerfacecolor=QMA_INK,
            markersize=3.5,
            linewidth=0,
            label="path",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color=QMA_INK,
            markerfacecolor="white",
            markersize=4.7,
            linewidth=0,
            label="singleton",
        ),
        Patch(
            facecolor=DIMENSION_STYLES["resources"]["color"],
            edgecolor="none",
            label="resource",
        ),
        Patch(
            facecolor=DIMENSION_STYLES["output"]["color"],
            edgecolor="none",
            label="output",
        ),
    ]
    penalty_axis.legend(
        handles=penalty_handles,
        loc="upper center",
        bbox_to_anchor=(0.50, -0.135),
        ncol=4,
        frameon=False,
        fontsize=6.8,
        handlelength=1.0,
        handletextpad=0.3,
        columnspacing=0.65,
    )

    figure.subplots_adjust(left=0.175, right=0.985, top=0.955, bottom=0.19)
    save_pdf(figure, path)
    plt.close(figure)


def render_cross_case_figure(project: ProjectPaths, destination: Path | None = None) -> None:
    payload = json.loads((project.release / "scientific_summary.json").read_text(encoding="utf-8"))
    _plot_cross_case_audit(
        payload["claims"],
        destination or project.figures / "cross_case_audit.pdf",
    )


def build_cross_case_figure_trace(claims: dict[str, dict[str, Any]]) -> list[dict[str, object]]:
    """Return the semantic evidence and conversion trace displayed by the figure."""
    trace: list[dict[str, object]] = []
    rows = _rows(claims)
    for row_index, row in enumerate(rows):
        if row["native"] is not None and row["native"] > 0:
            trace.append(
                {
                    "figure": "cross_case_audit.pdf",
                    "panel": "a",
                    "claim_id": row["claim_id"],
                    "semantic_role": "native_reference",
                    "evidence_type": "native_reference",
                    "marker_id": NATIVE_REFERENCE_STYLE["marker_id"],
                    "x": row["native"],
                    "row_index": row_index,
                }
            )
        style = EVIDENCE_STYLES[row["tau"]]
        trace.append(
            {
                "figure": "cross_case_audit.pdf",
                "panel": "a",
                "claim_id": row["claim_id"],
                "semantic_role": "aligned_evidence",
                "evidence_type": row["tau"],
                "marker_id": style["marker_id"],
                "x": "" if row["target"] is None else row["target"],
                "row_index": row_index,
            }
        )
    for row_index, item in enumerate(_conditional_penalty_rows(rows)):
        trace.append(
            {
                "figure": "cross_case_audit.pdf",
                "panel": "b",
                "claim_id": item["claim_id"],
                "semantic_role": "conditional_penalty_interval",
                "conversion_id": item["conversion_id"],
                "dimension": item["dimension"],
                "sequence_index": int(item["sequence_index"]),
                "rho_min": float(item["rho_min"]),
                "rho_max": float(item["rho_max"]),
                "rho_canonical_path": item.get("rho_canonical_path"),
                "rho_singleton": item.get("rho_singleton"),
                "row_index": row_index,
            }
        )
    return trace
