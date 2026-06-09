from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .reporting import write_csv, write_json, write_latex_table
from .audit import (
    BaselineSetScope,
    ProblemSizeScope,
    classify_global_raa_relation,
    infer_ratio_evidence,
)

FRAGILITY_DIMENSIONS = (
    "input",
    "oracle",
    "output",
    "access",
    "preprocessing",
    "resources",
    "accuracy",
    "failure_probability",
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _last_by(rows: Iterable[dict[str, str]], key: str) -> dict[str, dict[str, str]]:
    selected: dict[str, dict[str, str]] = {}
    for row in rows:
        current = selected.get(row[key])
        if current is None or float(row["N"]) > float(current["N"]):
            selected[row[key]] = row
    return selected


def _finite_status(ratio: float, ratio_evidence: str = "exact") -> str:
    """Classify only what the evidence direction logically supports."""
    tol = 1e-12
    if ratio_evidence == "exact":
        if ratio > 1.0 + tol:
            return "quantum_cheaper_at_max_N"
        if ratio < 1.0 - tol:
            return "classical_cheaper_at_max_N"
        return "equal_cost_at_max_N"
    if ratio_evidence == "upper_bound":
        if ratio < 1.0 - tol:
            return "classical_cheaper_certified_at_max_N"
        return "inconclusive_from_upper_bound_at_max_N"
    if ratio_evidence == "lower_bound":
        if ratio > 1.0 + tol:
            return "quantum_cheaper_certified_at_max_N"
        return "inconclusive_from_lower_bound_at_max_N"
    if ratio_evidence in {"stylized_estimate", "empirical_estimate"}:
        if ratio > 1.0 + tol:
            return "quantum_cheaper_in_declared_scenario_at_max_N"
        if ratio < 1.0 - tol:
            return "classical_cheaper_in_declared_scenario_at_max_N"
        return "equal_in_declared_scenario_at_max_N"
    return "inconclusive_at_max_N"


def _dimension_scaling_status(values: np.ndarray, sizes: np.ndarray) -> str:
    if values.size < 3:
        return "insufficient_points"
    log_x = np.log(sizes)
    log_y = np.log(values)
    slope = float(np.polyfit(log_x[-max(10, values.size // 4):], log_y[-max(10, values.size // 4):], 1)[0])
    if slope > 1e-3:
        return "ratio_increases_with_dimension"
    if slope < -1e-3:
        return "ratio_decreases_with_dimension"
    return "ratio_constant_in_dimension"


def _semantics_fields(
    *,
    numerator_evidence: str,
    denominator_evidence: str,
    baseline_scope: BaselineSetScope,
    problem_size_scope: ProblemSizeScope,
) -> dict[str, str]:
    ratio_evidence = infer_ratio_evidence(numerator_evidence, denominator_evidence)
    return {
        "ratio_evidence": ratio_evidence.value,
        "baseline_set_scope": baseline_scope.value,
        "problem_size_scope": problem_size_scope.value,
        "global_raa_relation": classify_global_raa_relation(ratio_evidence, baseline_scope),
    }


def _hhl_baseline_evidence(baseline_id: str) -> str:
    if baseline_id == "cg_sparse_spd_upper_bound":
        return "upper_bound"
    return "stylized_proxy"


def build_global_audit(outputs_root: Path) -> tuple[list[dict], list[dict]]:
    reports = outputs_root / "reports"
    tables = outputs_root / "tables"
    figures = outputs_root / "figures"

    grover_report = _read_json(reports / "grover_audit.json")
    hhl_report = _read_json(reports / "hhl_audit.json")
    recommendation_report = _read_json(reports / "recommendation_audit.json")

    grover_curves = _read_csv(tables / "grover_curves.csv")
    grover_fragility = _read_csv(tables / "grover_fragility.csv")
    hhl_curves = _read_csv(tables / "hhl_curves.csv")
    recommendation_curves = _read_csv(tables / "recommendation_curves.csv")

    grover_last = _last_by(grover_curves, "scenario_id")
    grover_frag_last = _last_by(grover_fragility, "scenario_id")
    hhl_last = _last_by(hhl_curves, "task")
    recommendation_last = recommendation_curves[-1]

    audit_rows: list[dict] = []
    fragility_rows: list[dict] = []

    for summary in grover_report["rows"]:
        scenario_id = summary["scenario_id"]
        curve = grover_last[scenario_id]
        frag = grover_frag_last[scenario_id]
        ratio = float(curve["aligned_advantage"])
        rho_oracle = float(frag["rho_oracle"])
        rho_pre = float(frag["rho_preprocessing"])
        dominant = "oracle" if abs(rho_oracle) >= abs(rho_pre) else "preprocessing"
        audit_rows.append({
            "claim_id": f"grover:{scenario_id}",
            "case_family": "Grover",
            "task": "marked_item_search",
            "policy": summary["policy"],
            "admissible": True,
            "evidence_type": summary["evidence_type"],
            "representative_N": float(curve["N"]),
            "native_advantage": float(curve["native_advantage"]),
            "aligned_advantage": ratio,
            "raa": ratio,
            "survival_factor": float(curve["survival_factor"]),
            "minimizing_baseline": "classical_search_model",
            "dominant_fragility": dominant,
            "rho_dominant": max((rho_oracle, rho_pre), key=abs),
            "finite_status": _finite_status(ratio),
            "scaling_status": summary["asymptotic_status"],
            **_semantics_fields(
                numerator_evidence="exact",
                denominator_evidence="exact",
                baseline_scope=(
                    BaselineSetScope.COMPLETE_UNDER_DECLARED_MODEL
                    if scenario_id == "black_box_shared"
                    else BaselineSetScope.DECLARED_SUBSET
                ),
                problem_size_scope=ProblemSizeScope.ANALYTIC,
            ),
        })
        fragility_rows.append({
            "claim_id": f"grover:{scenario_id}",
            "input": np.nan,
            "oracle": rho_oracle,
            "output": np.nan,
            "access": np.nan,
            "preprocessing": rho_pre,
            "resources": np.nan,
            "accuracy": np.nan,
            "failure_probability": np.nan,
        })

    audit_rows.append({
        "claim_id": "hhl:state_output",
        "case_family": "HHL",
        "task": "state_preparation",
        "policy": "native_state_output",
        "admissible": False,
        "evidence_type": "stylized_proxy",
        "representative_N": "",
        "native_advantage": "",
        "aligned_advantage": "",
        "raa": "",
        "survival_factor": "",
        "minimizing_baseline": "",
        "dominant_fragility": "",
        "rho_dominant": "",
        "finite_status": "no_admissible_classical_baseline",
        "scaling_status": "not_defined",
        "ratio_evidence": "undefined",
        "baseline_set_scope": "empty",
        "problem_size_scope": "finite_grid",
        "global_raa_relation": "undefined",
    })
    fragility_rows.append({"claim_id": "hhl:state_output", **{d: np.nan for d in FRAGILITY_DIMENSIONS}})

    hhl_evidence = {item["task"]: item["quantum_evidence"] for item in hhl_report["summaries"]}
    for task, curve in hhl_last.items():
        ratio = float(curve["raa"])
        rho_output = float(curve["rho_output"])
        task_rows = [row for row in hhl_curves if row["task"] == task]
        sizes = np.array([float(row["N"]) for row in task_rows])
        values = np.array([float(row["raa"]) for row in task_rows])
        semantics = _semantics_fields(
            numerator_evidence=_hhl_baseline_evidence(curve["minimizing_baseline"]),
            denominator_evidence=hhl_evidence[task],
            baseline_scope=BaselineSetScope.DECLARED_SUBSET,
            problem_size_scope=ProblemSizeScope.FINITE_GRID,
        )
        audit_rows.append({
            "claim_id": f"hhl:{task}",
            "case_family": "HHL",
            "task": task,
            "policy": "task_specific_output_alignment",
            "admissible": True,
            "evidence_type": hhl_evidence[task],
            "representative_N": float(curve["N"]),
            "native_advantage": "",
            "aligned_advantage": ratio,
            "raa": ratio,
            "survival_factor": float(curve["survival_factor"]),
            "minimizing_baseline": curve["minimizing_baseline"],
            "dominant_fragility": "output",
            "rho_dominant": rho_output,
            "finite_status": _finite_status(ratio, semantics["ratio_evidence"]),
            "scaling_status": _dimension_scaling_status(values, sizes),
            **semantics,
        })
        fragility_rows.append({
            "claim_id": f"hhl:{task}",
            "input": np.nan,
            "oracle": np.nan,
            "output": rho_output,
            "access": np.nan,
            "preprocessing": np.nan,
            "resources": np.nan,
            "accuracy": np.nan,
            "failure_probability": np.nan,
        })

    rec_sizes = np.array([float(row["N"]) for row in recommendation_curves])
    rec_values = np.array([float(row["raa_matched_access"]) for row in recommendation_curves])
    rec_ratio = float(recommendation_last["raa_matched_access"])
    rec_rho = float(recommendation_last["rho_access"])
    rec_semantics = _semantics_fields(
        numerator_evidence="stylized_proxy",
        denominator_evidence="stylized_proxy",
        baseline_scope=BaselineSetScope.DECLARED_SUBSET,
        problem_size_scope=ProblemSizeScope.FINITE_GRID,
    )
    audit_rows.append({
        "claim_id": "recommendation:matched_sample_query",
        "case_family": "Recommendation",
        "task": "recommendation_sample",
        "policy": "matched_access",
        "admissible": bool(recommendation_report["matched_access_admissible"]),
        "evidence_type": "stylized_proxy",
        "representative_N": float(recommendation_last["N"]),
        "native_advantage": float(recommendation_last["native_misaligned_reference"]),
        "aligned_advantage": float(recommendation_last["matched_access_ratio"]),
        "raa": rec_ratio,
        "survival_factor": float(recommendation_last["survival_access"]),
        "minimizing_baseline": recommendation_last["minimizing_baseline"],
        "dominant_fragility": "access",
        "rho_dominant": rec_rho,
        "finite_status": _finite_status(rec_ratio, rec_semantics["ratio_evidence"]),
        "scaling_status": _dimension_scaling_status(rec_values, rec_sizes),
        **rec_semantics,
    })
    fragility_rows.append({
        "claim_id": "recommendation:matched_sample_query",
        "input": np.nan,
        "oracle": np.nan,
        "output": np.nan,
        "access": rec_rho,
        "preprocessing": np.nan,
        "resources": np.nan,
        "accuracy": np.nan,
        "failure_probability": np.nan,
    })

    write_csv(tables / "audit_matrix.csv", audit_rows)
    write_json(reports / "audit_matrix.json", {
        "status": "generated_from_case_study_outputs",
        "rows": audit_rows,
        "interpretation": (
            "Finite-status labels compare costs at the largest configured problem size. "
            "Scaling-status labels are either analytic Grover exponent classifications or numerical trend classifications. "
            "ratio_evidence describes the logical status of the minimizing cost ratio; baseline_set_scope records whether "
            "the implementation covers a complete declared model, only a declared subset, or no admissible baseline. "
            "For a declared subset, an exact minimum is only an upper bound on the global RAA."
        ),
    })
    write_latex_table(
        tables / "audit_matrix.tex",
        audit_rows,
        columns=[
            "claim_id",
            "evidence_type",
            "policy",
            "minimizing_baseline",
            "finite_status",
            "scaling_status",
            "dominant_fragility",
            "ratio_evidence",
            "global_raa_relation",
        ],
    )
    write_csv(tables / "fragility_matrix.csv", fragility_rows)
    _plot_fragility_heatmap(fragility_rows, figures / "global_fragility_heatmap.pdf")
    _plot_fragility_heatmap(fragility_rows, figures / "global_fragility_heatmap.png", dpi=220)
    _plot_result_semantics(audit_rows, figures / "audit_result_semantics.pdf")
    _plot_result_semantics(audit_rows, figures / "audit_result_semantics.png", dpi=220)
    return audit_rows, fragility_rows


def _plot_result_semantics(rows: list[dict], path: Path, dpi: int | None = None) -> None:
    columns = ("admissible", "ratio_evidence", "baseline_set_scope", "problem_size_scope")
    category_maps = {
        "admissible": {False: 0, True: 1},
        "ratio_evidence": {
            "undefined": 0, "indeterminate": 1, "stylized_estimate": 2,
            "empirical_estimate": 3, "lower_bound": 4, "upper_bound": 5, "exact": 6,
        },
        "baseline_set_scope": {"empty": 0, "declared_subset": 1, "complete_under_declared_model": 2},
        "problem_size_scope": {"finite_grid": 0, "analytic": 1},
    }
    matrix = np.array([[category_maps[c][row[c]] for c in columns] for row in rows], dtype=float)
    labels = [row["claim_id"] for row in rows]
    fig, axis = plt.subplots(figsize=(8.4, max(5.0, 0.43 * len(rows) + 1.8)))
    image = axis.imshow(matrix, aspect="auto", cmap="viridis")
    axis.set_xticks(range(len(columns)), columns, rotation=25, ha="right")
    axis.set_yticks(range(len(labels)), labels)
    axis.set_title("Logical status of generated audit quantities")
    for i, row in enumerate(rows):
        texts = (
            "yes" if row["admissible"] else "no",
            row["ratio_evidence"],
            row["baseline_set_scope"],
            row["problem_size_scope"],
        )
        for j, text in enumerate(texts):
            axis.text(j, i, text.replace("_", "\n"), ha="center", va="center", fontsize=6.5, color="white")
    fig.colorbar(image, ax=axis, fraction=0.025, pad=0.02, label="categorical code (labels are authoritative)")
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def _plot_fragility_heatmap(rows: list[dict], path: Path, dpi: int | None = None) -> None:
    label_map = {
        "grover:amortized_oracle_build": "Grover: amortized build",
        "grover:asymmetric_oracle_build": "Grover: one-shot build",
        "grover:black_box_shared": "Grover: shared black box",
        "grover:shared_predicate_e2e": "Grover: shared predicate",
        "hhl:state_output": "HHL: state output",
        "hhl:observable": "HHL: observable",
        "hhl:k_entry": "HHL: k-entry",
        "hhl:full_vector": "HHL: full vector",
        "recommendation:matched_sample_query": "Recommendation: matched S/Q",
    }
    labels = [label_map.get(row["claim_id"], row["claim_id"]) for row in rows]
    matrix = np.array([[row[d] for d in FRAGILITY_DIMENSIONS] for row in rows], dtype=float)
    finite = matrix[np.isfinite(matrix)]
    bound = max(float(np.max(np.abs(finite))) if finite.size else 1.0, 1e-9)
    masked = np.ma.masked_invalid(matrix)

    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad(color="0.88")
    fig_height = max(5.2, 0.43 * len(labels) + 1.8)
    fig, axis = plt.subplots(figsize=(10.0, fig_height))
    image = axis.imshow(masked, aspect="auto", cmap=cmap, vmin=-bound, vmax=bound)
    axis.set_xticks(range(len(FRAGILITY_DIMENSIONS)), [d.replace("_", " ") for d in FRAGILITY_DIMENSIONS], rotation=35, ha="right")
    axis.set_yticks(range(len(labels)), labels)
    axis.set_title("Global model-alignment fragility atlas at the largest configured size")
    colorbar = fig.colorbar(image, ax=axis)
    colorbar.set_label(r"$\rho=\log(\Delta_Q)-\log(\Delta_C)$")

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            if np.isfinite(value):
                axis.text(j, i, f"{value:.2g}", ha="center", va="center", fontsize=7)
            else:
                axis.text(j, i, "N/A", ha="center", va="center", fontsize=6, color="0.45")
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
