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
from .style import QMA_ACCENT, QMA_INK, QMA_LIGHT, QMA_MUTED, QMA_NA, apply_qma_style
from .claims import classify_certification_direction, classify_claim_status, validate_claim_record
from .domains import export_cost_model_domains
from .conversions import export_conversion_edges
from .lower_bounds import export_lower_bound_registry
from .access_costs import export_access_model_costs
from .candidate_admissibility import export_admissibility_candidate_tables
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


def _as_float_or_none(value: object) -> float | None:
    if value in (None, "", "nan"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _decorate_claim_rows(rows: list[dict]) -> None:
    for row in rows:
        row.setdefault("claim_target", "declared_set_raa")
        status = classify_claim_status(
            ratio_evidence=row["ratio_evidence"],
            baseline_set_scope=row["baseline_set_scope"],
            problem_size_scope=row["problem_size_scope"],
            admissible=bool(row["admissible"]),
            theorem_class=row.get("claim_id") == "recommendation:theorem_class_access",
        )
        value = _as_float_or_none(row.get("raa"))
        evidence = row["ratio_evidence"]
        lower = upper = point = None
        if evidence == "exact" and value is not None:
            lower = upper = point = value
        elif evidence == "upper_bound" and value is not None:
            upper = value
        elif evidence == "lower_bound" and value is not None:
            lower = value
        elif evidence in {"stylized_estimate", "empirical_estimate"} and value is not None:
            point = value
        direction = classify_certification_direction(
            ratio_lower=lower,
            ratio_upper=upper,
            ratio_point=point,
            ratio_evidence=evidence,
        )
        if evidence == "upper_bound" and upper is not None and upper >= 1.0:
            status = type(status).INDETERMINATE
        if evidence == "lower_bound" and lower is not None and lower <= 1.0:
            status = type(status).INDETERMINATE
        row["claim_status"] = status.value
        row["certification_direction"] = direction.value
        row["ratio_lower_bound"] = "" if lower is None else lower
        row["ratio_upper_bound"] = "" if upper is None else upper
        row["ratio_point_estimate"] = "" if point is None else point
        row["L_Pi"] = "" if lower is None else lower
        row["U_Pi"] = "" if upper is None else upper
        validate_claim_record(row)


def _write_survival_audit(tables: Path, figures: Path, rows: list[dict]) -> None:
    selected = []
    for row in rows:
        if all(_as_float_or_none(row.get(key)) is None for key in ("native_advantage", "aligned_advantage", "raa")):
            continue
        selected.append({
            "claim_id": row["claim_id"],
            "case_family": row["case_family"],
            "native_advantage": row.get("native_advantage", ""),
            "aligned_advantage": row.get("aligned_advantage", ""),
            "declared_raa": row.get("raa", ""),
            "survival_factor": row.get("survival_factor", ""),
            "ratio_evidence": row.get("ratio_evidence", ""),
            "ratio_lower_bound": row.get("ratio_lower_bound", ""),
            "ratio_upper_bound": row.get("ratio_upper_bound", ""),
            "ratio_point_estimate": row.get("ratio_point_estimate", ""),
            "claim_status": row.get("claim_status", ""),
            "certification_direction": row.get("certification_direction", ""),
            "minimizing_baseline": row.get("minimizing_baseline", ""),
        })
    write_csv(tables / "survival_audit_summary.csv", selected)

    label_map = {
        "grover:amortized_oracle_build": "Grover: amortized build",
        "grover:asymmetric_oracle_build": "Grover: one-shot build",
        "grover:black_box_shared": "Grover: black box",
        "grover:shared_predicate_e2e": "Grover: shared predicate",
        "hhl:observable": "HHL: observable",
        "hhl:k_entry": "HHL: k-entry",
        "hhl:full_vector": "HHL: full vector",
        "recommendation:matched_sample_query": "Recommendation: matched S/Q",
    }
    labels = [label_map.get(r["claim_id"], r["claim_id"].replace(":", ": ").replace("_", " ")) for r in selected]
    fig_height = max(5.2, 0.46 * len(selected) + 2.0)
    apply_qma_style()
    fig, ax = plt.subplots(figsize=(9.2, fig_height))
    y = np.arange(len(selected))

    numeric_values = []
    for row in selected:
        for key in ("native_advantage", "declared_raa", "ratio_lower_bound", "ratio_upper_bound", "ratio_point_estimate"):
            value = _as_float_or_none(row.get(key))
            if value is not None and value > 0:
                numeric_values.append(value)
    xmin = min(numeric_values) / 4 if numeric_values else 1e-3
    xmax = max(numeric_values) * 4 if numeric_values else 1e3

    ax.axvspan(xmin, 1.0, color=QMA_MUTED, alpha=0.08, zorder=0)
    ax.axvspan(1.0, xmax, color=QMA_ACCENT, alpha=0.055, zorder=0)
    ax.axvline(1.0, color=QMA_INK, linewidth=1.0, linestyle="--", alpha=0.75, zorder=1)

    # Subtle case-family bands preserve the structure without adding extra labels.
    family_boundaries = []
    for i in range(1, len(selected)):
        if selected[i]["case_family"] != selected[i - 1]["case_family"]:
            family_boundaries.append(i - 0.5)
    for boundary in family_boundaries:
        ax.axhline(boundary, color=QMA_MUTED, linewidth=0.8, alpha=0.9, zorder=1)

    for i, row in enumerate(selected):
        evidence = row["ratio_evidence"]
        native = _as_float_or_none(row.get("native_advantage"))
        raa = _as_float_or_none(row.get("declared_raa"))
        lower = _as_float_or_none(row.get("ratio_lower_bound"))
        upper = _as_float_or_none(row.get("ratio_upper_bound"))
        point = _as_float_or_none(row.get("ratio_point_estimate"))

        if native is not None and native > 0:
            ax.scatter(native, i, marker="o", s=50, facecolor="white", edgecolor=QMA_INK, linewidth=1.0, zorder=4)
        if evidence == "exact" and raa is not None and raa > 0:
            ax.scatter(raa, i, marker="D", s=52, facecolor=QMA_INK, edgecolor=QMA_INK, linewidth=0.7, zorder=5)
            if native is not None and native > 0 and abs(np.log(native) - np.log(raa)) > 1e-12:
                ax.plot([native, raa], [i, i], color=QMA_INK, linewidth=0.9, alpha=0.35, zorder=2)
        elif evidence == "stylized_estimate" and point is not None and point > 0:
            ax.scatter(point, i, marker="D", s=54, facecolor="white", edgecolor=QMA_ACCENT, linewidth=1.35, zorder=5)
            if native is not None and native > 0:
                ax.plot([native, point], [i, i], color=QMA_ACCENT, linewidth=0.9, alpha=0.35, zorder=2)
        elif evidence == "upper_bound" and upper is not None and upper > 0:
            ax.hlines(i, xmin, upper, color=QMA_INK, linewidth=1.4, alpha=0.75, zorder=3)
            ax.scatter(upper, i, marker="<", s=64, facecolor=QMA_ACCENT, edgecolor=QMA_INK, linewidth=0.6, zorder=5)
            ax.text(upper * 1.18, i, r"$\leq$", va="center", ha="left", fontsize=8, color=QMA_INK)
        elif evidence == "lower_bound" and lower is not None and lower > 0:
            ax.hlines(i, lower, xmax, color=QMA_INK, linewidth=1.4, alpha=0.75, zorder=3)
            ax.scatter(lower, i, marker=">", s=64, facecolor=QMA_ACCENT, edgecolor=QMA_INK, linewidth=0.6, zorder=5)
            ax.text(lower / 1.18, i, r"$\geq$", va="center", ha="right", fontsize=8, color=QMA_INK)

    ax.set_xscale("log")
    ax.set_xlim(xmin, xmax)
    ax.set_yticks(y, labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Classical / quantum cost ratio")
    ax.set_title("Survival audit")
    ax.text(xmin * 1.05, len(selected) + 0.05, "classical-favouring", ha="left", va="bottom", fontsize=7.5, color=QMA_INK, alpha=0.75)
    ax.text(xmax / 1.05, len(selected) + 0.05, "quantum-favouring", ha="right", va="bottom", fontsize=7.5, color=QMA_INK, alpha=0.75)
    from matplotlib.lines import Line2D
    legend_items = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=QMA_INK, markersize=6, label="native"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=QMA_INK, markeredgecolor=QMA_INK, markersize=6, label="exact RAA"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white", markeredgecolor=QMA_ACCENT, markersize=6, label="proxy"),
        Line2D([0], [0], marker="<", color=QMA_INK, markerfacecolor=QMA_ACCENT, markeredgecolor=QMA_INK, markersize=6, label="upper bound"),
    ]
    ax.legend(handles=legend_items, loc="upper center", bbox_to_anchor=(0.50, -0.13), fontsize=7.5, frameon=False, ncol=4)
    ax.grid(True, axis="x", which="both", color=QMA_MUTED, alpha=0.35, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(figures / "survival_audit_plot.pdf")
    fig.savefig(figures / "survival_audit_plot.png", dpi=220)
    plt.close(fig)


def _write_evidence_interval_audit(tables: Path, reports: Path, rows: list[dict]) -> None:
    out = []
    for row in rows:
        out.append({
            "claim_id": row["claim_id"],
            "ratio_lower_bound": row.get("ratio_lower_bound", ""),
            "ratio_upper_bound": row.get("ratio_upper_bound", ""),
            "ratio_point_estimate": row.get("ratio_point_estimate", ""),
            "ratio_evidence": row["ratio_evidence"],
            "claim_status": row["claim_status"],
            "certification_direction": row["certification_direction"],
        })
    write_csv(tables / "evidence_interval_audit.csv", out)
    write_json(reports / "evidence_interval_audit.json", {"rows": out})


def _write_fragility_status(tables: Path, rows: list[dict]) -> None:
    status_rows = []
    for row in rows:
        claim_id = row["claim_id"]
        for dimension in FRAGILITY_DIMENSIONS:
            value = row.get(dimension)
            if np.isfinite(value) if isinstance(value, float) else False:
                status = "finite"
            else:
                if "state_output" in claim_id:
                    status = "undefined_admissibility"
                elif dimension in {"input", "oracle", "access", "output"}:
                    status = "not_isolated"
                else:
                    status = "not_isolated"
            status_rows.append({"claim_id": claim_id, "dimension": dimension, "value": value if status == "finite" else "", "status": status})
    write_csv(tables / "fragility_matrix_status.csv", status_rows)


def _format_ratio(value: object) -> str:
    number = _as_float_or_none(value)
    if number is None:
        return "--"
    if number == 0:
        return "0"
    if abs(number) >= 1000 or abs(number) < 0.01:
        return f"{number:.2e}"
    return f"{number:.3g}"


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def _write_case_tables(tables: Path, rows: list[dict]) -> None:
    case_rows = []
    for row in rows:
        case_rows.append({
            "case": row["case_family"],
            "scenario_task": row["task"],
            "policy": row["policy"],
            "best_admissible_baseline": row.get("minimizing_baseline", ""),
            "native_advantage": row.get("native_advantage", ""),
            "aligned_advantage": row.get("aligned_advantage", ""),
            "declared_set_raa": row.get("raa", ""),
            "evidence_label": row.get("ratio_evidence", ""),
            "claim_status": row.get("claim_status", ""),
            "finite_status": row.get("finite_status", ""),
            "scaling_status": row.get("scaling_status", ""),
        })
    write_csv(tables / "case_study_audit_summary.csv", case_rows)

    claim_label = {
        "grover:black_box_shared": "Grover black-box",
        "grover:shared_predicate_e2e": "Grover shared predicate",
        "grover:asymmetric_oracle_build": "Grover one-shot build",
        "grover:amortized_oracle_build": "Grover amortized build",
        "hhl:state_output": "HHL state",
        "hhl:observable": "HHL observable",
        "hhl:k_entry": "HHL $k$-entry",
        "hhl:full_vector": "HHL full vector",
        "recommendation:theorem_class_access": "Recommendation access",
        "recommendation:matched_sample_query": "Recommendation numeric",
    }
    evidence_label = {
        "exact": "exact",
        "upper_bound": "upper bound",
        "stylized_estimate": "proxy",
        "undefined": "undefined",
    }
    status_label = {
        "CERTIFIED_EXACT": "certified in model",
        "MODEL_EXACT_DECLARED_SET": "declared-set exact",
        "STYLIZED_SCENARIO": "scenario only",
        "INDETERMINATE": "inconclusive",
        "UNDEFINED": "undefined",
        "THEOREM_CLASS": "theorem-class",
    }
    paper_lines = [
        r"\begin{tabular}{llll}",
        r"\toprule",
        r"Claim & Evidence & Reported quantity & Status \\",
        r"\midrule",
    ]
    row_end = r"\\"
    for row in rows:
        cid = row["claim_id"]
        if cid == "recommendation:theorem_class_access":
            quantity = r"no increasing $D$-separation"
        elif row.get("ratio_evidence") == "upper_bound":
            quantity = rf"$U_\Pi={_format_ratio(row.get('ratio_upper_bound'))}$"
        elif row.get("ratio_evidence") == "undefined":
            quantity = "--"
        else:
            quantity = rf"$\widehat{{\mathrm{{RAA}}}}_\Pi={_format_ratio(row.get('raa'))}$"
        evidence_text = evidence_label.get(row.get("ratio_evidence", ""), row.get("ratio_evidence", ""))
        status_text = status_label.get(row.get("claim_status", ""), row.get("claim_status", ""))
        paper_lines.append("{} & {} & {} & {} {}".format(claim_label.get(cid, cid), evidence_text, quantity, status_text, row_end))
    paper_lines.extend([r"\bottomrule", r"\end{tabular}"])
    _write_text(tables / "case_study_audit_summary.tex", "\n".join(paper_lines))

    hhl_rows = []
    for row in rows:
        if row["case_family"] != "HHL":
            continue
        task = row["task"]
        output_requirement = {
            "state_preparation": "quantum_state",
            "observable": "classical_scalar",
            "k_entry": "classical_vector_length_k",
            "full_vector": "full_classical_vector",
        }.get(task, task)
        hhl_rows.append({
            "output_requirement": output_requirement,
            "task": task,
            "quantum_object_or_cost": row.get("evidence_type", ""),
            "admissible_classical_baseline": row.get("minimizing_baseline", ""),
            "dominant_alignment_issue": row.get("dominant_fragility", ""),
            "evidence_type": row.get("ratio_evidence", ""),
            "conclusion_label": row.get("finite_status", ""),
        })
    write_csv(tables / "hhl_output_task_audit.csv", hhl_rows)

    hhl_task_label = {
        "state_preparation": r"prepare $|x\rangle$",
        "observable": r"estimate observable",
        "k_entry": r"recover $k$ entries",
        "full_vector": r"full vector",
    }
    output_label = {
        "quantum_state": r"quantum state",
        "classical_scalar": r"scalar",
        "classical_vector_length_k": r"$k$ entries",
        "full_classical_vector": r"$N$ entries",
    }
    hhl_status = {
        "no_admissible_classical_baseline": "undefined",
        "classical_cheaper_in_declared_scenario_at_max_N": "scenario only",
        "inconclusive_from_upper_bound_at_max_N": "inconclusive",
    }
    hhl_lines = [
        r"\begin{tabular}{llll}",
        r"\toprule",
        r"Task & Output & Evidence & Status \\",
        r"\midrule",
    ]
    row_end = r"\\"
    for row in hhl_rows:
        hhl_lines.append("{} & {} & {} & {} {}".format(
            hhl_task_label.get(row["task"], row["task"]),
            output_label.get(row["output_requirement"], row["output_requirement"]),
            evidence_label.get(row["evidence_type"], row["evidence_type"]),
            hhl_status.get(row["conclusion_label"], row["conclusion_label"]),
            row_end,
        ))
    hhl_lines.extend([r"\bottomrule", r"\end{tabular}"])
    _write_text(tables / "hhl_output_task_audit.tex", "\n".join(hhl_lines))


def _write_conditional_extrema(tables: Path, rows: list[dict]) -> None:
    extrema = []
    for row in rows:
        finite = [(dimension, float(row[dimension])) for dimension in FRAGILITY_DIMENSIONS if isinstance(row.get(dimension), float) and np.isfinite(row[dimension])]
        if not finite:
            continue
        max_dim, max_value = max(finite, key=lambda item: abs(item[1]))
        extrema.append({
            "claim_id": row["claim_id"],
            "dominant_dimension": max_dim,
            "dominant_fragility": max_value,
            "context": "largest_configured_problem_size",
        })
    write_csv(tables / "conditional_fragility_extrema.csv", extrema)


def _write_grover_finite_sweep(tables: Path, figures: Path, grover_report: dict, grover_curves: list[dict[str, str]]) -> None:
    summary = {row["scenario_id"]: row for row in grover_report["rows"]}
    configs = {row["scenario_id"]: row for row in grover_report["configurations"]}
    out = []
    for row in grover_curves:
        sid = row["scenario_id"]
        ratio = float(row["aligned_advantage"])
        out.append({
            "scenario_id": sid,
            "N": float(row["N"]),
            "K": configs[sid]["quantum"]["repetitions"],
            "quantum_cost": float(row["quantum_aligned_cost"]),
            "classical_cost": float(row["classical_aligned_cost"]),
            "aligned_advantage": ratio,
            "asymptotic_exponent_gap": summary[sid]["gamma_difference"],
            "finite_status": _finite_status(ratio, "exact"),
            "scaling_status": summary[sid]["asymptotic_status"],
        })
    write_csv(tables / "grover_finite_asymptotic_sweep.csv", out)

    apply_qma_style()
    fig, ax = plt.subplots(figsize=(7.6, 4.7))
    linestyles = ["-", "--", "-.", ":"]
    for idx, sid in enumerate(sorted(summary)):
        rows = [row for row in out if row["scenario_id"] == sid]
        color = QMA_ACCENT if "amortized" in sid or "asymmetric" in sid else QMA_INK
        ax.loglog([row["N"] for row in rows], [row["aligned_advantage"] for row in rows], label=sid.replace("_", " "), color=color, linestyle=linestyles[idx % len(linestyles)], linewidth=1.45)
    ax.axhline(1.0, color=QMA_INK, linewidth=0.9, linestyle="--", alpha=0.7)
    ax.set_xlabel("Problem size N")
    ax.set_ylabel("Aligned classical / quantum cost")
    ax.set_title("Grover finite-size and asymptotic survival")
    ax.legend(fontsize=7, frameon=False)
    ax.grid(True, which="both", color=QMA_MUTED, alpha=0.55)
    fig.tight_layout()
    fig.savefig(figures / "grover_finite_vs_asymptotic.pdf")
    fig.savefig(figures / "grover_finite_vs_asymptotic.png", dpi=220)
    plt.close(fig)


def _write_admissibility_rejections(tables: Path, reports: Path) -> None:
    # Generated from typed candidate pairs through assess_admissibility; no
    # manually curated rejection rows. The companion candidates table records
    # admitted pairs and conversion traces as well as rejected baselines.
    export_admissibility_candidate_tables(tables.parent)


def _write_scientific_summary(reports: Path, rows: list[dict]) -> None:
    payload = {"rows": []}
    for row in rows:
        payload["rows"].append({
            "claim_id": row["claim_id"],
            "task": row["task"],
            "policy": row["policy"],
            "quantum_model_id": row.get("claim_id", ""),
            "classical_baseline_set": row.get("minimizing_baseline", ""),
            "admissible_baselines": row.get("minimizing_baseline", ""),
            "rejected_baselines": "" if row["admissible"] else "no admissible baseline",
            "native_ratio": row.get("native_advantage", ""),
            "aligned_ratio": row.get("aligned_advantage", ""),
            "declared_raa": row.get("raa", ""),
            "L_Pi": row.get("L_Pi", ""),
            "U_Pi": row.get("U_Pi", ""),
            "claim_status": row.get("claim_status", ""),
            "certification_direction": row.get("certification_direction", ""),
            "finite_status": row.get("finite_status", ""),
            "scaling_status": row.get("scaling_status", ""),
            "dominant_fragility": row.get("dominant_fragility", ""),
            "shapley_top_dimension": "not_computed_this_pass",
            "evidence_type": row.get("evidence_type", ""),
            "domain_id": row.get("case_family", ""),
            "config_hash": "see run_manifest.json",
        })
    write_json(reports / "scientific_summary.json", payload)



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
    theorem_semantics = {
        "ratio_evidence": "undefined",
        "baseline_set_scope": BaselineSetScope.DECLARED_SUBSET.value,
        "problem_size_scope": ProblemSizeScope.ANALYTIC.value,
        "global_raa_relation": "not_a_numeric_ratio",
    }
    audit_rows.append({
        "claim_id": "recommendation:theorem_class_access",
        "case_family": "Recommendation",
        "task": "ambient_dimension_scaling",
        "policy": "matched_sample_query_access",
        "admissible": True,
        "evidence_type": "theorem_class",
        "representative_N": "",
        "native_advantage": "",
        "aligned_advantage": "",
        "raa": "",
        "survival_factor": "",
        "minimizing_baseline": "quantum_inspired_sample_query_class",
        "dominant_fragility": "access",
        "rho_dominant": "",
        "finite_status": "not_a_finite_numeric_ratio",
        "scaling_status": "no_increasing_ambient_dimension_separation_under_matched_sample_query",
        "claim_target": "scaling_exponent",
        **theorem_semantics,
    })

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

    _decorate_claim_rows(audit_rows)
    export_cost_model_domains(outputs_root)
    export_conversion_edges(outputs_root)
    export_lower_bound_registry(outputs_root)
    export_access_model_costs(outputs_root)
    _write_admissibility_rejections(tables, reports)
    _write_survival_audit(tables, figures, audit_rows)
    _write_evidence_interval_audit(tables, reports, audit_rows)
    _write_fragility_status(tables, fragility_rows)
    _write_case_tables(tables, audit_rows)
    _write_conditional_extrema(tables, fragility_rows)
    _write_grover_finite_sweep(tables, figures, grover_report, grover_curves)
    _write_scientific_summary(reports, audit_rows)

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
            "claim_status",
            "certification_direction",
            "global_raa_relation",
        ],
    )
    write_csv(tables / "fragility_matrix.csv", fragility_rows)
    _plot_fragility_heatmap(fragility_rows, figures / "global_fragility_heatmap.pdf")
    _plot_fragility_heatmap(fragility_rows, figures / "global_fragility_heatmap.png", dpi=220)
    _plot_fragility_heatmap(fragility_rows, figures / "alignment_fragility_atlas.pdf")
    _plot_fragility_heatmap(fragility_rows, figures / "alignment_fragility_atlas.png", dpi=220)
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
    apply_qma_style()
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
        "grover:black_box_shared": "Grover: black box",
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

    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.cm import ScalarMappable
    from matplotlib.patches import Patch, Rectangle

    cmap = LinearSegmentedColormap.from_list("qma_diverging", [QMA_ACCENT, "white", QMA_INK])
    norm = Normalize(vmin=-bound, vmax=bound)
    fig_height = max(5.0, 0.42 * len(labels) + 1.8)
    apply_qma_style()
    fig, axis = plt.subplots(figsize=(10.0, fig_height))

    status_count = {"finite": 0, "not_isolated": 0, "undefined_admissibility": 0, "missing_conversion": 0}
    for i, row in enumerate(rows):
        for j, dimension in enumerate(FRAGILITY_DIMENSIONS):
            value = matrix[i, j]
            if np.isfinite(value):
                face = cmap(norm(value))
                text = "0" if abs(value) < 1e-12 else f"{value:.2g}"
                status = "finite"
            else:
                if "state_output" in row["claim_id"]:
                    status = "undefined_admissibility"
                    face = QMA_NA
                    text = "undef"
                else:
                    status = "not_isolated"
                    face = "white"
                    text = "—"
            status_count[status] = status_count.get(status, 0) + 1
            axis.add_patch(Rectangle((j - 0.5, i - 0.5), 1.0, 1.0, facecolor=face, edgecolor=QMA_MUTED, linewidth=0.55, zorder=1))
            axis.text(j, i, text, ha="center", va="center", fontsize=6.7 if status == "finite" else 6.1, color=QMA_INK, alpha=0.9 if status == "finite" else 0.62, zorder=2)

    # Case-family separators: Grover / HHL / Recommendation.
    for boundary in (3.5, 7.5):
        axis.axhline(boundary, color=QMA_INK, linewidth=0.75, alpha=0.35, zorder=3)

    axis.set_xlim(-0.5, len(FRAGILITY_DIMENSIONS) - 0.5)
    axis.set_ylim(len(labels) - 0.5, -0.5)
    axis.set_xticks(range(len(FRAGILITY_DIMENSIONS)), [d.replace("_", " ") for d in FRAGILITY_DIMENSIONS], rotation=32, ha="right")
    axis.set_yticks(range(len(labels)), labels)
    axis.set_title("Alignment fragility atlas")
    axis.tick_params(length=0)
    for spine in axis.spines.values():
        spine.set_linewidth(0.8)

    colorbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axis, fraction=0.028, pad=0.025)
    colorbar.set_label(r"$\rho=\log(\Delta_Q)-\log(\Delta_C)$")

    legend_items = [
        Patch(facecolor="white", edgecolor=QMA_MUTED, label="not isolated"),
        Patch(facecolor=QMA_NA, edgecolor=QMA_MUTED, label="undefined"),
    ]
    axis.legend(handles=legend_items, loc="upper center", bbox_to_anchor=(0.50, -0.17), ncol=2, frameon=False, fontsize=7.4)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
