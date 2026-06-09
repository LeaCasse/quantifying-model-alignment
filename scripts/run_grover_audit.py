from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from qmaudit.audit import aligned_advantage, joint_penalty, native_advantage, survival_factor
from qmaudit.cost_registry import build_default_cost_registry
from qmaudit.costs import (
    GroverCostParameters,
    grover_amortization_threshold,
    grover_dominant_exponents,
    grover_native_query_costs,
)
from qmaudit.enums import AccessType, OutputType, ResourceType
from qmaudit.fragility import signed_log_penalty
from qmaudit.io import ensure_output_tree
from qmaudit.models import AccuracySpec, ComparisonModel, PreprocessingSpec
from qmaudit.reporting import write_csv, write_json

ROOT = Path(__file__).resolve().parents[1]


def _model(side: str, scenario: dict) -> ComparisonModel:
    params = scenario[side]
    return ComparisonModel(
        model_id=f"grover_{scenario['scenario_id']}_{side}",
        claim_id="grover_search",
        task_id="marked_item_search",
        input_type="predicate",
        oracle_type="phase_or_predicate_oracle",
        output_type=OutputType.CLASSICAL_INDEX,
        access_type=AccessType.BLACK_BOX,
        preprocessing=PreprocessingSpec(
            build_cost_id=("grover_oracle_build" if params["build_coefficient"] > 0 else None),
            reusable=params["build_coefficient"] > 0,
            amortization_count=int(params["repetitions"]),
        ),
        accuracy=AccuracySpec(epsilon=1e-12, delta=0.25),
        resource_types=(ResourceType.WALL_TIME, ResourceType.PREPROCESSING),
        cost_model_id="grover_search_cost",
        assumptions=(scenario["description"],),
        citations=("grover1996",),
        parameters=params,
    )


def _params(payload: dict) -> GroverCostParameters:
    return GroverCostParameters(**payload)


def _load_scenarios() -> list[dict]:
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((ROOT / "configs" / "grover").glob("*.json"))
    ]


def _phase_diagram(paths: dict[str, Path]) -> None:
    alpha_gap = np.linspace(-0.5, 1.0, 181)
    beta_gap = np.linspace(-0.5, 1.5, 201)
    alpha_grid, beta_grid = np.meshgrid(alpha_gap, beta_gap)
    gamma_c = 1.0  # alpha_C = beta_C = 0
    gamma_q = np.maximum(beta_grid, 0.5 + alpha_grid)
    gamma_difference = gamma_c - gamma_q

    fig, axis = plt.subplots(figsize=(7.0, 5.2))
    image = axis.contourf(alpha_grid, beta_grid, gamma_difference, levels=31)
    axis.contour(alpha_grid, beta_grid, gamma_difference, levels=[0.0], linewidths=1.5)
    axis.set_xlabel(r"Evaluation exponent gap $\alpha_Q-\alpha_C$")
    axis.set_ylabel(r"Build exponent gap $\beta_Q-\beta_C$")
    axis.set_title("Grover bilateral asymptotic phase diagram")
    figure_bar = fig.colorbar(image, ax=axis)
    figure_bar.set_label(r"$\Gamma=\gamma_C-\gamma_Q$")
    fig.tight_layout()
    fig.savefig(paths["figures"] / "grover_phase_diagram.pdf")
    fig.savefig(paths["figures"] / "grover_phase_diagram.png", dpi=220)
    plt.close(fig)

    rows = []
    for a, b, value in zip(alpha_grid.ravel(), beta_grid.ravel(), gamma_difference.ravel(), strict=True):
        rows.append({"alpha_gap": float(a), "beta_gap": float(b), "gamma_difference": float(value)})
    write_csv(paths["tables"] / "grover_phase_diagram.csv", rows)


def main() -> None:
    paths = ensure_output_tree(ROOT)
    scenarios = _load_scenarios()
    sizes = np.logspace(4, 20, num=200, base=2)
    q_native, c_native = grover_native_query_costs(sizes)
    native_ratio = native_advantage(c_native, q_native)
    registry = build_default_cost_registry()

    summary_rows: list[dict] = []
    curve_rows: list[dict] = []
    fragility_rows: list[dict] = []

    fig_adv, axis_adv = plt.subplots(figsize=(7.2, 4.8))
    fig_frag, axis_frag = plt.subplots(figsize=(7.2, 4.8))

    for scenario in scenarios:
        q_model = _model("quantum", scenario)
        c_model = _model("classical", scenario)
        q_eval = registry.evaluate(q_model, sizes)
        c_eval = registry.evaluate(c_model, sizes)
        aligned_ratio = aligned_advantage(c_eval.values, q_eval.values)
        delta_q = joint_penalty(q_eval.values, q_native)
        delta_c = joint_penalty(c_eval.values, c_native)
        survival = survival_factor(native_ratio, aligned_ratio)

        q_parameters = _params(scenario["quantum"])
        c_parameters = _params(scenario["classical"])
        q_oracle_only = GroverCostParameters(
            evaluation_coefficient=q_parameters.evaluation_coefficient,
            evaluation_exponent=q_parameters.evaluation_exponent,
            query_coefficient=q_parameters.query_coefficient,
            query_exponent=q_parameters.query_exponent,
            readout_cost=q_parameters.readout_cost,
        )
        c_oracle_only = GroverCostParameters(
            evaluation_coefficient=c_parameters.evaluation_coefficient,
            evaluation_exponent=c_parameters.evaluation_exponent,
            query_coefficient=c_parameters.query_coefficient,
            query_exponent=c_parameters.query_exponent,
            readout_cost=c_parameters.readout_cost,
        )
        q_oracle_model = replace(
            q_model,
            model_id=q_model.model_id + "_oracle",
            parameters=q_oracle_only.__dict__,
        )
        c_oracle_model = replace(
            c_model,
            model_id=c_model.model_id + "_oracle",
            parameters=c_oracle_only.__dict__,
        )
        q_oracle_cost = registry.evaluate(q_oracle_model, sizes).values
        c_oracle_cost = registry.evaluate(c_oracle_model, sizes).values

        delta_q_oracle = joint_penalty(q_oracle_cost, q_native)
        delta_c_oracle = joint_penalty(c_oracle_cost, c_native)
        rho_oracle = signed_log_penalty(delta_q_oracle, delta_c_oracle)
        delta_q_pre = joint_penalty(q_eval.values, q_oracle_cost)
        delta_c_pre = joint_penalty(c_eval.values, c_oracle_cost)
        rho_pre = signed_log_penalty(delta_q_pre, delta_c_pre)

        gamma_q, gamma_c = grover_dominant_exponents(
            q_parameters.build_exponent if q_parameters.build_coefficient > 0 else float("-inf"),
            q_parameters.evaluation_exponent,
            c_parameters.build_exponent if c_parameters.build_coefficient > 0 else float("-inf"),
            c_parameters.evaluation_exponent,
        )
        gamma_difference = gamma_c - gamma_q

        scenario_id = scenario["scenario_id"]
        axis_adv.loglog(sizes, aligned_ratio, label=scenario_id)
        axis_frag.plot(sizes, rho_oracle, label=f"{scenario_id}: oracle")
        axis_frag.plot(sizes, rho_pre, linestyle="--", label=f"{scenario_id}: preprocessing")

        summary_rows.append({
            "case": f"Grover {scenario_id}",
            "scenario_id": scenario_id,
            "evidence_type": q_eval.evidence_type.value,
            "output_model": "classical_index",
            "policy": "bilateral_end_to_end",
            "gamma_q": gamma_q,
            "gamma_c": gamma_c,
            "gamma_difference": gamma_difference,
            "asymptotic_status": (
                "quantum_advantage" if gamma_difference > 1e-12
                else "classical_advantage" if gamma_difference < -1e-12
                else "constant_ratio"
            ),
            "description": scenario["description"],
        })

        for i, n in enumerate(sizes):
            curve_rows.append({
                "scenario_id": scenario_id,
                "N": float(n),
                "quantum_native_cost": float(q_native[i]),
                "classical_native_cost": float(c_native[i]),
                "quantum_aligned_cost": float(q_eval.values[i]),
                "classical_aligned_cost": float(c_eval.values[i]),
                "native_advantage": float(native_ratio[i]),
                "aligned_advantage": float(aligned_ratio[i]),
                "quantum_penalty": float(delta_q[i]),
                "classical_penalty": float(delta_c[i]),
                "survival_factor": float(survival[i]),
            })
            fragility_rows.append({
                "scenario_id": scenario_id,
                "N": float(n),
                "rho_oracle": float(rho_oracle[i]),
                "rho_preprocessing": float(rho_pre[i]),
                "delta_q_oracle": float(delta_q_oracle[i]),
                "delta_c_oracle": float(delta_c_oracle[i]),
                "delta_q_preprocessing": float(delta_q_pre[i]),
                "delta_c_preprocessing": float(delta_c_pre[i]),
            })

    axis_adv.axhline(1.0, linewidth=1.0)
    axis_adv.set_xlabel("Problem size N")
    axis_adv.set_ylabel("Aligned classical cost / aligned quantum cost")
    axis_adv.set_title("Grover bilateral aligned advantage")
    axis_adv.legend(fontsize=8)
    axis_adv.grid(True, which="both", alpha=0.25)
    fig_adv.tight_layout()
    fig_adv.savefig(paths["figures"] / "grover_advantage_scenarios.pdf")
    fig_adv.savefig(paths["figures"] / "grover_advantage_scenarios.png", dpi=220)
    plt.close(fig_adv)

    axis_frag.axhline(0.0, linewidth=1.0)
    axis_frag.set_xscale("log", base=2)
    axis_frag.set_xlabel("Problem size N")
    axis_frag.set_ylabel("Signed log-penalty rho")
    axis_frag.set_title("Grover fragility by alignment dimension")
    axis_frag.legend(fontsize=7, ncol=2)
    axis_frag.grid(True, which="both", alpha=0.25)
    fig_frag.tight_layout()
    fig_frag.savefig(paths["figures"] / "grover_fragility_profile.pdf")
    fig_frag.savefig(paths["figures"] / "grover_fragility_profile.png", dpi=220)
    plt.close(fig_frag)

    amortized = next(item for item in scenarios if item["scenario_id"] == "asymmetric_oracle_build")
    threshold = grover_amortization_threshold(
        sizes,
        _params(amortized["quantum"]),
        _params(amortized["classical"]),
    )
    valid = np.isfinite(threshold)
    fig_k, axis_k = plt.subplots(figsize=(7.0, 4.6))
    axis_k.loglog(sizes[valid], threshold[valid])
    axis_k.set_xlabel("Problem size N")
    axis_k.set_ylabel("Minimum real-valued amortization count K*")
    axis_k.set_title("Grover threshold for amortizing quantum-specific construction")
    axis_k.grid(True, which="both", alpha=0.25)
    fig_k.tight_layout()
    fig_k.savefig(paths["figures"] / "grover_amortization_threshold.pdf")
    fig_k.savefig(paths["figures"] / "grover_amortization_threshold.png", dpi=220)
    plt.close(fig_k)
    write_csv(paths["tables"] / "grover_amortization_threshold.csv", [
        {"N": float(n), "K_star": (float(k) if np.isfinite(k) else "")}
        for n, k in zip(sizes, threshold, strict=True)
    ])

    _phase_diagram(paths)
    write_csv(paths["tables"] / "grover_audit.csv", summary_rows)
    write_csv(paths["tables"] / "grover_curves.csv", curve_rows)
    write_csv(paths["tables"] / "grover_fragility.csv", fragility_rows)
    write_json(paths["reports"] / "grover_audit.json", {
        "case": "grover_bilateral",
        "status": "implemented",
        "native_reference": "shared unit-cost black-box query model",
        "rows": summary_rows,
        "configurations": scenarios,
    })


if __name__ == "__main__":
    main()
