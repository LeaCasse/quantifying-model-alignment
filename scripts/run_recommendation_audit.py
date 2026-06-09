from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from qmaudit.admissibility import assess_admissibility
from qmaudit.alignment import MatchedAccessPolicy
from qmaudit.audit import (
    aligned_advantage,
    joint_penalty,
    robust_aligned_advantage,
    survival_factor,
    verify_advantage_factorization,
)
from qmaudit.cost_registry import build_default_cost_registry
from qmaudit.enums import AccessType, OutputType, ResourceType
from qmaudit.fragility import signed_log_penalty
from qmaudit.io import ensure_output_tree
from qmaudit.models import AccuracySpec, ComparisonModel, PreprocessingSpec
from qmaudit.reporting import write_csv, write_json

ROOT = Path(__file__).resolve().parents[1]
CITATIONS = ("kerenidis2017recommendation", "tang2019recommendation")


def recommendation_model(
    model_id: str,
    access: AccessType,
    cost_model_id: str,
    parameters: dict[str, float],
    *,
    reusable: bool = False,
) -> ComparisonModel:
    build_id = "recommendation_tree_build" if reusable else None
    return ComparisonModel(
        model_id=model_id,
        claim_id="quantum_recommendation_access_audit",
        task_id="sample_recommendation_from_low_rank_approximation",
        input_type="low_rank_preference_matrix",
        oracle_type="row_state_and_norm_access" if model_id.startswith("q_") else None,
        output_type=OutputType.SAMPLE,
        access_type=access,
        preprocessing=PreprocessingSpec(
            build_cost_id=build_id,
            reusable=reusable,
            amortization_count=int(parameters.get("repetitions", 1.0)),
        ),
        accuracy=AccuracySpec(
            epsilon=float(parameters["precision"]),
            delta=0.05,
        ),
        resource_types=(ResourceType.WALL_TIME,),
        cost_model_id=cost_model_id,
        assumptions=(
            "The preference matrix has a good low-rank approximation.",
            "The output is a sample rather than an explicit reconstruction of the full matrix.",
        ),
        citations=CITATIONS,
        parameters=parameters,
    )


def structured_parameters(cfg: dict, section: str, *, build: bool, repetitions: int) -> dict[str, float]:
    item = cfg[section]
    shared = cfg["shared_build"]
    return {
        "rank_coefficient": cfg["rank_coefficient"],
        "rank_exponent": cfg["rank_exponent"],
        "precision": cfg["precision"],
        "run_coefficient": item["run_coefficient"],
        "log_power": item["log_power"],
        "rank_power": item["rank_power"],
        "precision_power": item["precision_power"],
        "dimension_power": item["dimension_power"],
        "build_coefficient": shared["coefficient"] if build else 0.0,
        "build_exponent": shared["exponent"],
        "build_log_power": shared["log_power"],
        "repetitions": float(repetitions),
    }


def main() -> None:
    paths = ensure_output_tree(ROOT)
    cfg = json.loads((ROOT / "configs/recommendation.json").read_text(encoding="utf-8"))
    N = np.logspace(cfg["N_min_exp"], cfg["N_max_exp"], cfg["num_points"], base=2)
    registry = build_default_cost_registry()

    q_params = structured_parameters(cfg, "quantum", build=False, repetitions=1)
    sq_params = structured_parameters(cfg, "sample_query_classical", build=False, repetitions=1)
    explicit_params = {
        "precision": cfg["precision"],
        "coefficient": cfg["explicit_classical"]["coefficient"],
        "dimension_power": cfg["explicit_classical"]["dimension_power"],
    }

    q_model = recommendation_model(
        "q_structured_given",
        AccessType.QUANTUM_ORACLE,
        "recommendation_quantum_structured_proxy",
        q_params,
    )
    explicit_model = recommendation_model(
        "c_explicit_reference",
        AccessType.EXPLICIT,
        "recommendation_classical_explicit_proxy",
        explicit_params,
    )
    sq_model = recommendation_model(
        "c_sample_query_given",
        AccessType.SAMPLE_QUERY,
        "recommendation_classical_sq_proxy",
        sq_params,
    )

    q_eval = registry.evaluate(q_model, N)
    explicit_eval = registry.evaluate(explicit_model, N)
    sq_eval = registry.evaluate(sq_model, N)

    policy = MatchedAccessPolicy(AccessType.SAMPLE_QUERY)
    admissibility = assess_admissibility(q_model, sq_model, policy)
    if not admissibility.admissible:
        reasons = "; ".join(v.reason for v in admissibility.violations)
        raise RuntimeError(f"Matched-access recommendation comparison is inadmissible: {reasons}")

    native_reference = explicit_eval.values / q_eval.values
    matched_ratio = aligned_advantage(sq_eval.values, q_eval.values)
    raa, minimizing = robust_aligned_advantage(q_eval.values, [sq_eval.values])
    delta_q = joint_penalty(q_eval.values, q_eval.values)
    delta_c = joint_penalty(sq_eval.values, explicit_eval.values)
    survival = survival_factor(native_reference, matched_ratio)
    verify_advantage_factorization(native_reference, matched_ratio, delta_q, delta_c)
    rho_access = signed_log_penalty(delta_q, delta_c)

    # End-to-end sensitivity: the same tree-like construction cost is charged to both sides.
    one_shot_q = recommendation_model(
        "q_structured_one_shot",
        AccessType.QUANTUM_ORACLE,
        "recommendation_quantum_structured_proxy",
        structured_parameters(cfg, "quantum", build=True, repetitions=1),
        reusable=True,
    )
    one_shot_sq = recommendation_model(
        "c_sq_one_shot",
        AccessType.SAMPLE_QUERY,
        "recommendation_classical_sq_proxy",
        structured_parameters(cfg, "sample_query_classical", build=True, repetitions=1),
        reusable=True,
    )
    K = int(cfg["shared_build"]["amortized_repetitions"])
    amortized_q = recommendation_model(
        "q_structured_amortized",
        AccessType.QUANTUM_ORACLE,
        "recommendation_quantum_structured_proxy",
        structured_parameters(cfg, "quantum", build=True, repetitions=K),
        reusable=True,
    )
    amortized_sq = recommendation_model(
        "c_sq_amortized",
        AccessType.SAMPLE_QUERY,
        "recommendation_classical_sq_proxy",
        structured_parameters(cfg, "sample_query_classical", build=True, repetitions=K),
        reusable=True,
    )
    one_shot_ratio = registry.evaluate(one_shot_sq, N).values / registry.evaluate(one_shot_q, N).values
    amortized_ratio = registry.evaluate(amortized_sq, N).values / registry.evaluate(amortized_q, N).values

    rows = []
    for j, n in enumerate(N):
        rows.append({
            "N": float(n),
            "quantum_structured_cost": float(q_eval.values[j]),
            "classical_explicit_cost": float(explicit_eval.values[j]),
            "classical_sample_query_cost": float(sq_eval.values[j]),
            "native_misaligned_reference": float(native_reference[j]),
            "matched_access_ratio": float(matched_ratio[j]),
            "raa_matched_access": float(raa[j]),
            "survival_access": float(survival[j]),
            "rho_access": float(rho_access[j]),
            "one_shot_shared_build_ratio": float(one_shot_ratio[j]),
            "amortized_shared_build_ratio": float(amortized_ratio[j]),
            "minimizing_baseline": "recommendation_classical_sq_proxy",
        })

    summaries = [
        {
            "case": "recommendation_explicit_reference",
            "evidence_type": "stylized_proxy",
            "output_model": "sample",
            "policy": "native_access_mismatch_reference",
            "asymptotic_status": "dimension_separation_reference_only",
            "ratio_at_max_N": float(native_reference[-1]),
        },
        {
            "case": "recommendation_matched_sample_query",
            "evidence_type": "stylized_proxy",
            "output_model": "sample",
            "policy": "matched_access",
            "asymptotic_status": "no_exponential_dimension_separation",
            "ratio_at_max_N": float(matched_ratio[-1]),
        },
        {
            "case": "recommendation_shared_build_one_shot",
            "evidence_type": "stylized_proxy",
            "output_model": "sample",
            "policy": "end_to_end_shared_build",
            "asymptotic_status": "shared_build_dominates_toward_constant_ratio",
            "ratio_at_max_N": float(one_shot_ratio[-1]),
        },
    ]

    plt.figure(figsize=(7, 4.5))
    plt.loglog(N, native_reference, label="explicit-access reference")
    plt.loglog(N, matched_ratio, label="matched sample/query RAA")
    plt.axhline(1.0, color="black", linestyle="--", linewidth=0.9)
    plt.xlabel("Ambient matrix size proxy N = mn")
    plt.ylabel("Classical / quantum cost ratio")
    plt.legend()
    plt.tight_layout()
    plt.savefig(paths["figures"] / "recommendation_native_vs_aligned.pdf")
    plt.savefig(paths["figures"] / "recommendation_native_vs_aligned.png", dpi=220)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    plt.loglog(N, survival)
    plt.axhline(1.0, color="black", linestyle="--", linewidth=0.9)
    plt.xlabel("Ambient matrix size proxy N = mn")
    plt.ylabel("Access-alignment survival factor")
    plt.tight_layout()
    plt.savefig(paths["figures"] / "recommendation_survival_factor.pdf")
    plt.savefig(paths["figures"] / "recommendation_survival_factor.png", dpi=220)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    plt.semilogx(N, rho_access)
    plt.axhline(0.0, color="black", linewidth=0.8)
    plt.xlabel("Ambient matrix size proxy N = mn")
    plt.ylabel("Access fragility rho_access")
    plt.tight_layout()
    plt.savefig(paths["figures"] / "recommendation_fragility_profile.pdf")
    plt.savefig(paths["figures"] / "recommendation_fragility_profile.png", dpi=220)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    plt.semilogx(N, matched_ratio, label="access structure given")
    plt.semilogx(N, one_shot_ratio, label="shared build, K=1")
    plt.semilogx(N, amortized_ratio, label=f"shared build, K={K}")
    plt.axhline(1.0, color="black", linestyle="--", linewidth=0.9)
    plt.xlabel("Ambient matrix size proxy N = mn")
    plt.ylabel("Matched classical / quantum ratio")
    plt.legend()
    plt.tight_layout()
    plt.savefig(paths["figures"] / "recommendation_build_sensitivity.pdf")
    plt.savefig(paths["figures"] / "recommendation_build_sensitivity.png", dpi=220)
    plt.close()

    write_csv(paths["tables"] / "recommendation_audit.csv", summaries)
    write_csv(paths["tables"] / "recommendation_curves.csv", rows)
    write_json(paths["reports"] / "recommendation_audit.json", {
        "case": "quantum_recommendation_access_audit",
        "parameters": cfg,
        "matched_access_admissible": admissibility.admissible,
        "native_reference_warning": (
            "The explicit-access ratio is intentionally reported as a mismatched reference, not as an admissible RAA."
        ),
        "theorem_class_result": {
            "quantum_dimension_dependence": "polylog(mn) up to polynomial factors in rank and other parameters",
            "classical_sample_query_dimension_dependence": "polylog(mn) up to polynomial factors in rank, precision, and other parameters",
            "robust_conclusion": "No exponential separation in ambient matrix dimension under comparable sample/query access.",
            "numeric_ratio_status": "illustrative_parameter_scenario",
        },
        "validity_domain": {
            "precision": "0 < epsilon < 1",
            "rank": "1 <= r(N) <= N",
            "output": "sample from a low-rank approximation rather than full matrix reconstruction",
            "access": "declared structured quantum access and classical length-square/sample-query access",
        },
        "evidence_policy": (
            "The ambient-dimension classes are grounded in Kerenidis--Prakash and Tang. "
            "The configured rank and precision exponents remain an illustrative parameter scenario, not an exact theorem transcription."
        ),
        "summaries": summaries,
        "at_max_N": {
            "N": float(N[-1]),
            "native_reference": float(native_reference[-1]),
            "matched_raa": float(raa[-1]),
            "survival_access": float(survival[-1]),
            "rho_access": float(rho_access[-1]),
            "one_shot_shared_build_ratio": float(one_shot_ratio[-1]),
            "amortized_shared_build_ratio": float(amortized_ratio[-1]),
            "minimizing_baseline_index": int(minimizing[-1]),
        },
    })


if __name__ == "__main__":
    main()
