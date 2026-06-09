from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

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
CITATIONS = ("hhl2009", "childs2017linear", "chia2018linear")


def model(model_id: str, task_id: str, output: OutputType, cost_id: str, p: dict[str, float], *, classical: bool) -> ComparisonModel:
    return ComparisonModel(
        model_id=model_id,
        claim_id="hhl_task_aligned_audit",
        task_id=task_id,
        input_type="sparse_spd_linear_system",
        oracle_type=None if classical else "sparse_matrix_oracle",
        output_type=output,
        access_type=AccessType.RANDOM_ACCESS,
        preprocessing=PreprocessingSpec(),
        accuracy=AccuracySpec(epsilon=p["output_precision"], delta=p["failure_probability"]),
        resource_types=(ResourceType.WALL_TIME,),
        cost_model_id=cost_id,
        assumptions=("Sparse symmetric positive-definite regime for CG comparison.",),
        citations=CITATIONS,
        parameters=p,
    )


def main() -> None:
    paths = ensure_output_tree(ROOT)
    cfg = json.loads((ROOT / "configs/hhl.json").read_text(encoding="utf-8"))
    N = np.logspace(cfg["N_min_exp"], cfg["N_max_exp"], cfg["num_points"], base=2)
    registry = build_default_cost_registry()

    base = {
        "state_precision": cfg["state_precision"],
        "output_precision": cfg["output_precision"],
        "failure_probability": cfg["failure_probability"],
        "sparsity_coefficient": cfg["sparsity_coefficient"],
        "sparsity_exponent": cfg["sparsity_exponent"],
        "kappa_coefficient": 1.0,
        "kappa_exponent": cfg["default_kappa_exponent"],
        "entries_coefficient": cfg["entries_coefficient"],
        "entries_exponent": cfg["entries_exponent"],
        "rank_coefficient": cfg["rank_coefficient"],
        "rank_exponent": cfg["rank_exponent"]
    }

    state = registry.evaluate(model("q_state", "prepare_solution_state", OutputType.QUANTUM_STATE, "hhl_state_proxy", base, classical=False), N)
    tasks = {
        "observable": (OutputType.CLASSICAL_SCALAR, "hhl_observable_proxy", ["cg_sparse_spd_upper_bound", "low_rank_sq_scalar_proxy"]),
        "k_entry": (OutputType.CLASSICAL_VECTOR, "hhl_k_entry_proxy", ["cg_sparse_spd_upper_bound", "low_rank_sq_k_entry_proxy"]),
        "full_vector": (OutputType.CLASSICAL_VECTOR, "hhl_full_output_size_lower_bound", ["dense_solver_proxy", "cg_sparse_spd_upper_bound", "low_rank_sq_full_proxy"]),
    }

    rows = []
    fragility = {}
    raa_curves = {}
    minimizing = {}
    summaries = []
    for task, (output, q_cost_id, baseline_ids) in tasks.items():
        q_eval = registry.evaluate(model(f"q_{task}", task, output, q_cost_id, base, classical=False), N)
        c_evals = [registry.evaluate(model(f"c_{task}_{cid}", task, output, cid, base, classical=True), N) for cid in baseline_ids]
        raa, idx = robust_aligned_advantage(q_eval.values, [c.values for c in c_evals])
        delta_q = joint_penalty(q_eval.values, state.values)
        delta_c = np.ones_like(delta_q)
        rho = signed_log_penalty(delta_q, delta_c)
        native_reference = np.min(np.stack([c.values for c in c_evals]), axis=0) / state.values
        aligned_reference = aligned_advantage(np.min(np.stack([c.values for c in c_evals]), axis=0), q_eval.values)
        surv = survival_factor(native_reference, aligned_reference)
        verify_advantage_factorization(native_reference, aligned_reference, delta_q, delta_c)

        fragility[task] = rho
        raa_curves[task] = raa
        minimizing[task] = idx
        summaries.append({
            "task": task,
            "quantum_evidence": q_eval.evidence_type.value,
            "baseline_ids": ";".join(baseline_ids),
            "minimizing_baseline_at_max_N": baseline_ids[int(idx[-1])],
            "raa_at_max_N": float(raa[-1]),
            "rho_output_at_max_N": float(rho[-1]),
            "survival_at_max_N": float(surv[-1]),
        })
        for j, n in enumerate(N):
            rows.append({
                "task": task,
                "N": float(n),
                "quantum_cost": float(q_eval.values[j]),
                "raa": float(raa[j]),
                "minimizing_baseline": baseline_ids[int(idx[j])],
                "output_penalty": float(delta_q[j]),
                "survival_factor": float(surv[j]),
                "rho_output": float(rho[j]),
            })

    # Output-size lower bound relative to the declared state-preparation proxy.
    plt.figure(figsize=(7, 4.5))
    for eta in cfg["kappa_regimes"]:
        p = dict(base); p["kappa_exponent"] = eta
        qs = registry.evaluate(model(f"q_state_eta_{eta}", "state", OutputType.QUANTUM_STATE, "hhl_state_proxy", p, classical=False), N).values
        qf_lower = registry.evaluate(model(f"q_full_eta_{eta}", "full", OutputType.CLASSICAL_VECTOR, "hhl_full_output_size_lower_bound", p, classical=False), N).values
        plt.loglog(N, qf_lower / qs, label=f"N / C_state_proxy, kappa(N)=N^{eta:g}")
    plt.axhline(1.0, color="black", linewidth=0.8)
    plt.xlabel("System dimension N")
    plt.ylabel("Output-size lower bound / state proxy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(paths["figures"] / "hhl_output_size_lower_bound_vs_state_proxy.pdf")
    plt.savefig(paths["figures"] / "hhl_output_size_lower_bound_vs_state_proxy.png", dpi=220)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    for task, curve in raa_curves.items():
        plt.loglog(N, curve, label=task.replace("_", " "))
    plt.axhline(1.0, color="black", linestyle="--", linewidth=0.9)
    plt.xlabel("System dimension N")
    plt.ylabel("Task-specific RAA")
    plt.legend()
    plt.tight_layout()
    plt.savefig(paths["figures"] / "hhl_task_specific_raa.pdf")
    plt.savefig(paths["figures"] / "hhl_task_specific_raa.png", dpi=220)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    for task, curve in fragility.items():
        plt.semilogx(N, curve, label=task.replace("_", " "))
    plt.axhline(0.0, color="black", linewidth=0.8)
    plt.xlabel("System dimension N")
    plt.ylabel("Output fragility rho_output")
    plt.legend()
    plt.tight_layout()
    plt.savefig(paths["figures"] / "hhl_fragility_profile.pdf")
    plt.savefig(paths["figures"] / "hhl_fragility_profile.png", dpi=220)
    plt.close()

    write_csv(paths["tables"] / "hhl_audit.csv", summaries)
    write_csv(paths["tables"] / "hhl_curves.csv", rows)
    write_json(paths["reports"] / "hhl_audit.json", {
        "case": "hhl_task_aligned_audit",
        "parameters": base,
        "state_output_note": "No classical baseline is declared admissible for exact quantum-state output.",
        "validity_domain": {
            "hhl_parameter_curves": "1 <= s(N) <= N, kappa(N) >= 1, and 1 <= k(N) <= N",
            "conjugate_gradient": "sparse symmetric positive-definite matrix; relative A-norm error; exact-arithmetic convergence estimate",
            "full_output_lower_bound": "N explicit output entries; state preparation and tomography excluded",
        },
        "summaries": summaries,
        "evidence_policy": (
            "The observable and k-entry quantum costs remain stylized because they multiply a proxy state-preparation cost. "
            "The full-output quantum quantity is now the rigorous output-size lower bound N only. "
            "CG uses a sufficient exact-arithmetic A-norm convergence iteration bound in the sparse SPD domain."
        ),
    })


if __name__ == "__main__":
    main()
