from __future__ import annotations

from .models import ComparisonModel


def validate_cost_domain(model: ComparisonModel) -> None:
    cid = model.cost_model_id
    if cid == "grover_search_cost":
        if (
            model.parameter("build_coefficient", 0.0) < 0
            or model.parameter("evaluation_coefficient", 1.0) <= 0
        ):
            raise ValueError(
                "Grover domain: build coefficient must be non-negative and evaluation coefficient positive."
            )
        if (
            model.parameter("query_coefficient", 1.0) <= 0
            or model.parameter("repetitions", 1.0) < 1
        ):
            raise ValueError(
                "Grover domain: query coefficient positive and repetitions >= 1 required."
            )
        return
    if cid.startswith("hhl_") or cid in {
        "dense_solver_proxy",
        "cg_sparse_spd_upper_bound",
        "low_rank_sq_scalar_proxy",
        "low_rank_sq_k_entry_proxy",
        "low_rank_sq_full_proxy",
    }:
        if model.parameter("sparsity_coefficient", 1.0) <= 0:
            raise ValueError("HHL domain: sparsity coefficient must be positive.")
        if model.parameter("kappa_coefficient", 1.0) < 1.0:
            raise ValueError("HHL domain: kappa coefficient must be >= 1.")
        if (
            model.parameter("state_precision", model.accuracy.epsilon) <= 0
            or model.parameter("output_precision", model.accuracy.epsilon) <= 0
        ):
            raise ValueError("HHL domain: precisions must be positive.")
        if not 0 < model.parameter("failure_probability", model.accuracy.delta) < 1:
            raise ValueError("HHL domain: failure probability must lie in (0,1).")
        return
    if cid.startswith("recommendation_"):
        if (
            model.parameter("rank_coefficient", 1.0) <= 0
            or model.parameter("precision", model.accuracy.epsilon) <= 0
        ):
            raise ValueError(
                "Recommendation domain: rank coefficient and precision must be positive."
            )
        if model.parameter("precision", model.accuracy.epsilon) >= 1:
            raise ValueError("Recommendation domain: precision epsilon must be < 1.")
        if model.parameter("kappa_coefficient", 1.0) < 1:
            raise ValueError("Recommendation domain: kappa coefficient must be >= 1.")
        if model.parameter("norm_ratio_coefficient", 1.0) < 1:
            raise ValueError("Recommendation domain: norm ratio coefficient must be >= 1.")
        return
    if cid.startswith("qru_"):
        if model.parameter("cost_coefficient", 1.0) <= 0:
            raise ValueError("QRU empirical domain: cost coefficient must be positive.")
        if model.parameter("precision_exponent", 1.0) <= 0:
            raise ValueError("QRU empirical domain: precision exponent must be positive.")
        if model.parameter("additive_calls", 0.0) < 0:
            raise ValueError("QRU empirical domain: additive calls must be non-negative.")
        return
