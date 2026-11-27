from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from .costs import (
    GroverCostParameters,
    HHLCostParameters,
    RecommendationCostParameters,
    conjugate_gradient_upper_bound,
    dense_direct_solver_proxy,
    grover_bilateral_cost,
    hhl_full_output_size_lower_bound,
    hhl_k_entry_recovery_proxy,
    hhl_observable_estimation_proxy,
    hhl_state_preparation_proxy,
    low_rank_sample_query_proxy,
    recommendation_explicit_access_cost,
    recommendation_structured_cost,
)
from .domains import validate_cost_domain
from .enums import EvidenceType
from .models import ComparisonModel


@dataclass(frozen=True)
class CostEvaluation:
    model_id: str
    cost_model_id: str
    values: np.ndarray
    evidence_type: EvidenceType
    expression: str
    assumptions: tuple[str, ...]
    citations: tuple[str, ...]
    parameters: Mapping[str, float]

    def __post_init__(self) -> None:
        values = np.asarray(self.values, dtype=float)
        if values.size == 0:
            raise ValueError("CostEvaluation values must not be empty.")
        if not np.all(np.isfinite(values)):
            raise ValueError("CostEvaluation values must be finite.")
        if np.any(values <= 0):
            raise ValueError("CostEvaluation values must be strictly positive.")
        object.__setattr__(self, "values", values)


CostEvaluator = Callable[[ComparisonModel, np.ndarray], CostEvaluation]


class CostRegistry:
    def __init__(self) -> None:
        self._evaluators: dict[str, CostEvaluator] = {}

    def register(self, cost_model_id: str, evaluator: CostEvaluator) -> None:
        if not cost_model_id.strip():
            raise ValueError("cost_model_id must not be empty.")
        if cost_model_id in self._evaluators:
            raise ValueError(f"Cost model '{cost_model_id}' is already registered.")
        self._evaluators[cost_model_id] = evaluator

    def evaluate(self, model: ComparisonModel, problem_sizes: np.ndarray) -> CostEvaluation:
        sizes = np.asarray(problem_sizes, dtype=float)
        if sizes.size == 0 or not np.all(np.isfinite(sizes)) or np.any(sizes <= 0):
            raise ValueError("problem_sizes must be finite and strictly positive.")
        validate_cost_domain(model)
        try:
            evaluator = self._evaluators[model.cost_model_id]
        except KeyError as error:
            raise KeyError(f"Unregistered cost model '{model.cost_model_id}'.") from error
        evaluation = evaluator(model, sizes)
        if evaluation.values.shape != sizes.shape:
            raise ValueError("Cost evaluator must preserve the problem-size array shape.")
        return evaluation

    @property
    def registered_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._evaluators))


def build_default_cost_registry() -> CostRegistry:
    registry = CostRegistry()

    def grover_native_quantum_query(model: ComparisonModel, sizes: np.ndarray) -> CostEvaluation:
        return CostEvaluation(
            model_id=model.model_id,
            cost_model_id=model.cost_model_id,
            values=np.sqrt(sizes),
            evidence_type=EvidenceType.EXACT,
            expression="sqrt(N)",
            assumptions=("Unit-cost phase-oracle query model.",),
            citations=model.citations,
            parameters=dict(model.parameters),
        )

    def grover_native_classical_query(model: ComparisonModel, sizes: np.ndarray) -> CostEvaluation:
        return CostEvaluation(
            model_id=model.model_id,
            cost_model_id=model.cost_model_id,
            values=sizes,
            evidence_type=EvidenceType.EXACT,
            expression="N",
            assumptions=("Worst-case unit-cost predicate-query model.",),
            citations=model.citations,
            parameters=dict(model.parameters),
        )

    def grover_search_cost(model: ComparisonModel, sizes: np.ndarray) -> CostEvaluation:
        parameters = GroverCostParameters(
            build_coefficient=model.parameter("build_coefficient", 0.0),
            build_exponent=model.parameter("build_exponent", 0.0),
            evaluation_coefficient=model.parameter("evaluation_coefficient", 1.0),
            evaluation_exponent=model.parameter("evaluation_exponent", 0.0),
            query_coefficient=model.parameter("query_coefficient", 1.0),
            query_exponent=model.parameter("query_exponent", 0.5),
            readout_cost=model.parameter("readout_cost", 0.0),
            repetitions=int(model.parameter("repetitions", 1.0)),
        )
        values = grover_bilateral_cost(sizes, parameters)
        expression = "B(N)/K + c*N^q*e*N^alpha + R"
        return CostEvaluation(
            model_id=model.model_id,
            cost_model_id=model.cost_model_id,
            values=values,
            evidence_type=EvidenceType.EXACT,
            expression=expression,
            assumptions=("Parameterized bilateral Grover accounting model.",),
            citations=model.citations,
            parameters={
                "build_coefficient": parameters.build_coefficient,
                "build_exponent": parameters.build_exponent,
                "evaluation_coefficient": parameters.evaluation_coefficient,
                "evaluation_exponent": parameters.evaluation_exponent,
                "query_coefficient": parameters.query_coefficient,
                "query_exponent": parameters.query_exponent,
                "readout_cost": parameters.readout_cost,
                "repetitions": float(parameters.repetitions),
            },
        )

    def _hhl_parameters(model: ComparisonModel) -> HHLCostParameters:
        return HHLCostParameters(
            sparsity_coefficient=model.parameter("sparsity_coefficient", 1.0),
            sparsity_exponent=model.parameter("sparsity_exponent", 0.0),
            kappa_coefficient=model.parameter("kappa_coefficient", 1.0),
            kappa_exponent=model.parameter("kappa_exponent", 0.0),
            state_precision=model.parameter("state_precision", model.accuracy.epsilon),
            output_precision=model.parameter("output_precision", model.accuracy.epsilon),
            failure_probability=model.parameter("failure_probability", model.accuracy.delta),
            entries_coefficient=model.parameter("entries_coefficient", 1.0),
            entries_exponent=model.parameter("entries_exponent", 0.0),
        )

    def _hhl_eval(model: ComparisonModel, sizes: np.ndarray, kind: str) -> CostEvaluation:
        params = _hhl_parameters(model)
        if kind == "state":
            values = hhl_state_preparation_proxy(sizes, params)
            evidence = EvidenceType.STYLIZED_PROXY
            expression = "log2(N)^2*s(N)^2*kappa(N)^2/epsilon_state"
            assumptions = ("Parameterized HHL-style state-preparation proxy.",)
        elif kind == "observable":
            values = hhl_observable_estimation_proxy(sizes, params)
            evidence = EvidenceType.STYLIZED_PROXY
            expression = "C_state_proxy*ceil(2*log(2/delta)/epsilon_out^2)"
            assumptions = (
                "The sampling multiplier is a Hoeffding upper bound for outcomes in [-1,1].",
                "The underlying state-preparation term remains a declared proxy, so the product is not a theorem-level upper bound.",
            )
        elif kind == "k_entry":
            values = hhl_k_entry_recovery_proxy(sizes, params)
            evidence = EvidenceType.STYLIZED_PROXY
            expression = "C_state*k(N)*ceil(2*log(2/delta)/epsilon_out^2)"
            assumptions = (
                "One bounded-estimation budget per requested entry; amplitude/sign recovery is abstracted.",
            )
        elif kind == "full":
            values = hhl_full_output_size_lower_bound(sizes, params)
            evidence = EvidenceType.LOWER_BOUND
            expression = "N"
            assumptions = (
                "Information-output lower bound for writing N explicit entries.",
                "State preparation and tomography are omitted, so the true quantum cost can be larger.",
            )
        elif kind == "dense":
            values = dense_direct_solver_proxy(sizes)
            evidence = EvidenceType.STYLIZED_PROXY
            expression = "N^3"
            assumptions = ("Dense direct-solver arithmetic proxy.",)
        elif kind == "cg":
            values = conjugate_gradient_upper_bound(sizes, params)
            evidence = EvidenceType.UPPER_BOUND
            expression = "s(N)*N*ceil(log(2/epsilon_out)/log((sqrt(kappa)+1)/(sqrt(kappa)-1)))"
            assumptions = (
                "Sparse symmetric positive-definite matrix.",
                "Relative A-norm error criterion and exact-arithmetic CG convergence estimate.",
                "One sparse matrix-vector product is accounted as s(N)*N operations.",
            )
        elif kind.startswith("sq"):
            multiplier = 1.0
            if kind == "sq_k":
                multiplier = params.entries_coefficient * np.power(sizes, params.entries_exponent)
            elif kind == "sq_full":
                multiplier = sizes
            values = low_rank_sample_query_proxy(
                sizes,
                params,
                rank_coefficient=model.parameter("rank_coefficient", 4.0),
                rank_exponent=model.parameter("rank_exponent", 0.0),
                output_multiplier=multiplier,
            )
            evidence = EvidenceType.STYLIZED_PROXY
            expression = "polylog(N)*poly(rank,kappa,1/epsilon)*output_multiplier"
            if kind == "sq_sample":
                assumptions = (
                    "Low-rank sample/query proxy for one sample from an approximate normalized solution.",
                    "This is a state-like classical interface, not a classical quantum-state output.",
                )
            else:
                assumptions = (
                    "Low-rank sample/query proxy; exact polynomial depends on the selected theorem.",
                )
        else:
            raise ValueError(kind)
        return CostEvaluation(
            model_id=model.model_id,
            cost_model_id=model.cost_model_id,
            values=values,
            evidence_type=evidence,
            expression=expression,
            assumptions=assumptions,
            citations=model.citations,
            parameters=dict(model.parameters),
        )

    def _recommendation_parameters(
        model: ComparisonModel,
    ) -> RecommendationCostParameters:
        return RecommendationCostParameters(
            rank_coefficient=model.parameter("rank_coefficient", 2.0),
            rank_exponent=model.parameter("rank_exponent", 0.0),
            precision=model.parameter("precision", model.accuracy.epsilon),
            precision_exponent=model.parameter(
                "precision_exponent", model.accuracy.epsilon_exponent
            ),
            kappa_coefficient=model.parameter("kappa_coefficient", 1.0),
            kappa_exponent=model.parameter("kappa_exponent", 0.0),
            norm_ratio_coefficient=model.parameter("norm_ratio_coefficient", 1.0),
            norm_ratio_exponent=model.parameter("norm_ratio_exponent", 0.0),
            run_coefficient=model.parameter("run_coefficient", 1.0),
            log_power=model.parameter("log_power", 2.0),
            rank_power=model.parameter("rank_power", 2.0),
            precision_power=model.parameter("precision_power", 1.0),
            kappa_power=model.parameter("kappa_power", 0.0),
            norm_ratio_power=model.parameter("norm_ratio_power", 0.0),
            dimension_power=model.parameter("dimension_power", 0.0),
            build_coefficient=model.parameter("build_coefficient", 0.0),
            build_exponent=model.parameter("build_exponent", 1.0),
            build_log_power=model.parameter("build_log_power", 1.0),
            repetitions=int(model.parameter("repetitions", 1.0)),
        )

    def recommendation_structured(model: ComparisonModel, sizes: np.ndarray) -> CostEvaluation:
        params = _recommendation_parameters(model)
        values = recommendation_structured_cost(sizes, params)
        return CostEvaluation(
            model_id=model.model_id,
            cost_model_id=model.cost_model_id,
            values=values,
            evidence_type=EvidenceType.STYLIZED_PROXY,
            expression=("B(N)/K + a*N^d*log2(N)^l*r(N)^p*epsilon^(-e)*kappa(N)^c*nu(N)^u"),
            assumptions=(
                "Theorem-class structured-access proxy; polynomial rank and precision exponents are declared parameters.",
                "The ambient-dimension dependence follows the polylogarithmic result class, not an exact theorem transcription.",
            ),
            citations=model.citations,
            parameters=dict(model.parameters),
        )

    def recommendation_explicit(model: ComparisonModel, sizes: np.ndarray) -> CostEvaluation:
        coefficient = model.parameter("coefficient", 1.0)
        exponent = model.parameter("dimension_power", 1.0)
        values = recommendation_explicit_access_cost(
            sizes, coefficient=coefficient, dimension_power=exponent
        )
        return CostEvaluation(
            model_id=model.model_id,
            cost_model_id=model.cost_model_id,
            values=values,
            evidence_type=EvidenceType.STYLIZED_PROXY,
            expression="a*N^d",
            assumptions=(
                "Explicit-access reference baseline used to expose the ambient-dimension separation before access matching.",
            ),
            citations=model.citations,
            parameters=dict(model.parameters),
        )

    def qru_empirical_precision(model: ComparisonModel, sizes: np.ndarray) -> CostEvaluation:
        coefficient = model.parameter("cost_coefficient", 1.0)
        exponent = model.parameter("precision_exponent", 1.0)
        additive = model.parameter("additive_calls", 0.0)
        values = coefficient * np.power(sizes, exponent) + additive
        return CostEvaluation(
            model_id=model.model_id,
            cost_model_id=model.cost_model_id,
            values=values,
            evidence_type=EvidenceType.EMPIRICAL,
            expression="a*(1/epsilon)^b + c",
            assumptions=(
                "Power-law interpolation is fitted only on the committed matched-call ablation domain.",
                "The fit is an empirical resource model, not an asymptotic query-complexity theorem.",
            ),
            citations=model.citations,
            parameters=dict(model.parameters),
        )

    registry.register("grover_native_quantum_query", grover_native_quantum_query)
    registry.register("grover_native_classical_query", grover_native_classical_query)
    registry.register("grover_search_cost", grover_search_cost)
    registry.register("hhl_state_proxy", lambda m, n: _hhl_eval(m, n, "state"))
    registry.register("hhl_state_proxy+full_output", lambda m, n: _hhl_eval(m, n, "full"))
    registry.register("hhl_observable_proxy", lambda m, n: _hhl_eval(m, n, "observable"))
    registry.register("hhl_k_entry_proxy", lambda m, n: _hhl_eval(m, n, "k_entry"))
    registry.register("hhl_full_output_size_lower_bound", lambda m, n: _hhl_eval(m, n, "full"))
    registry.register("dense_solver_proxy", lambda m, n: _hhl_eval(m, n, "dense"))
    registry.register("cg_sparse_spd_upper_bound", lambda m, n: _hhl_eval(m, n, "cg"))
    registry.register(
        "low_rank_sq_solution_sample_proxy", lambda m, n: _hhl_eval(m, n, "sq_sample")
    )
    registry.register("low_rank_sq_scalar_proxy", lambda m, n: _hhl_eval(m, n, "sq_scalar"))
    registry.register("low_rank_sq_k_entry_proxy", lambda m, n: _hhl_eval(m, n, "sq_k"))
    registry.register("low_rank_sq_full_proxy", lambda m, n: _hhl_eval(m, n, "sq_full"))
    registry.register("recommendation_quantum_structured_proxy", recommendation_structured)
    registry.register("recommendation_classical_sq_proxy", recommendation_structured)
    registry.register("recommendation_classical_explicit_proxy", recommendation_explicit)
    registry.register("qru_coherent_precision_empirical", qru_empirical_precision)
    registry.register("qru_measured_sampling_native", qru_empirical_precision)
    registry.register("qru_measured_reprepare_empirical", qru_empirical_precision)
    return registry
