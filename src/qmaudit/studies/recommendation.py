from __future__ import annotations

from typing import Any

import numpy as np

from ..admissibility import AdmissibilityReport
from ..alignment import ComposedAlignmentPolicy
from ..audit import (
    aligned_advantage,
    joint_penalty,
    robust_aligned_advantage,
    signed_log_penalty,
    survival_factor,
    verify_advantage_factorization,
)
from ..baselines import (
    BaselineQuery,
    BaselineRegistry,
    BaselineSearchResult,
    BaselineSpec,
    ClaimLineage,
    RepairPlan,
)
from ..configuration import ConfigRegistry
from ..conversions import ConversionEdge, make_conversion_edge
from ..cost_registry import CostEvaluation, CostRegistry
from ..enums import (
    AccessType,
    AlignmentDimension,
    BaselineSetScope,
    InputType,
    OracleType,
    OutputType,
    ProblemSizeScope,
    ProofLevel,
    RatioEvidence,
    ResourceComparisonMode,
    ResourceType,
)
from ..models import AccuracySpec, ComparisonModel, PreprocessingSpec
from ..parametrics import ParameterScaling, ParametricRatioScope
from ..project import ProjectPaths
from ..resources import ScalarizationPolicy
from ..scientific import CandidateAudit, ProofTuple, ScientificClaim, derive_global_proof
from .common import (
    StudyResult,
    as_tuple,
    assess_registered_candidate,
    baseline_search_result,
    candidate_audit,
    finite_status,
    ordered_contributions,
    scaling_status,
    source_hashes,
)

CITATIONS = ("kerenidis2017recommendation", "tang2019recommendation")


def _parameters(
    config: dict[str, Any],
    section: str,
    *,
    build: bool,
    repetitions: int,
) -> dict[str, float]:
    item = config[section]
    shared = config["shared_build"]
    return {
        "rank_coefficient": config["rank_coefficient"],
        "rank_exponent": config["rank_exponent"],
        "precision": config["precision"],
        "precision_exponent": config["precision_exponent"],
        "kappa_coefficient": config["kappa_coefficient"],
        "kappa_exponent": config["kappa_exponent"],
        "norm_ratio_coefficient": config["norm_ratio_coefficient"],
        "norm_ratio_exponent": config["norm_ratio_exponent"],
        "run_coefficient": item["run_coefficient"],
        "log_power": item["log_power"],
        "rank_power": item["rank_power"],
        "precision_power": item["precision_power"],
        "kappa_power": item["kappa_power"],
        "norm_ratio_power": item["norm_ratio_power"],
        "dimension_power": item["dimension_power"],
        "build_coefficient": shared["coefficient"] if build else 0.0,
        "build_exponent": shared["exponent"],
        "build_log_power": shared["log_power"],
        "repetitions": float(repetitions),
    }


def _accuracy(config: dict[str, Any]) -> AccuracySpec:
    return AccuracySpec(
        epsilon=float(config["precision"]),
        delta=0.05,
        epsilon_exponent=float(config["precision_exponent"]),
        metric="recommendation_sample_distribution_error",
        norm="total_variation",
        error_type="distributional",
        output_space="recommendation_item_distribution",
        normalization="probability_distribution",
        success_event="sample_quality_within_declared_precision",
    )


def _model(
    *,
    claim_id: str,
    model_id: str,
    input_type: InputType,
    access: AccessType,
    oracle: OracleType,
    cost_model_id: str,
    parameters: dict[str, float],
    accuracy: AccuracySpec,
) -> ComparisonModel:
    return ComparisonModel(
        model_id=model_id,
        claim_id=claim_id,
        task_id="sample_recommendation_from_low_rank_approximation",
        input_type=input_type,
        oracle_type=oracle,
        output_type=OutputType.SAMPLE,
        access_type=access,
        preprocessing=PreprocessingSpec(),
        accuracy=accuracy,
        resource_types=(ResourceType.ABSTRACT_COST,),
        cost_model_id=cost_model_id,
        assumptions=(
            "The preference matrix has a good low-rank approximation.",
            "The output is a sample, not a full reconstruction.",
        ),
        citations=CITATIONS,
        parameters=parameters,
    )


def _access_edges() -> tuple[ConversionEdge, ...]:
    return (
        make_conversion_edge(
            AlignmentDimension.INPUT,
            InputType.LOW_RANK_PREFERENCE_MATRIX.value,
            InputType.SAMPLE_QUERY_STRUCTURE.value,
        ),
        make_conversion_edge(
            AlignmentDimension.ACCESS,
            AccessType.QUANTUM_ORACLE.value,
            AccessType.SAMPLE_QUERY.value,
        ),
        make_conversion_edge(
            AlignmentDimension.ORACLE,
            OracleType.ROW_STATE_AND_NORM_ACCESS.value,
            OracleType.SAMPLE_QUERY_ORACLE.value,
        ),
    )


def _parameter_scope(config: dict[str, Any]) -> dict[str, Any]:
    quantum = config["quantum"]
    classical = config["sample_query_classical"]
    scope = ParametricRatioScope(
        dimension_variable="D",
        scalings=(
            ParameterScaling("D", 1.0, 1.0, "ambient_dimension"),
            ParameterScaling(
                "r",
                float(config["rank_coefficient"]),
                float(config["rank_exponent"]),
                "rank_of_declared_low_rank_approximation",
            ),
            ParameterScaling(
                "epsilon",
                float(config["precision"]),
                -float(config["precision_exponent"]),
                "total_variation_error_budget",
            ),
            ParameterScaling(
                "kappa",
                float(config["kappa_coefficient"]),
                float(config["kappa_exponent"]),
                "dimensionless_condition_number",
            ),
            ParameterScaling(
                "nu",
                float(config["norm_ratio_coefficient"]),
                float(config["norm_ratio_exponent"]),
                "dimensionless_frobenius_to_spectral_norm_ratio",
            ),
        ),
        quantum_cost_powers={
            "D": float(quantum["dimension_power"]),
            "r": float(quantum["rank_power"]),
            "epsilon": -float(quantum["precision_power"]),
            "kappa": float(quantum["kappa_power"]),
            "nu": float(quantum["norm_ratio_power"]),
        },
        classical_cost_powers={
            "D": float(classical["dimension_power"]),
            "r": float(classical["rank_power"]),
            "epsilon": -float(classical["precision_power"]),
            "kappa": float(classical["kappa_power"]),
            "nu": float(classical["norm_ratio_power"]),
        },
        quantum_log_power=float(quantum["log_power"]),
        classical_log_power=float(classical["log_power"]),
    )
    return scope.to_dict()


def _make_pair(
    config: dict[str, Any],
    claim_id: str,
    classical_spec: BaselineSpec,
    *,
    quantum_parameters: dict[str, float],
    classical_parameters: dict[str, float],
    quantum_build: PreprocessingSpec | None = None,
    classical_build: PreprocessingSpec | None = None,
) -> tuple[ComparisonModel, ComparisonModel, ComposedAlignmentPolicy]:
    accuracy = _accuracy(config)
    quantum = _model(
        claim_id=claim_id,
        model_id=f"{claim_id.replace(':', '_')}_quantum",
        input_type=InputType.LOW_RANK_PREFERENCE_MATRIX,
        access=AccessType.QUANTUM_ORACLE,
        oracle=OracleType.ROW_STATE_AND_NORM_ACCESS,
        cost_model_id="recommendation_quantum_structured_proxy",
        parameters=quantum_parameters,
        accuracy=accuracy,
    )
    classical = classical_spec.instantiate(
        claim_id=claim_id,
        task_id="sample_recommendation_from_low_rank_approximation",
        model_id=classical_spec.baseline_id,
        parameters=classical_parameters,
        accuracy=accuracy,
    )
    quantum_edges = list(_access_edges())
    classical_edges: list[ConversionEdge] = []
    if quantum_build is not None:
        quantum_edges.insert(
            0,
            make_conversion_edge(
                AlignmentDimension.PREPROCESSING,
                "none",
                "build",
                target_preprocessing=quantum_build,
                target_parameters=quantum_parameters,
            ),
        )
    if classical_build is not None:
        classical_edges.append(
            make_conversion_edge(
                AlignmentDimension.PREPROCESSING,
                "none",
                "build",
                target_preprocessing=classical_build,
                target_parameters=classical_parameters,
            )
        )
    return (
        quantum,
        classical,
        ComposedAlignmentPolicy(
            policy_id=f"{claim_id}:matched_sample_query",
            quantum_edges=tuple(quantum_edges),
            classical_edges=tuple(classical_edges),
        ),
    )


def _build_views(
    project: ProjectPaths,
    configs: ConfigRegistry,
    registry: CostRegistry,
    baseline_registry: BaselineRegistry,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    config = configs.get("recommendation.json", consumer="build_recommendation_study")
    sizes = np.logspace(config["N_min_exp"], config["N_max_exp"], config["num_points"], base=2)
    accuracy = _accuracy(config)
    quantum_parameters = _parameters(config, "quantum", build=False, repetitions=1)
    sample_query_parameters = _parameters(
        config,
        "sample_query_classical",
        build=False,
        repetitions=1,
    )
    explicit_parameters = {
        "precision": config["precision"],
        "precision_exponent": config["precision_exponent"],
        "coefficient": config["explicit_classical"]["coefficient"],
        "dimension_power": config["explicit_classical"]["dimension_power"],
    }
    quantum_model = _model(
        claim_id="recommendation:view",
        model_id="q_structured_given",
        input_type=InputType.LOW_RANK_PREFERENCE_MATRIX,
        access=AccessType.QUANTUM_ORACLE,
        oracle=OracleType.ROW_STATE_AND_NORM_ACCESS,
        cost_model_id="recommendation_quantum_structured_proxy",
        parameters=quantum_parameters,
        accuracy=accuracy,
    )
    explicit_spec = baseline_registry.get("recommendation_explicit_scan")
    sample_query_spec = baseline_registry.get("recommendation_sample_query")
    explicit_model = explicit_spec.instantiate(
        claim_id="recommendation:view",
        task_id="sample_recommendation_from_low_rank_approximation",
        model_id="c_explicit_reference",
        parameters=explicit_parameters,
        accuracy=accuracy,
    )
    sample_query_model = sample_query_spec.instantiate(
        claim_id="recommendation:view",
        task_id="sample_recommendation_from_low_rank_approximation",
        model_id="c_sample_query_given",
        parameters=sample_query_parameters,
        accuracy=accuracy,
    )
    quantum = registry.evaluate(quantum_model, sizes)
    explicit = registry.evaluate(explicit_model, sizes)
    sample_query = registry.evaluate(sample_query_model, sizes)

    native_reference = explicit.values / quantum.values
    matched_ratio = aligned_advantage(sample_query.values, quantum.values)
    raa, _ = robust_aligned_advantage(quantum.values, [sample_query.values])
    quantum_penalty = joint_penalty(quantum.values, quantum.values)
    classical_penalty = joint_penalty(sample_query.values, explicit.values)
    survival = survival_factor(native_reference, matched_ratio)
    verify_advantage_factorization(
        native_reference,
        matched_ratio,
        quantum_penalty,
        classical_penalty,
    )
    access_fragility = signed_log_penalty(quantum_penalty, classical_penalty)

    repetitions = int(config["shared_build"]["amortized_repetitions"])
    one_shot_quantum = _model(
        claim_id="recommendation:view",
        model_id="q_structured_one_shot",
        input_type=InputType.LOW_RANK_PREFERENCE_MATRIX,
        access=AccessType.QUANTUM_ORACLE,
        oracle=OracleType.ROW_STATE_AND_NORM_ACCESS,
        cost_model_id="recommendation_quantum_structured_proxy",
        parameters=_parameters(config, "quantum", build=True, repetitions=1),
        accuracy=accuracy,
    )
    one_shot_classical = sample_query_spec.instantiate(
        claim_id="recommendation:view",
        task_id="sample_recommendation_from_low_rank_approximation",
        model_id="c_sq_one_shot",
        parameters=_parameters(config, "sample_query_classical", build=True, repetitions=1),
        accuracy=accuracy,
    )
    amortized_quantum = _model(
        claim_id="recommendation:view",
        model_id="q_structured_amortized",
        input_type=InputType.LOW_RANK_PREFERENCE_MATRIX,
        access=AccessType.QUANTUM_ORACLE,
        oracle=OracleType.ROW_STATE_AND_NORM_ACCESS,
        cost_model_id="recommendation_quantum_structured_proxy",
        parameters=_parameters(config, "quantum", build=True, repetitions=repetitions),
        accuracy=accuracy,
    )
    amortized_classical = sample_query_spec.instantiate(
        claim_id="recommendation:view",
        task_id="sample_recommendation_from_low_rank_approximation",
        model_id="c_sq_amortized",
        parameters=_parameters(
            config,
            "sample_query_classical",
            build=True,
            repetitions=repetitions,
        ),
        accuracy=accuracy,
    )
    one_shot_quantum_values = registry.evaluate(one_shot_quantum, sizes).values
    one_shot_classical_values = registry.evaluate(one_shot_classical, sizes).values
    amortized_quantum_values = registry.evaluate(amortized_quantum, sizes).values
    amortized_classical_values = registry.evaluate(amortized_classical, sizes).values
    one_shot_ratio = one_shot_classical_values / one_shot_quantum_values
    amortized_ratio = amortized_classical_values / amortized_quantum_values

    one_shot_quantum_penalty = joint_penalty(one_shot_quantum_values, quantum.values)
    one_shot_classical_penalty = joint_penalty(one_shot_classical_values, sample_query.values)
    one_shot_fragility = signed_log_penalty(
        one_shot_quantum_penalty,
        one_shot_classical_penalty,
    )
    verify_advantage_factorization(
        matched_ratio,
        one_shot_ratio,
        one_shot_quantum_penalty,
        one_shot_classical_penalty,
    )
    amortized_quantum_penalty = joint_penalty(amortized_quantum_values, quantum.values)
    amortized_classical_penalty = joint_penalty(
        amortized_classical_values,
        sample_query.values,
    )
    amortized_fragility = signed_log_penalty(
        amortized_quantum_penalty,
        amortized_classical_penalty,
    )
    verify_advantage_factorization(
        matched_ratio,
        amortized_ratio,
        amortized_quantum_penalty,
        amortized_classical_penalty,
    )
    one_shot_survival = survival_factor(native_reference, one_shot_ratio)
    amortized_survival = survival_factor(native_reference, amortized_ratio)

    curves = [
        {
            "N": float(size),
            "quantum_structured_cost": float(quantum.values[index]),
            "classical_explicit_cost": float(explicit.values[index]),
            "classical_sample_query_cost": float(sample_query.values[index]),
            "native_misaligned_reference": float(native_reference[index]),
            "matched_access_ratio": float(matched_ratio[index]),
            "raa_matched_access": float(raa[index]),
            "survival_access": float(survival[index]),
            "rho_access": float(access_fragility[index]),
            "one_shot_shared_build_ratio": float(one_shot_ratio[index]),
            "amortized_shared_build_ratio": float(amortized_ratio[index]),
            "rho_preprocessing_one_shot": float(one_shot_fragility[index]),
            "rho_preprocessing_amortized": float(amortized_fragility[index]),
            "survival_one_shot_total": float(one_shot_survival[index]),
            "survival_amortized_total": float(amortized_survival[index]),
            "minimizing_baseline": "recommendation_classical_sq_proxy",
        }
        for index, size in enumerate(sizes)
    ]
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
            "policy": "matched_access_then_shared_build",
            "asymptotic_status": "shared_build_dominates_toward_constant_ratio",
            "ratio_at_max_N": float(one_shot_ratio[-1]),
        },
        {
            "case": "recommendation_shared_build_amortized",
            "evidence_type": "stylized_proxy",
            "output_model": "sample",
            "policy": "matched_access_then_amortized_shared_build",
            "asymptotic_status": "amortization_partially_restores_matched_access_ratio",
            "ratio_at_max_N": float(amortized_ratio[-1]),
        },
    ]
    prefix = project.case("recommendation").relative_to(project.root).as_posix()
    return {
        f"{prefix}/summary.csv": summaries,
        f"{prefix}/curves.csv": curves,
    }, config


def _build_claims(
    project: ProjectPaths,
    config: dict[str, Any],
    registry: CostRegistry,
    baseline_registry: BaselineRegistry,
    scalarization: ScalarizationPolicy,
    views: dict[str, list[dict[str, Any]]],
) -> list[ScientificClaim]:
    prefix = project.case("recommendation").relative_to(project.root).as_posix()
    rows = views[f"{prefix}/curves.csv"]
    sizes = np.asarray([float(row["N"]) for row in rows])
    quantum_given = _parameters(config, "quantum", build=False, repetitions=1)
    classical_given = _parameters(
        config,
        "sample_query_classical",
        build=False,
        repetitions=1,
    )
    explicit_parameters = {
        "precision": float(config["precision"]),
        "precision_exponent": float(config["precision_exponent"]),
        "coefficient": float(config["explicit_classical"]["coefficient"]),
        "dimension_power": float(config["explicit_classical"]["dimension_power"]),
    }
    parameter_scope = _parameter_scope(config)
    sample_query_spec = baseline_registry.get("recommendation_sample_query")
    explicit_spec = baseline_registry.get("recommendation_explicit_scan")
    claims: list[ScientificClaim] = []

    def search_candidates(
        *,
        claim_id: str,
        query_task: str,
        quantum_model: ComparisonModel,
        sample_query_model: ComparisonModel,
        policy: ComposedAlignmentPolicy,
        source_claim_id: str | None,
        access_contract: str,
    ) -> tuple[
        list[CandidateAudit],
        AdmissibilityReport,
        CostEvaluation | None,
        BaselineSearchResult,
    ]:
        query = BaselineQuery(case_family="Recommendation", task=query_task)
        specs = baseline_registry.discover(query)
        if {spec.baseline_id for spec in specs} != {
            "recommendation_explicit_scan",
            "recommendation_sample_query",
        }:
            raise RuntimeError(
                "Recommendation query must retrieve explicit and sample/query baselines."
            )
        sample_report = assess_registered_candidate(
            spec=sample_query_spec,
            query=query,
            quantum=quantum_model,
            classical=sample_query_model,
            policy=policy,
            registry=registry,
            problem_sizes=sizes,
            require_executed_trace=True,
        )
        sample_candidate, quantum_evaluation, _classical_evaluation = candidate_audit(
            sample_query_spec.baseline_id,
            sample_query_model,
            sample_report,
            registry=registry,
            sizes=sizes,
        )
        explicit_model = explicit_spec.instantiate(
            claim_id=claim_id,
            task_id="sample_recommendation_from_low_rank_approximation",
            model_id=explicit_spec.baseline_id,
            parameters=explicit_parameters,
            accuracy=_accuracy(config),
        )
        explicit_policy = ComposedAlignmentPolicy(
            policy_id=f"{claim_id}:test_explicit_against_aligned_quantum",
            quantum_edges=policy.quantum_edges,
            classical_edges=(),
        )
        explicit_report = assess_registered_candidate(
            spec=explicit_spec,
            query=query,
            quantum=quantum_model,
            classical=explicit_model,
            policy=explicit_policy,
            registry=registry,
            problem_sizes=sizes,
            require_executed_trace=True,
        )
        explicit_candidate, _, _ = candidate_audit(
            explicit_spec.baseline_id,
            explicit_model,
            explicit_report,
            registry=registry,
            sizes=sizes,
        )
        candidates_by_id = {
            explicit_candidate.candidate_id: explicit_candidate,
            sample_candidate.candidate_id: sample_candidate,
        }
        candidates = [candidates_by_id[spec.baseline_id] for spec in specs]
        repair = RepairPlan(
            repair_id=f"{claim_id}:sample_query_alignment",
            candidate_id=sample_query_spec.baseline_id,
            source_claim_id=source_claim_id,
            derived_claim_id=claim_id,
            quantum_conversions=tuple(edge.conversion_id for edge in policy.quantum_edges),
            classical_conversions=tuple(edge.conversion_id for edge in policy.classical_edges),
            utility_target="recommendation_item_distribution",
            utility_preserving=True,
            executed=sample_report.admissible,
            access_contract=access_contract,
        )
        search = baseline_search_result(
            baseline_registry=baseline_registry,
            query=query,
            candidates=candidates,
            repairs=(repair,),
            coverage_status="declared_registry_subset",
            completeness_basis=(
                "The query retrieves the explicit-access reference and the registered "
                "sample/query dequantized baseline; completeness is relative to this registry."
            ),
        )
        return candidates, sample_report, quantum_evaluation, search

    theorem_id = "recommendation:theorem_class_access"
    q_theorem, c_theorem, theorem_policy = _make_pair(
        config,
        theorem_id,
        sample_query_spec,
        quantum_parameters=quantum_given,
        classical_parameters=classical_given,
    )
    theorem_candidates, theorem_report, theorem_quantum, theorem_search = search_candidates(
        claim_id=theorem_id,
        query_task="ambient_dimension_scaling",
        quantum_model=q_theorem,
        sample_query_model=c_theorem,
        policy=theorem_policy,
        source_claim_id=None,
        access_contract="supplied_sample_query_structure",
    )
    if theorem_quantum is None:
        raise RuntimeError("The matched-access theorem candidate must be admissible.")
    qualitative = ProofTuple(
        None,
        None,
        None,
        RatioEvidence.UNDEFINED,
        ProofLevel.QUALITATIVE_THEOREM,
        "ambient_dimension_scaling",
        "qualitative_theorem_under_declared_parameter_scope",
    )
    claims.append(
        ScientificClaim(
            claim_id=theorem_id,
            case_family="Recommendation",
            task="ambient_dimension_scaling",
            scientific_question=(
                "Does an increasing ambient-dimension separation remain after matching "
                "sample/query access under the declared parameter scalings?"
            ),
            quantum_model=q_theorem,
            classical_candidates=tuple(theorem_candidates),
            baseline_set_scope=BaselineSetScope.DECLARED_SUBSET,
            problem_size_scope=ProblemSizeScope.ANALYTIC,
            policy_id=theorem_policy.policy_id,
            parameter_scope=parameter_scope,
            finite_evidence=qualitative,
            global_evidence=ProofTuple.undefined(
                target="scaling_exponent",
                relation="qualitative_dimension_scaling_only",
            ),
            finite_status="not_a_finite_numeric_ratio",
            asymptotic_status=(
                "no_increasing_ambient_dimension_separation_under_declared_parameter_scope"
                if parameter_scope["effective_dimension_exponent"] == 0
                and parameter_scope["dimension_only_claim_valid"]
                else "scope_recomputed_from_rank_precision_conditioning_or_norm_growth"
            ),
            representative_N=None,
            minimizing_baseline=None,
            quantum_cost=None,
            raa_series=None,
            native_advantage_series=None,
            survival_series=None,
            problem_sizes=as_tuple(sizes),
            diagnostics={
                "ordered_path_contributions": ordered_contributions(theorem_report, -1),
                "isolated_fragility": {},
            },
            resource_mode=ResourceComparisonMode.SCALARIZED,
            scalarization_policy=scalarization,
            assumptions=(
                "The parameter scope explicitly includes rank, precision, condition number and a dimensionless norm ratio.",
                "Zero powers record absence from the current declared proxy rather than silently omitting a dependency.",
                "The numeric configured costs remain proxies and do not prove the theorem-class statement.",
            ),
            domains=("D > 1", "low-rank approximation", "matched sample/query access"),
            citations=CITATIONS,
            source_hashes=source_hashes(
                project,
                ("configs/recommendation.json", "configs/baselines.json"),
                "src/qmaudit/studies/recommendation.py",
                extra_paths=("src/qmaudit/parametrics.py",),
            ),
            permitted_conclusions=(
                "dimension-only statement only when each varying dependency cancels in the ratio or is fixed",
                "automatic scope recomputation when rank, precision, conditioning or norm ratio varies",
                "explicit-access reference is rejected under the matched-access contract",
            ),
            baseline_search=theorem_search,
            lineage=ClaimLineage(
                source_claim_id=None,
                derivation_type="access_contract_repair",
                utility_target="recommendation_item_distribution",
                quantum_transform=tuple(
                    edge.conversion_id for edge in theorem_policy.quantum_edges
                ),
                classical_transform=tuple(
                    edge.conversion_id for edge in theorem_policy.classical_edges
                ),
                preserves_original_claim=False,
            ),
            theorem_class=True,
        )
    )

    scenarios = (
        (
            "recommendation:matched_sample_query",
            "raa_matched_access",
            "survival_access",
            None,
        ),
        (
            "recommendation:shared_build_one_shot",
            "one_shot_shared_build_ratio",
            "survival_one_shot_total",
            1,
        ),
        (
            "recommendation:shared_build_amortized",
            "amortized_shared_build_ratio",
            "survival_amortized_total",
            int(config["shared_build"]["amortized_repetitions"]),
        ),
    )
    for claim_id, ratio_field, survival_field, repetitions in scenarios:
        if repetitions is None:
            quantum_parameters = quantum_given
            classical_parameters = classical_given
            quantum_build = classical_build = None
            access_contract = "supplied_sample_query_structure"
        else:
            quantum_parameters = _parameters(
                config,
                "quantum",
                build=True,
                repetitions=repetitions,
            )
            classical_parameters = _parameters(
                config,
                "sample_query_classical",
                build=True,
                repetitions=repetitions,
            )
            quantum_build = PreprocessingSpec(
                build_cost_id="recommendation_tree_build",
                memory_cost_id="recommendation_tree_memory",
                reusable=True,
                amortization_count=repetitions,
            )
            classical_build = PreprocessingSpec(
                build_cost_id="recommendation_tree_build",
                memory_cost_id="recommendation_tree_memory",
                reusable=True,
                amortization_count=repetitions,
            )
            access_contract = "constructed_sample_query_structure"
        quantum_model, classical_model, policy = _make_pair(
            config,
            claim_id,
            sample_query_spec,
            quantum_parameters=quantum_parameters,
            classical_parameters=classical_parameters,
            quantum_build=quantum_build,
            classical_build=classical_build,
        )
        candidates, report, quantum_evaluation, search = search_candidates(
            claim_id=claim_id,
            query_task="recommendation_sample",
            quantum_model=quantum_model,
            sample_query_model=classical_model,
            policy=policy,
            source_claim_id=None,
            access_contract=access_contract,
        )
        if quantum_evaluation is None:
            raise RuntimeError(f"Recommendation candidate unexpectedly rejected: {claim_id}")
        ratios = np.asarray([float(row[ratio_field]) for row in rows])
        survival = np.asarray([float(row[survival_field]) for row in rows])
        native = np.asarray([float(row["native_misaligned_reference"]) for row in rows])
        finite = ProofTuple.stylized(
            float(ratios[-1]),
            target="finite_declared_scenario_ratio",
            relation="declared_scenario_only",
        )
        global_proof = derive_global_proof(finite, BaselineSetScope.DECLARED_SUBSET)
        rho_access = float(rows[-1]["rho_access"])
        rho_preprocessing = (
            0.0
            if repetitions is None
            else float(
                rows[-1][
                    "rho_preprocessing_one_shot"
                    if repetitions == 1
                    else "rho_preprocessing_amortized"
                ]
            )
        )
        dominant = "access" if abs(rho_access) >= abs(rho_preprocessing) else "preprocessing"
        claims.append(
            ScientificClaim(
                claim_id=claim_id,
                case_family="Recommendation",
                task="recommendation_sample",
                scientific_question=(
                    "What ratio remains after executable matched-access and declared build accounting?"
                ),
                quantum_model=quantum_model,
                classical_candidates=tuple(candidates),
                baseline_set_scope=BaselineSetScope.DECLARED_SUBSET,
                problem_size_scope=ProblemSizeScope.FINITE_GRID,
                policy_id=policy.policy_id,
                parameter_scope=parameter_scope,
                finite_evidence=finite,
                global_evidence=global_proof,
                finite_status=finite_status(
                    float(ratios[-1]),
                    RatioEvidence.STYLIZED_ESTIMATE,
                ),
                asymptotic_status=scaling_status(ratios, sizes),
                representative_N=float(sizes[-1]),
                minimizing_baseline=sample_query_spec.baseline_id,
                quantum_cost=as_tuple(quantum_evaluation.values),
                raa_series=as_tuple(ratios),
                native_advantage_series=as_tuple(native),
                survival_series=as_tuple(survival),
                problem_sizes=as_tuple(sizes),
                diagnostics={
                    "isolated_fragility": {
                        "access": rho_access,
                        "preprocessing": (rho_preprocessing if repetitions is not None else None),
                        "interpretation": "secondary_one_factor_diagnostic",
                    },
                    "dominant_isolated_dimension": dominant,
                    "dominant_isolated_rho": max(
                        (rho_access, rho_preprocessing),
                        key=abs,
                    ),
                    "ordered_path_contributions": ordered_contributions(report, -1),
                },
                resource_mode=ResourceComparisonMode.SCALARIZED,
                scalarization_policy=scalarization,
                assumptions=(
                    "Configured numeric ratios are stylized estimates, not theorem-level guarantees.",
                    "Construction and memory are explicit exactly when the sample/query structure is not supplied.",
                    "Rank, precision, condition number and norm-ratio dependencies are locked in the parameter scope.",
                ),
                domains=("D > 1", "low-rank approximation", "matched sample/query access"),
                citations=CITATIONS,
                source_hashes=source_hashes(
                    project,
                    ("configs/recommendation.json", "configs/baselines.json"),
                    "src/qmaudit/studies/recommendation.py",
                    extra_paths=("src/qmaudit/parametrics.py",),
                ),
                permitted_conclusions=(
                    "declared scenario only",
                    "dimension dependence qualified by all declared parameter scalings",
                    "explicit-access reference is rejected rather than silently compared",
                ),
                baseline_search=search,
                lineage=ClaimLineage(
                    source_claim_id=None,
                    derivation_type="access_contract_repair",
                    utility_target="recommendation_item_distribution",
                    quantum_transform=tuple(edge.conversion_id for edge in policy.quantum_edges),
                    classical_transform=tuple(
                        edge.conversion_id for edge in policy.classical_edges
                    ),
                    preserves_original_claim=False,
                ),
            )
        )
    return claims


def build_recommendation_study(
    project: ProjectPaths,
    configs: ConfigRegistry,
    registry: CostRegistry,
    baseline_registry: BaselineRegistry,
    scalarization: ScalarizationPolicy,
) -> StudyResult:
    views, config = _build_views(project, configs, registry, baseline_registry)
    claims = _build_claims(project, config, registry, baseline_registry, scalarization, views)
    return StudyResult(tuple(claims), views)
