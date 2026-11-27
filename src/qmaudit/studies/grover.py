from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from ..alignment import ComposedAlignmentPolicy
from ..audit import (
    aligned_advantage,
    joint_penalty,
    native_advantage,
    signed_log_penalty,
    survival_factor,
)
from ..baselines import BaselineQuery, BaselineRegistry, ClaimLineage, RepairPlan
from ..configuration import ConfigRegistry
from ..conversions import make_conversion_edge
from ..cost_registry import CostRegistry
from ..costs import (
    GroverCostParameters,
    grover_advantage_crossings,
    grover_amortization_threshold,
    grover_dominant_exponents,
    grover_exponent_regime,
    grover_native_query_costs,
)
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
from ..project import ProjectPaths
from ..resources import ScalarizationPolicy
from ..scientific import ProofTuple, ScientificClaim, derive_global_proof
from .common import (
    StudyResult,
    as_tuple,
    assess_registered_candidate,
    baseline_search_result,
    candidate_audit,
    finite_status,
    last_by,
    ordered_contributions,
    source_hashes,
)

REGIME_LABELS = {
    "classical_advantage": "classical advantage",
    "coefficient_dependent": "equal exponents; coefficients decide",
    "attenuated_quantum_advantage": "attenuated polynomial quantum advantage",
    "grover_quadratic_preserved": "Grover quadratic separation preserved",
    "super_grover_end_to_end_gap": "end-to-end gap above Grover; requires asymmetry",
}


def _view_model(side: str, scenario: dict[str, Any]) -> ComparisonModel:
    params = scenario[side]
    return ComparisonModel(
        model_id=f"grover_{scenario['scenario_id']}_{side}",
        claim_id="grover_search",
        task_id="marked_item_search",
        input_type=InputType.PREDICATE,
        oracle_type=OracleType.PHASE_OR_PREDICATE_ORACLE,
        output_type=OutputType.CLASSICAL_INDEX,
        access_type=AccessType.BLACK_BOX,
        preprocessing=PreprocessingSpec(
            build_cost_id=("grover_oracle_build" if params["build_coefficient"] > 0 else None),
            reusable=params["build_coefficient"] > 0,
            amortization_count=int(params["repetitions"]),
        ),
        accuracy=AccuracySpec(epsilon=1e-12, delta=0.25),
        resource_types=(ResourceType.ABSTRACT_COST, ResourceType.PREPROCESSING),
        cost_model_id="grover_search_cost",
        assumptions=(scenario["description"],),
        citations=("grover1996fast", "zalka1999groverOptimal"),
        parameters=params,
    )


def _params(payload: dict[str, Any]) -> GroverCostParameters:
    return GroverCostParameters(**payload)


def _phase_diagram_rows(summary_by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = [
        {
            "record_type": "regime",
            "record_id": "classical_advantage",
            "gamma_q": "",
            "gamma_c": "",
            "gamma_difference": "",
            "lower_gamma_difference": "-inf",
            "upper_gamma_difference": 0.0,
            "regime": "classical_advantage",
            "interpretation": "classical asymptotic advantage",
        },
        {
            "record_type": "boundary",
            "record_id": "equal_exponents",
            "gamma_q": "",
            "gamma_c": "",
            "gamma_difference": 0.0,
            "lower_gamma_difference": 0.0,
            "upper_gamma_difference": 0.0,
            "regime": "coefficient_dependent",
            "interpretation": "equal exponents; coefficients and finite size decide",
        },
        {
            "record_type": "regime",
            "record_id": "attenuated_quantum_advantage",
            "gamma_q": "",
            "gamma_c": "",
            "gamma_difference": "",
            "lower_gamma_difference": 0.0,
            "upper_gamma_difference": 0.5,
            "regime": "attenuated_quantum_advantage",
            "interpretation": "polynomial quantum advantage below the native Grover gap",
        },
        {
            "record_type": "boundary",
            "record_id": "grover_quadratic_preserved",
            "gamma_q": "",
            "gamma_c": "",
            "gamma_difference": 0.5,
            "lower_gamma_difference": 0.5,
            "upper_gamma_difference": 0.5,
            "regime": "grover_quadratic_preserved",
            "interpretation": "native square-root Grover separation preserved",
        },
        {
            "record_type": "regime",
            "record_id": "super_grover_end_to_end_gap",
            "gamma_q": "",
            "gamma_c": "",
            "gamma_difference": "",
            "lower_gamma_difference": 0.5,
            "upper_gamma_difference": "inf",
            "regime": "super_grover_end_to_end_gap",
            "interpretation": "gap exceeds Grover and therefore requires an explicit asymmetry",
        },
    ]
    rows.extend(
        {
            "record_type": "scenario",
            "record_id": scenario_id,
            "gamma_q": row["gamma_q"],
            "gamma_c": row["gamma_c"],
            "gamma_difference": row["gamma_difference"],
            "lower_gamma_difference": "",
            "upper_gamma_difference": "",
            "regime": row["asymptotic_regime"],
            "interpretation": row["description"],
        }
        for scenario_id, row in sorted(summary_by_id.items())
    )
    return rows


def _simple_finite_status(ratio: float) -> str:
    if ratio > 1.0 + 1e-12:
        return "quantum_cheaper"
    if ratio < 1.0 - 1e-12:
        return "classical_cheaper"
    return "equal_cost"


def _numeric_example_rows(
    scenarios_by_id: dict[str, dict[str, Any]],
    summary_by_id: dict[str, dict[str, Any]],
    registry: CostRegistry,
    *,
    reference_log2_n: float,
    preimage_log2_n: float,
) -> list[dict[str, Any]]:
    specifications = (
        (
            "preimage_search_40bit",
            "black_box_shared",
            2.0**preimage_log2_n,
            "stylized truncated 40-bit preimage search",
        ),
        (
            "compiled_predicate_one_shot",
            "asymmetric_oracle_build",
            2.0**reference_log2_n,
            "stylized one-shot compiled-predicate search",
        ),
        (
            "compiled_predicate_amortized",
            "amortized_oracle_build",
            2.0**reference_log2_n,
            "same build amortized over 256 searches",
        ),
    )
    rows: list[dict[str, Any]] = []
    for example_id, scenario_id, size, application in specifications:
        scenario = scenarios_by_id[scenario_id]
        quantum = float(registry.evaluate(_view_model("quantum", scenario), [size]).values[0])
        classical = float(registry.evaluate(_view_model("classical", scenario), [size]).values[0])
        ratio = classical / quantum
        summary = summary_by_id[scenario_id]
        rows.append(
            {
                "example_id": example_id,
                "scenario_id": scenario_id,
                "application": application,
                "N": size,
                "log2_N": float(np.log2(size)),
                "repetitions_K": scenario["quantum"]["repetitions"],
                "gamma_q": summary["gamma_q"],
                "gamma_c": summary["gamma_c"],
                "gamma_difference": summary["gamma_difference"],
                "asymptotic_regime": summary["asymptotic_regime"],
                "quantum_cost": quantum,
                "classical_cost": classical,
                "classical_over_quantum": ratio,
                "finite_status": _simple_finite_status(ratio),
                "cost_scope": "normalized oracle-query model; reversible-oracle and fault-tolerance costs excluded",
            }
        )
    return rows


def _build_views(
    project: ProjectPaths,
    configs: ConfigRegistry,
    registry: CostRegistry,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    grid = configs.get("grover.json", consumer="build_grover_study")
    scenarios = [
        configs.get(
            path.relative_to(project.root).as_posix(),
            consumer="build_grover_study",
        )
        for path in sorted((project.configs / "grover").glob("*.json"))
    ]
    scenarios_by_id = {scenario["scenario_id"]: scenario for scenario in scenarios}
    audit_log2_min = float(grid["audit_log2_min"])
    audit_log2_max = float(grid["audit_log2_max"])
    audit_sizes = np.logspace(
        audit_log2_min,
        audit_log2_max,
        num=int(grid["audit_points"]),
        base=2,
    )
    figure_sizes = np.logspace(
        audit_log2_min,
        float(grid["figure_log2_max"]),
        num=int(grid["figure_points"]),
        base=2,
    )
    q_native, c_native = grover_native_query_costs(audit_sizes)
    native_ratio = native_advantage(c_native, q_native)

    summary_rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []
    fragility_rows: list[dict[str, Any]] = []
    finite_sweep_rows: list[dict[str, Any]] = []

    for scenario in scenarios:
        q_model = _view_model("quantum", scenario)
        c_model = _view_model("classical", scenario)
        q_eval = registry.evaluate(q_model, audit_sizes)
        c_eval = registry.evaluate(c_model, audit_sizes)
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
        q_oracle_cost = registry.evaluate(
            replace(
                q_model,
                model_id=q_model.model_id + "_oracle",
                parameters=q_oracle_only.__dict__,
            ),
            audit_sizes,
        ).values
        c_oracle_cost = registry.evaluate(
            replace(
                c_model,
                model_id=c_model.model_id + "_oracle",
                parameters=c_oracle_only.__dict__,
            ),
            audit_sizes,
        ).values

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
        asymptotic_regime = grover_exponent_regime(gamma_q, gamma_c)
        crossings = grover_advantage_crossings(
            q_parameters,
            c_parameters,
            log2_min=audit_log2_min,
            log2_max=48.0,
        )
        crossover_n = float(crossings[-1]) if crossings.size else None

        scenario_id = scenario["scenario_id"]
        q_figure = registry.evaluate(q_model, figure_sizes).values
        c_figure = registry.evaluate(c_model, figure_sizes).values
        figure_ratio = aligned_advantage(c_figure, q_figure)
        finite_sweep_rows.extend(
            {
                "scenario_id": scenario_id,
                "N": float(n),
                "log2_N": float(np.log2(n)),
                "K": q_parameters.repetitions,
                "quantum_cost": float(q_figure[index]),
                "classical_cost": float(c_figure[index]),
                "aligned_advantage": float(figure_ratio[index]),
                "asymptotic_exponent_gap": gamma_difference,
                "asymptotic_regime": asymptotic_regime,
                "finite_status": _simple_finite_status(float(figure_ratio[index])),
            }
            for index, n in enumerate(figure_sizes)
        )

        summary_rows.append(
            {
                "case": f"Grover {scenario_id}",
                "scenario_id": scenario_id,
                "evidence_type": q_eval.evidence_type.value,
                "output_model": "classical_index",
                "policy": "bilateral_end_to_end",
                "gamma_q": gamma_q,
                "gamma_c": gamma_c,
                "gamma_difference": gamma_difference,
                "asymptotic_regime": asymptotic_regime,
                "asymptotic_regime_label": REGIME_LABELS[asymptotic_regime],
                "asymptotic_status": (
                    "quantum_advantage"
                    if gamma_difference > 1e-12
                    else "classical_advantage"
                    if gamma_difference < -1e-12
                    else "constant_ratio"
                ),
                "largest_finite_crossover_N": crossover_n,
                "description": scenario["description"],
            }
        )

        for index, n in enumerate(audit_sizes):
            curve_rows.append(
                {
                    "scenario_id": scenario_id,
                    "N": float(n),
                    "log2_N": float(np.log2(n)),
                    "K": q_parameters.repetitions,
                    "quantum_native_cost": float(q_native[index]),
                    "classical_native_cost": float(c_native[index]),
                    "quantum_aligned_cost": float(q_eval.values[index]),
                    "classical_aligned_cost": float(c_eval.values[index]),
                    "native_advantage": float(native_ratio[index]),
                    "aligned_advantage": float(aligned_ratio[index]),
                    "quantum_penalty": float(delta_q[index]),
                    "classical_penalty": float(delta_c[index]),
                    "survival_factor": float(survival[index]),
                    "asymptotic_exponent_gap": gamma_difference,
                    "asymptotic_regime": asymptotic_regime,
                    "finite_status": _simple_finite_status(float(aligned_ratio[index])),
                }
            )
            fragility_rows.append(
                {
                    "scenario_id": scenario_id,
                    "N": float(n),
                    "rho_oracle": float(rho_oracle[index]),
                    "rho_preprocessing": float(rho_pre[index]),
                    "delta_q_oracle": float(delta_q_oracle[index]),
                    "delta_c_oracle": float(delta_c_oracle[index]),
                    "delta_q_preprocessing": float(delta_q_pre[index]),
                    "delta_c_preprocessing": float(delta_c_pre[index]),
                }
            )

    summary_by_id = {row["scenario_id"]: row for row in summary_rows}
    numeric_examples = _numeric_example_rows(
        scenarios_by_id,
        summary_by_id,
        registry,
        reference_log2_n=audit_log2_max,
        preimage_log2_n=float(grid["preimage_example_log2_N"]),
    )
    crossover = summary_by_id["amortized_oracle_build"]["largest_finite_crossover_N"]
    if crossover is None:
        raise RuntimeError("Expected a finite crossover for the amortized Grover build scenario.")
    one_shot = scenarios_by_id["asymmetric_oracle_build"]
    threshold = grover_amortization_threshold(
        audit_sizes,
        _params(one_shot["quantum"]),
        _params(one_shot["classical"]),
    )
    prefix = project.case("grover").relative_to(project.root).as_posix()
    views = {
        f"{prefix}/numeric_examples.csv": numeric_examples,
        f"{prefix}/amortization_threshold.csv": [
            {"N": float(n), "K_star": float(k) if np.isfinite(k) else ""}
            for n, k in zip(audit_sizes, threshold, strict=True)
        ],
        f"{prefix}/phase_diagram.csv": _phase_diagram_rows(summary_by_id),
        f"{prefix}/summary.csv": summary_rows,
        f"{prefix}/curves.csv": curve_rows,
        f"{prefix}/finite_sweep.csv": finite_sweep_rows,
        f"{prefix}/fragility.csv": fragility_rows,
    }
    return views, scenarios


def _claim_model(
    *,
    claim_id: str,
    side: str,
    parameters: dict[str, float],
) -> ComparisonModel:
    quantum = side == "quantum"
    return ComparisonModel(
        model_id=f"{claim_id.replace(':', '_')}_{side}_native",
        claim_id=claim_id,
        task_id="marked_item_search",
        input_type=InputType.PREDICATE,
        oracle_type=OracleType.BOOLEAN_PREDICATE,
        output_type=OutputType.CLASSICAL_INDEX,
        access_type=AccessType.BLACK_BOX,
        preprocessing=PreprocessingSpec(),
        accuracy=AccuracySpec(
            epsilon=1e-12,
            delta=0.25,
            metric="marked_index_success",
            norm="probability",
            error_type="absolute",
            output_space="marked_index",
            normalization="unit_success_threshold",
            success_event="return_a_marked_index",
        ),
        resource_types=(ResourceType.QUERY,),
        cost_model_id=(
            "grover_native_quantum_query" if quantum else "grover_native_classical_query"
        ),
        assumptions=("Shared Boolean predicate defines the search problem.",),
        citations=("grover1996fast", "zalka1999groverOptimal"),
        parameters=parameters,
    )


def _alignment_policy(claim_id: str) -> ComposedAlignmentPolicy:
    return ComposedAlignmentPolicy(
        policy_id=f"{claim_id}:boolean_reversible_phase_then_e2e",
        quantum_edges=(
            make_conversion_edge(
                AlignmentDimension.ORACLE,
                OracleType.BOOLEAN_PREDICATE.value,
                OracleType.REVERSIBLE_PREDICATE.value,
            ),
            make_conversion_edge(
                AlignmentDimension.ORACLE,
                OracleType.REVERSIBLE_PREDICATE.value,
                OracleType.PHASE_ORACLE.value,
            ),
            make_conversion_edge(
                AlignmentDimension.ORACLE,
                OracleType.PHASE_ORACLE.value,
                OracleType.PHASE_OR_PREDICATE_ORACLE.value,
            ),
            make_conversion_edge(
                AlignmentDimension.RESOURCES,
                "native_query",
                "end_to_end_resource",
                target_resource_types=(ResourceType.ABSTRACT_COST, ResourceType.PREPROCESSING),
                target_cost_model_id="grover_search_cost",
            ),
        ),
        classical_edges=(
            make_conversion_edge(
                AlignmentDimension.ORACLE,
                OracleType.BOOLEAN_PREDICATE.value,
                OracleType.PHASE_OR_PREDICATE_ORACLE.value,
            ),
            make_conversion_edge(
                AlignmentDimension.RESOURCES,
                "native_query",
                "end_to_end_resource",
                target_resource_types=(ResourceType.ABSTRACT_COST, ResourceType.PREPROCESSING),
                target_cost_model_id="grover_search_cost",
            ),
        ),
    )


def _build_claims(
    project: ProjectPaths,
    configs: ConfigRegistry,
    registry: CostRegistry,
    baseline_registry: BaselineRegistry,
    scalarization: ScalarizationPolicy,
    views: dict[str, list[dict[str, Any]]],
) -> list[ScientificClaim]:
    prefix = project.case("grover").relative_to(project.root).as_posix()
    curves = views[f"{prefix}/curves.csv"]
    summaries = {row["scenario_id"]: row for row in views[f"{prefix}/summary.csv"]}
    fragility = last_by(views[f"{prefix}/fragility.csv"], "scenario_id")
    claims: list[ScientificClaim] = []
    for path in sorted((project.configs / "grover").glob("*.json")):
        relative = path.relative_to(project.root).as_posix()
        scenario = configs.get(relative, consumer="build_grover_study")
        scenario_id = scenario["scenario_id"]
        claim_id = f"grover:{scenario_id}"
        rows = [row for row in curves if row["scenario_id"] == scenario_id]
        sizes = np.asarray([float(row["N"]) for row in rows])
        q_model = _claim_model(
            claim_id=claim_id,
            side="quantum",
            parameters=scenario["quantum"],
        )
        query = BaselineQuery(case_family="Grover", task="marked_item_search")
        baseline_specs = baseline_registry.discover(query)
        if [spec.baseline_id for spec in baseline_specs] != ["linear_scan"]:
            raise RuntimeError("Grover registry must return exactly the linear-scan baseline.")
        c_model = baseline_specs[0].instantiate(
            claim_id=claim_id,
            task_id="marked_item_search",
            parameters=scenario["classical"],
            accuracy=q_model.accuracy,
            model_id="linear_scan",
        )
        policy = _alignment_policy(claim_id)
        report = assess_registered_candidate(
            spec=baseline_specs[0],
            query=query,
            quantum=q_model,
            classical=c_model,
            policy=policy,
            registry=registry,
            problem_sizes=sizes,
            require_executed_trace=True,
        )
        candidate, q_eval, _ = candidate_audit(
            baseline_specs[0].baseline_id,
            c_model,
            report,
            registry=registry,
            sizes=sizes,
        )
        if q_eval is None:
            raise RuntimeError(f"Grover candidate unexpectedly rejected: {claim_id}")
        ratios = np.asarray([float(row["aligned_advantage"]) for row in rows])
        native = np.asarray([float(row["native_advantage"]) for row in rows])
        survival = np.asarray([float(row["survival_factor"]) for row in rows])
        finite = ProofTuple.exact(
            float(ratios[-1]),
            target="finite_declared_set_ratio",
            relation="exact_on_declared_model",
            proof_level=ProofLevel.MODEL_EXACT,
        )
        scope = (
            BaselineSetScope.COMPLETE_UNDER_DECLARED_MODEL
            if scenario_id == "black_box_shared"
            else BaselineSetScope.DECLARED_SUBSET
        )
        global_proof = derive_global_proof(finite, scope)
        repair = RepairPlan(
            repair_id=f"{claim_id}:oracle_and_resource_alignment",
            candidate_id="linear_scan",
            source_claim_id=None,
            derived_claim_id=claim_id,
            quantum_conversions=tuple(edge.conversion_id for edge in policy.quantum_edges),
            classical_conversions=tuple(edge.conversion_id for edge in policy.classical_edges),
            utility_target="marked_item_search",
            utility_preserving=True,
            executed=True,
            access_contract="shared_black_box_predicate",
        )
        search = baseline_search_result(
            baseline_registry=baseline_registry,
            query=query,
            candidates=[candidate],
            repairs=(repair,),
            coverage_status=(
                "complete_under_declared_model"
                if scope is BaselineSetScope.COMPLETE_UNDER_DECLARED_MODEL
                else "declared_registry_subset"
            ),
            completeness_basis=(
                "Classical linear query lower bound in the declared unstructured black-box model."
                if scope is BaselineSetScope.COMPLETE_UNDER_DECLARED_MODEL
                else "The registry is explicit but not claimed complete for end-to-end implementations."
            ),
        )
        frag = fragility[scenario_id]
        rho_oracle = float(frag["rho_oracle"])
        rho_preprocessing = float(frag["rho_preprocessing"])
        dominant = "oracle" if abs(rho_oracle) >= abs(rho_preprocessing) else "preprocessing"
        claims.append(
            ScientificClaim(
                claim_id=claim_id,
                case_family="Grover",
                task="marked_item_search",
                scientific_question=(
                    "Does the declared Grover implementation retain its finite and asymptotic "
                    "advantage after executable oracle and end-to-end accounting?"
                ),
                quantum_model=q_model,
                classical_candidates=(candidate,),
                baseline_set_scope=scope,
                problem_size_scope=ProblemSizeScope.ANALYTIC,
                policy_id=policy.policy_id,
                parameter_scope={
                    "varied": ["N"],
                    "fixed": ["cost coefficients", "cost exponents", "amortization count"],
                    "finite_reference_N": float(sizes[-1]),
                    "asymptotic_exponent_gap": float(summaries[scenario_id]["gamma_difference"]),
                },
                finite_evidence=finite,
                global_evidence=global_proof,
                finite_status=finite_status(float(ratios[-1]), RatioEvidence.EXACT),
                asymptotic_status=str(summaries[scenario_id]["asymptotic_status"]),
                representative_N=float(sizes[-1]),
                minimizing_baseline="linear_scan",
                quantum_cost=as_tuple(q_eval.values),
                raa_series=as_tuple(ratios),
                native_advantage_series=as_tuple(native),
                survival_series=as_tuple(survival),
                problem_sizes=as_tuple(sizes),
                diagnostics={
                    "isolated_fragility": {
                        "oracle": rho_oracle,
                        "preprocessing": rho_preprocessing,
                        "interpretation": "secondary_one_factor_diagnostic",
                    },
                    "dominant_isolated_dimension": dominant,
                    "dominant_isolated_rho": max((rho_oracle, rho_preprocessing), key=abs),
                    "ordered_path_contributions": ordered_contributions(report, -1),
                    "finite_asymptotic_separation_locked": True,
                },
                resource_mode=ResourceComparisonMode.SCALARIZED,
                scalarization_policy=scalarization,
                assumptions=(
                    scenario["description"],
                    "Exact means exact inside the declared parametric accounting model.",
                ),
                domains=("N > 0", "positive finite declared cost coefficients"),
                citations=("grover1996fast", "zalka1999groverOptimal"),
                source_hashes=source_hashes(
                    project,
                    ("configs/grover.json", relative),
                    "src/qmaudit/studies/grover.py",
                ),
                permitted_conclusions=(
                    "finite declared-model comparison",
                    "asymptotic trend under fixed declared exponents",
                    (
                        "global quantum certification within the complete black-box model"
                        if scope is BaselineSetScope.COMPLETE_UNDER_DECLARED_MODEL
                        else "no global quantum certification from a declared classical subset"
                    ),
                ),
                baseline_search=search,
                lineage=ClaimLineage(
                    source_claim_id=None,
                    derivation_type="native_task_with_executable_interface_alignment",
                    utility_target="marked_item_search",
                    quantum_transform=repair.quantum_conversions,
                    classical_transform=repair.classical_conversions,
                    preserves_original_claim=True,
                ),
            )
        )
    return claims


def build_grover_study(
    project: ProjectPaths,
    configs: ConfigRegistry,
    registry: CostRegistry,
    baseline_registry: BaselineRegistry,
    scalarization: ScalarizationPolicy,
) -> StudyResult:
    views, _ = _build_views(project, configs, registry)
    claims = _build_claims(project, configs, registry, baseline_registry, scalarization, views)
    return StudyResult(tuple(claims), views)
