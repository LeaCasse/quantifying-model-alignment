from __future__ import annotations

from typing import Any

import numpy as np

from ..admissibility import AdmissibilityReport
from ..alignment import ComposedAlignmentPolicy
from ..audit import (
    aggregate_aligned_ratios,
    aligned_advantage,
    joint_penalty,
    robust_aligned_advantage,
    signed_log_penalty,
    survival_factor,
    verify_advantage_factorization,
)
from ..baselines import BaselineQuery, BaselineRegistry, ClaimLineage, RepairPlan
from ..configuration import ConfigRegistry
from ..conversions import make_conversion_edge
from ..cost_registry import CostEvaluation, CostRegistry
from ..enums import (
    AccessType,
    AlignmentDimension,
    BaselineSetScope,
    InputType,
    OracleType,
    OutputType,
    ProblemSizeScope,
    ResourceComparisonMode,
    ResourceType,
)
from ..models import AccuracySpec, ComparisonModel, PreprocessingSpec
from ..project import ProjectPaths
from ..resources import ScalarizationPolicy
from ..scientific import CandidateAudit, ProofTuple, ScientificClaim, derive_global_proof
from .common import (
    StudyResult,
    as_tuple,
    assess_registered_candidate,
    baseline_search_result,
    candidate_audit,
    finite_raa_proof,
    finite_status,
    ordered_contributions,
    registry_screening_violations,
    scaling_status,
    source_hashes,
)

CITATIONS = ("harrow2009quantum", "childs2017qlsa", "chia2020quantumInspired")


def _parameters(config: dict[str, Any]) -> dict[str, float]:
    return {
        "state_precision": config["state_precision"],
        "output_precision": config["output_precision"],
        "failure_probability": config["failure_probability"],
        "sparsity_coefficient": config["sparsity_coefficient"],
        "sparsity_exponent": config["sparsity_exponent"],
        "kappa_coefficient": 1.0,
        "kappa_exponent": config["default_kappa_exponent"],
        "entries_coefficient": config["entries_coefficient"],
        "entries_exponent": config["entries_exponent"],
        "rank_coefficient": config["rank_coefficient"],
        "rank_exponent": config["rank_exponent"],
    }


def _accuracy(task: str, config: dict[str, Any], *, state: bool = False) -> AccuracySpec:
    if state:
        return AccuracySpec(
            epsilon=float(config["state_precision"]),
            delta=float(config["failure_probability"]),
            metric="solution_state_error",
            norm="state_vector_or_trace_metric",
            error_type="state",
            output_space="normalized_solution_state",
            normalization="unit_state",
            success_event="prepared_state_within_epsilon",
        )
    if task == "solution_sample":
        return AccuracySpec(
            epsilon=float(config["output_precision"]),
            delta=float(config["failure_probability"]),
            metric="sample_distribution_error",
            norm="total_variation",
            error_type="distributional",
            output_space="solution_index_distribution",
            normalization="probability_distribution",
            success_event="distribution_within_epsilon",
        )
    if task == "observable":
        output_space = "bounded_observable"
        norm = "absolute_scalar"
    elif task == "k_entry":
        output_space = "k_selected_solution_entries"
        norm = "per_entry_absolute"
    else:
        output_space = "full_solution_vector"
        norm = "relative_l2"
    return AccuracySpec(
        epsilon=float(config["output_precision"]),
        delta=float(config["failure_probability"]),
        metric="output_error",
        norm=norm,
        error_type="absolute" if task != "full_vector" else "relative",
        output_space=output_space,
        normalization="declared_solution_normalization",
        success_event="output_within_epsilon",
    )


def _model(
    *,
    claim_id: str,
    model_id: str,
    task: str,
    output: OutputType,
    cost_model_id: str,
    parameters: dict[str, float],
    accuracy: AccuracySpec,
) -> ComparisonModel:
    return ComparisonModel(
        model_id=model_id,
        claim_id=claim_id,
        task_id=task,
        input_type=InputType.SPARSE_SPD_LINEAR_SYSTEM,
        oracle_type=OracleType.SPARSE_MATRIX_ORACLE,
        output_type=output,
        access_type=AccessType.RANDOM_ACCESS,
        preprocessing=PreprocessingSpec(),
        accuracy=accuracy,
        resource_types=(ResourceType.ABSTRACT_COST,),
        cost_model_id=cost_model_id,
        assumptions=(
            "Sparse symmetric positive-definite input for the CG comparison.",
            "The same sparse-matrix access interface is declared on both sides.",
        ),
        citations=CITATIONS,
        parameters=parameters,
    )


def _task_spec(task: str) -> tuple[OutputType, str]:
    return {
        "solution_sample": (OutputType.SAMPLE, "hhl_state_proxy"),
        "observable": (OutputType.CLASSICAL_SCALAR, "hhl_observable_proxy"),
        "k_entry": (OutputType.CLASSICAL_VECTOR_K, "hhl_k_entry_proxy"),
        "full_vector": (
            OutputType.FULL_CLASSICAL_VECTOR,
            "hhl_full_output_size_lower_bound",
        ),
    }[task]


def _build_views(
    project: ProjectPaths,
    configs: ConfigRegistry,
    registry: CostRegistry,
    baseline_registry: BaselineRegistry,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    config = configs.get("hhl.json", consumer="build_hhl_study")
    sizes = np.logspace(config["N_min_exp"], config["N_max_exp"], config["num_points"], base=2)
    parameters = _parameters(config)
    state = registry.evaluate(
        _model(
            claim_id="hhl:view",
            model_id="q_state",
            task="prepare_solution_state",
            output=OutputType.QUANTUM_STATE,
            cost_model_id="hhl_state_proxy",
            parameters=parameters,
            accuracy=_accuracy("state_output", config, state=True),
        ),
        sizes,
    )
    summaries: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []
    for task in ("solution_sample", "observable", "k_entry", "full_vector"):
        output, quantum_cost_id = _task_spec(task)
        baseline_specs = baseline_registry.query(BaselineQuery(case_family="HHL", task=task))
        baseline_ids = tuple(spec.baseline_id for spec in baseline_specs)
        quantum = registry.evaluate(
            _model(
                claim_id="hhl:view",
                model_id=f"q_{task}",
                task=task,
                output=output,
                cost_model_id=quantum_cost_id,
                parameters=parameters,
                accuracy=_accuracy(task, config),
            ),
            sizes,
        )
        classical = [
            registry.evaluate(
                spec.instantiate(
                    claim_id="hhl:view",
                    task_id=task,
                    model_id=f"c_{task}_{spec.baseline_id}",
                    parameters=parameters,
                    accuracy=_accuracy(task, config),
                ),
                sizes,
            )
            for spec in baseline_specs
        ]
        classical_arrays = [evaluation.values for evaluation in classical]
        best_classical = np.min(np.stack(classical_arrays), axis=0)
        raa, minimizing = robust_aligned_advantage(quantum.values, classical_arrays)
        quantum_penalty = joint_penalty(quantum.values, state.values)
        classical_penalty = np.ones_like(quantum_penalty)
        output_fragility = signed_log_penalty(quantum_penalty, classical_penalty)
        native_reference = best_classical / state.values
        aligned_reference = aligned_advantage(best_classical, quantum.values)
        survival = survival_factor(native_reference, aligned_reference)
        verify_advantage_factorization(
            native_reference,
            aligned_reference,
            quantum_penalty,
            classical_penalty,
        )
        summaries.append(
            {
                "task": task,
                "quantum_cost_id": quantum_cost_id,
                "quantum_evidence": quantum.evidence_type.value,
                "baseline_ids": ";".join(baseline_ids),
                "minimizing_baseline_at_max_N": baseline_ids[int(minimizing[-1])],
                "raa_at_max_N": float(raa[-1]),
                "rho_output_at_max_N": float(output_fragility[-1]),
                "survival_at_max_N": float(survival[-1]),
            }
        )
        curves.extend(
            {
                "task": task,
                "N": float(size),
                "quantum_cost": float(quantum.values[index]),
                "raa": float(raa[index]),
                "minimizing_baseline": baseline_ids[int(minimizing[index])],
                "output_penalty": float(quantum_penalty[index]),
                "survival_factor": float(survival[index]),
                "rho_output": float(output_fragility[index]),
            }
            for index, size in enumerate(sizes)
        )
    prefix = project.case("hhl").relative_to(project.root).as_posix()
    return {
        f"{prefix}/summary.csv": summaries,
        f"{prefix}/curves.csv": curves,
    }, config


def _task_claim(
    *,
    project: ProjectPaths,
    config: dict[str, Any],
    registry: CostRegistry,
    baseline_registry: BaselineRegistry,
    scalarization: ScalarizationPolicy,
    task: str,
    rows: list[dict[str, Any]],
) -> ScientificClaim:
    claim_id = f"hhl:{task}"
    sizes = np.asarray([float(row["N"]) for row in rows])
    parameters = _parameters(config)
    target_output, quantum_cost_id = _task_spec(task)
    quantum_state = _model(
        claim_id=claim_id,
        model_id=f"q_{task}_state_source",
        task=task,
        output=OutputType.QUANTUM_STATE,
        cost_model_id="hhl_state_proxy",
        parameters=parameters,
        accuracy=_accuracy(task, config, state=True),
    )
    target_accuracy = _accuracy(task, config)
    output_edge = make_conversion_edge(
        AlignmentDimension.OUTPUT,
        OutputType.QUANTUM_STATE.value,
        target_output.value,
        target_cost_model_id=quantum_cost_id,
        target_accuracy=target_accuracy,
    )
    query = BaselineQuery(case_family="HHL", task=task)
    baseline_specs = baseline_registry.discover(query)
    if not baseline_specs:
        raise RuntimeError(f"Baseline registry returned no HHL candidates for {task}.")

    candidates: list[CandidateAudit] = []
    quantum_evaluations: list[CostEvaluation] = []
    reports: list[AdmissibilityReport] = []
    repairs: list[RepairPlan] = []
    for spec in baseline_specs:
        classical_model = spec.instantiate(
            claim_id=claim_id,
            task_id=task,
            model_id=spec.baseline_id,
            parameters=parameters,
            accuracy=target_accuracy,
        )
        screening = registry_screening_violations(spec, query)
        if screening:
            policy = ComposedAlignmentPolicy(
                policy_id=f"{claim_id}:{spec.baseline_id}:registry_screening"
            )
            report = AdmissibilityReport(False, screening, None)
        else:
            classical_edges = ()
            if classical_model.output_type is not target_output:
                classical_edges = (
                    make_conversion_edge(
                        AlignmentDimension.OUTPUT,
                        classical_model.output_type.value,
                        target_output.value,
                        target_cost_model_id=classical_model.cost_model_id,
                        target_accuracy=target_accuracy,
                    ),
                )
            policy = ComposedAlignmentPolicy(
                policy_id=f"{claim_id}:{spec.baseline_id}:utility_output_alignment",
                quantum_edges=(output_edge,),
                classical_edges=classical_edges,
            )
            report = assess_registered_candidate(
                spec=spec,
                query=query,
                quantum=quantum_state,
                classical=classical_model,
                policy=policy,
                registry=registry,
                problem_sizes=sizes,
                require_executed_trace=True,
            )
        candidate, quantum, classical = candidate_audit(
            spec.baseline_id,
            classical_model,
            report,
            registry=registry,
            sizes=sizes,
        )
        candidates.append(candidate)
        reports.append(report)
        if not screening:
            repairs.append(
                RepairPlan(
                    repair_id=f"{claim_id}:{spec.baseline_id}:repair",
                    candidate_id=spec.baseline_id,
                    source_claim_id="hhl:state_output",
                    derived_claim_id=claim_id,
                    quantum_conversions=tuple(edge.conversion_id for edge in policy.quantum_edges),
                    classical_conversions=tuple(
                        edge.conversion_id for edge in policy.classical_edges
                    ),
                    utility_target=target_accuracy.output_space,
                    utility_preserving=True,
                    executed=report.admissible,
                    access_contract="shared_sparse_matrix_oracle",
                )
            )
        if quantum is not None and classical is not None:
            quantum_evaluations.append(quantum)
    if not quantum_evaluations:
        raise RuntimeError(f"No admitted HHL candidate for {task}.")

    admitted_candidates = [candidate for candidate in candidates if candidate.admitted]
    result = aggregate_aligned_ratios(
        [
            (
                np.asarray(candidate.pairwise_ratio)
                if candidate.pairwise_ratio is not None
                else None,
                candidate.pairwise_evidence,
            )
            for candidate in admitted_candidates
        ],
        baseline_ids=[candidate.candidate_id for candidate in admitted_candidates],
        baseline_scope=BaselineSetScope.DECLARED_SUBSET,
    )
    minimizing = result.minimizing_indices
    witness = result.upper_witness_indices
    reference = minimizing if minimizing is not None else witness
    reference_index = int(reference[-1]) if reference is not None else 0
    reference_id = result.baseline_ids[reference_index]
    quantum_values = None
    if reference is not None:
        quantum_stack = np.stack([evaluation.values for evaluation in quantum_evaluations])
        quantum_values = np.take_along_axis(quantum_stack, reference[None, :], axis=0)[0]
    raa = result.values
    evidence = result.ratio_evidence
    force_indeterminate = task == "full_vector"
    finite = (
        ProofTuple.indeterminate(
            target="finite_declared_set_ratio",
            relation="component_lower_bound_does_not_define_total_aligned_ratio",
        )
        if force_indeterminate
        else finite_raa_proof(result)
    )
    global_proof = derive_global_proof(
        finite,
        BaselineSetScope.DECLARED_SUBSET,
        force_indeterminate=force_indeterminate,
    )
    raw_raa = np.asarray([float(row["raa"]) for row in rows])
    survival = np.asarray([float(row["survival_factor"]) for row in rows])
    rho = float(rows[-1]["rho_output"])
    representative_candidate_index = next(
        index
        for index, candidate in enumerate(candidates)
        if candidate.candidate_id == reference_id
    )
    representative_report = reports[representative_candidate_index]
    alignment = representative_report.alignment_result
    search = baseline_search_result(
        baseline_registry=baseline_registry,
        query=query,
        candidates=candidates,
        repairs=tuple(repairs),
        coverage_status="declared_registry_subset",
        completeness_basis=(
            "Candidates are exhaustive only relative to the versioned HHL registry and task query; "
            "no claim of literature-wide completeness is made."
        ),
    )
    return ScientificClaim(
        claim_id=claim_id,
        case_family="HHL",
        task=task,
        scientific_question=(
            "What remains of the declared linear-system advantage after matching the exact "
            f"{task} output task and its error semantics?"
        ),
        quantum_model=quantum_state,
        classical_candidates=tuple(candidates),
        baseline_set_scope=BaselineSetScope.DECLARED_SUBSET,
        problem_size_scope=ProblemSizeScope.FINITE_GRID,
        policy_id=f"{claim_id}:registry_search_and_output_alignment",
        parameter_scope={
            "varied": ["N"],
            "fixed": ["sparsity coefficient", "precision budgets"],
            "dependent": {
                "kappa": f"N^{config['default_kappa_exponent']}",
                "requested_entries": (
                    f"N^{config['entries_exponent']}" if task == "k_entry" else "not_applicable"
                ),
            },
            "output_task": task,
        },
        finite_evidence=finite,
        global_evidence=global_proof,
        finite_status=(
            "INDETERMINATE_without_valid_total_cost_interval"
            if force_indeterminate or raa is None
            else finite_status(float(raa[-1]), evidence)
        ),
        asymptotic_status=(
            "not_promoted_from_finite_proxy_or_component_bound"
            if force_indeterminate
            else scaling_status(raw_raa, sizes)
        ),
        representative_N=float(sizes[-1]),
        minimizing_baseline=None if force_indeterminate or minimizing is None else reference_id,
        quantum_cost=None
        if force_indeterminate or quantum_values is None
        else as_tuple(quantum_values),
        raa_series=None if force_indeterminate or raa is None else as_tuple(raa),
        native_advantage_series=None,
        survival_series=None if force_indeterminate else as_tuple(survival),
        problem_sizes=as_tuple(sizes),
        diagnostics={
            "component_reference_baseline": reference_id if force_indeterminate else None,
            **(
                {"upper_bound_witness": reference_id}
                if witness is not None and minimizing is None and not force_indeterminate
                else {}
            ),
            "isolated_fragility": {
                "output": rho,
                "interpretation": "secondary_one_factor_diagnostic",
            },
            "dominant_isolated_dimension": "output",
            "dominant_isolated_rho": rho,
            "ordered_path_contributions": ordered_contributions(representative_report, -1),
            "component_evidence": [
                execution.component_evidence
                for execution in alignment.conversion_trace
                if execution.component_evidence is not None
            ]
            if alignment is not None
            else [],
        },
        resource_mode=ResourceComparisonMode.SCALARIZED,
        scalarization_policy=scalarization,
        assumptions=(
            "All numeric quantum state-preparation costs are declared proxies.",
            "No proxy is promoted to theorem-level evidence.",
            (
                "For full-vector output, the explicit-output lower bound is retained only as component evidence."
                if force_indeterminate
                else "The target output and error metric are explicit."
            ),
        ),
        domains=(
            "N > 1",
            "1 <= sparsity(N) <= N",
            "kappa(N) >= 1",
            "same sparse-matrix access interface on both sides",
        ),
        citations=CITATIONS,
        source_hashes=source_hashes(
            project,
            ("configs/hhl.json", "configs/baselines.json"),
            "src/qmaudit/studies/hhl.py",
        ),
        permitted_conclusions=(
            "declared finite scenario only"
            if not force_indeterminate
            else "no numeric aligned ratio",
            "output tasks remain distinct and non-interchangeable",
            "full-vector component bounds cannot certify total aligned cost",
        ),
        baseline_search=search,
        lineage=ClaimLineage(
            source_claim_id="hhl:state_output",
            derivation_type="utility_preserving_output_task_derivation",
            utility_target=target_accuracy.output_space,
            quantum_transform=(output_edge.conversion_id,),
            classical_transform=tuple(
                sorted(
                    {
                        conversion
                        for repair in repairs
                        for conversion in repair.classical_conversions
                    }
                )
            ),
            preserves_original_claim=False,
        ),
    )


def _build_claims(
    project: ProjectPaths,
    config: dict[str, Any],
    registry: CostRegistry,
    baseline_registry: BaselineRegistry,
    scalarization: ScalarizationPolicy,
    views: dict[str, list[dict[str, Any]]],
) -> list[ScientificClaim]:
    prefix = project.case("hhl").relative_to(project.root).as_posix()
    curves = views[f"{prefix}/curves.csv"]
    sizes = np.logspace(config["N_min_exp"], config["N_max_exp"], config["num_points"], base=2)
    parameters = _parameters(config)
    state_claim_id = "hhl:state_output"
    quantum_state = _model(
        claim_id=state_claim_id,
        model_id="hhl_state_preparation",
        task="state_output",
        output=OutputType.QUANTUM_STATE,
        cost_model_id="hhl_state_proxy",
        parameters=parameters,
        accuracy=_accuracy("state_output", config, state=True),
    )
    query = BaselineQuery(case_family="HHL", task="state_output")
    baseline_specs = baseline_registry.discover(query)
    candidates: list[CandidateAudit] = []
    policy = ComposedAlignmentPolicy("hhl:state_output:no_output_relaxation")
    for spec in baseline_specs:
        classical_model = spec.instantiate(
            claim_id=state_claim_id,
            task_id="state_output",
            model_id=spec.baseline_id,
            parameters=parameters,
            accuracy=_accuracy("full_vector", config),
        )
        report = assess_registered_candidate(
            spec=spec,
            query=query,
            quantum=quantum_state,
            classical=classical_model,
            policy=policy,
            registry=registry,
            problem_sizes=sizes,
            require_executed_trace=True,
        )
        candidate, _, _ = candidate_audit(
            spec.baseline_id,
            classical_model,
            report,
            registry=registry,
            sizes=sizes,
        )
        candidates.append(candidate)
    if any(candidate.admitted for candidate in candidates):
        raise RuntimeError(
            "The native HHL quantum-state task unexpectedly admitted a classical output."
        )
    state_eval = registry.evaluate(quantum_state, sizes)
    search = baseline_search_result(
        baseline_registry=baseline_registry,
        query=query,
        candidates=candidates,
        repairs=(),
        coverage_status="registry_relative_empty",
        completeness_basis=(
            "No same-output classical candidate was found in the versioned HHL registry. "
            "This is not an impossibility claim outside that registry."
        ),
    )
    state_claim = ScientificClaim(
        claim_id=state_claim_id,
        case_family="HHL",
        task="state_preparation",
        scientific_question=(
            "Does the declared registry contain a classical candidate returning the same quantum-state output?"
        ),
        quantum_model=quantum_state,
        classical_candidates=tuple(candidates),
        baseline_set_scope=BaselineSetScope.EMPTY,
        problem_size_scope=ProblemSizeScope.FINITE_GRID,
        policy_id=policy.policy_id,
        parameter_scope={"varied": ["N"], "output_task": "quantum_state"},
        finite_evidence=ProofTuple.undefined(target="finite_declared_set_ratio"),
        global_evidence=ProofTuple.undefined(target="global_raa"),
        finite_status="no_same_output_baseline_in_declared_registry",
        asymptotic_status="not_defined",
        representative_N=None,
        minimizing_baseline=None,
        quantum_cost=as_tuple(state_eval.values),
        raa_series=None,
        native_advantage_series=None,
        survival_series=None,
        problem_sizes=as_tuple(sizes),
        diagnostics={
            "isolated_fragility": {},
            "ordered_path_contributions": [],
            "reason": "registered classical candidates return classical data, not a quantum state",
        },
        resource_mode=ResourceComparisonMode.SCALARIZED,
        scalarization_policy=scalarization,
        assumptions=("The quantum state itself is the required native output.",),
        domains=("N > 1", "sparse linear-system input"),
        citations=("harrow2009quantum", "childs2017qlsa"),
        source_hashes=source_hashes(
            project,
            ("configs/hhl.json", "configs/baselines.json"),
            "src/qmaudit/studies/hhl.py",
        ),
        permitted_conclusions=(
            "comparison undefined relative to the declared registry for the same quantum-state output",
            "no literature-wide non-existence claim",
        ),
        baseline_search=search,
        lineage=ClaimLineage(
            source_claim_id=None,
            derivation_type="native_representation_exclusive_task",
            utility_target="normalized_solution_state",
            preserves_original_claim=True,
        ),
    )
    claims = [state_claim]
    for task in ("solution_sample", "observable", "k_entry", "full_vector"):
        claims.append(
            _task_claim(
                project=project,
                config=config,
                registry=registry,
                baseline_registry=baseline_registry,
                scalarization=scalarization,
                task=task,
                rows=[row for row in curves if row["task"] == task],
            )
        )
    return claims


def build_hhl_study(
    project: ProjectPaths,
    configs: ConfigRegistry,
    registry: CostRegistry,
    baseline_registry: BaselineRegistry,
    scalarization: ScalarizationPolicy,
) -> StudyResult:
    views, config = _build_views(project, configs, registry, baseline_registry)
    claims = _build_claims(project, config, registry, baseline_registry, scalarization, views)
    return StudyResult(tuple(claims), views)
