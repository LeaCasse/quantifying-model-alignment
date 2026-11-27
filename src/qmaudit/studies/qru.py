from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from ..alignment import ComposedAlignmentPolicy
from ..audit import aligned_advantage, native_advantage, survival_factor
from ..baselines import (
    BaselineQuery,
    BaselineRegistry,
    ClaimLineage,
    RepairPlan,
)
from ..configuration import ConfigRegistry
from ..conversions import make_conversion_edge
from ..cost_registry import CostRegistry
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
from ..io import read_csv
from ..models import AccuracySpec, ComparisonModel, PreprocessingSpec
from ..project import ProjectPaths
from ..resources import ScalarizationPolicy
from ..scientific import ProofTuple, ScientificClaim
from .common import (
    StudyResult,
    as_tuple,
    assess_registered_candidate,
    baseline_search_result,
    candidate_audit,
    finite_status,
    ordered_contributions,
    source_hashes,
)

CITATIONS = (
    "perezsalinas2020datareuploading",
    "brassard2002amplitude",
    "rall2021faster",
)


def _numeric_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in read_csv(path):
        converted: dict[str, Any] = {}
        for key, value in row.items():
            if value is None:
                converted[key] = value
                continue
            try:
                converted[key] = float(value)
            except ValueError:
                converted[key] = value
        rows.append(converted)
    return rows


def _fit_precision_cost(
    rows: list[dict[str, Any]],
    *,
    method: str,
    minimum_calls: int,
    maximum_calls: int,
    metric: str,
) -> dict[str, Any]:
    grouped: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        if row["method"] != method:
            continue
        calls = int(row["state_preparation_oracle_calls"])
        value = float(row[metric])
        if minimum_calls <= calls <= maximum_calls and value > 0:
            grouped[calls].append(value)
    if len(grouped) < 3:
        raise ValueError(f"Insufficient positive data points for empirical QRU fit: {method}")
    calls = np.asarray(sorted(grouped), dtype=float)
    errors = np.asarray([np.mean(grouped[int(item)]) for item in calls], dtype=float)
    slope, intercept = np.polyfit(np.log(calls), np.log(errors), 1)
    if slope >= 0:
        raise ValueError(f"Expected decreasing error with calls for method {method}.")
    predicted = slope * np.log(calls) + intercept
    residual = float(np.sum((np.log(errors) - predicted) ** 2))
    total = float(np.sum((np.log(errors) - np.mean(np.log(errors))) ** 2))
    r2 = 1.0 if total == 0 else 1.0 - residual / total
    exponent = float(-1.0 / slope)
    coefficient = float(np.exp(-intercept / slope))
    return {
        "method": method,
        "calls": calls,
        "errors": errors,
        "error_slope": float(slope),
        "error_intercept": float(intercept),
        "precision_exponent": exponent,
        "cost_coefficient": coefficient,
        "r2_loglog": r2,
    }


def _model(
    *,
    claim_id: str,
    model_id: str,
    output: OutputType,
    access: AccessType,
    cost_model_id: str,
    parameters: dict[str, float],
    accuracy: AccuracySpec,
    assumptions: tuple[str, ...],
) -> ComparisonModel:
    return ComparisonModel(
        model_id=model_id,
        claim_id=claim_id,
        task_id="signed_downstream_control",
        input_type=InputType.GENERIC,
        oracle_type=OracleType.PARAMETERIZED_CIRCUIT,
        output_type=output,
        access_type=access,
        preprocessing=PreprocessingSpec(),
        accuracy=accuracy,
        resource_types=(ResourceType.ABSTRACT_COST,),
        cost_model_id=cost_model_id,
        assumptions=assumptions,
        citations=CITATIONS,
        parameters=parameters,
    )


def _aggregate_feature_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["uploads"])].append(row)
    return [
        {
            "uploads": uploads,
            "test_rmse_mean": float(np.mean([float(row["test_rmse"]) for row in values])),
            "test_rmse_low": float(np.min([float(row["test_rmse"]) for row in values])),
            "test_rmse_high": float(np.max([float(row["test_rmse"]) for row in values])),
            "effective_dimension_mean": float(
                np.mean([float(row["functional_effective_dimension"]) for row in values])
            ),
            "high_frequency_fidelity_mean": float(
                np.mean([float(row["high_frequency_coefficient_fidelity"]) for row in values])
            ),
            "downstream_infidelity_mean": float(
                np.mean([float(row["direct_downstream_infidelity"]) for row in values])
            ),
        }
        for uploads, values in sorted(grouped.items())
    ]


def build_qru_study(
    project: ProjectPaths,
    configs: ConfigRegistry,
    registry: CostRegistry,
    baseline_registry: BaselineRegistry,
    scalarization: ScalarizationPolicy,
) -> StudyResult:
    config = configs.get("qru.json", consumer="build_qru_study")
    claim_id = str(config["claim_id"])
    task_id = str(config["task_id"])
    if task_id != "signed_downstream_control":
        raise ValueError("QRU release supports only the signed downstream-control task.")

    data_files = config["data_files"]
    feature_path = project.root / str(data_files["feature_ablation"])
    geometry_path = project.root / str(data_files["geometry_ablation"])
    coherence_path = project.root / str(data_files["coherence_ablation"])
    register_path = project.root / str(data_files["register_tasks"])
    interface_path = project.root / str(data_files["interface_summary"])
    benchmark_path = project.root / str(data_files["benchmark_summary"])
    for path in (
        feature_path,
        geometry_path,
        coherence_path,
        register_path,
        interface_path,
        benchmark_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Missing committed QRU source artefact: {path}")

    methods = config["methods"]
    coherent_method = str(methods["coherent"])
    control_method = str(methods["coherent_control"])
    classical_method = str(methods["classical"])
    precision = config["precision_grid"]
    error_min = float(precision["target_error_min"])
    error_max = float(precision["target_error_max"])
    points = int(precision["points"])
    representative_error = float(precision["representative_error"])
    fit_domain = config["fit_domain"]
    minimum_calls = int(fit_domain["minimum_calls"])
    maximum_calls = int(fit_domain["maximum_calls"])
    reprepare_calls = float(fit_domain["reprepare_call_lower_bound"])
    accuracy_config = config["accuracy"]
    delta = float(accuracy_config["delta"])
    metric = str(accuracy_config["metric"])
    success_event = str(accuracy_config["success_event"])

    coherence_rows = _numeric_rows(coherence_path)
    feature_rows = _numeric_rows(feature_path)
    geometry_rows = _numeric_rows(geometry_path)
    register_rows = _numeric_rows(register_path)
    interface_summary = json.loads(interface_path.read_text(encoding="utf-8"))
    benchmark_summary = json.loads(benchmark_path.read_text(encoding="utf-8"))

    coherent_fit = _fit_precision_cost(
        coherence_rows,
        method=coherent_method,
        minimum_calls=minimum_calls,
        maximum_calls=maximum_calls,
        metric=metric,
    )
    classical_fit = _fit_precision_cost(
        coherence_rows,
        method=classical_method,
        minimum_calls=minimum_calls,
        maximum_calls=maximum_calls,
        metric=metric,
    )
    control_fit = _fit_precision_cost(
        coherence_rows,
        method=control_method,
        minimum_calls=minimum_calls,
        maximum_calls=maximum_calls,
        metric=metric,
    )

    target_errors = np.geomspace(error_max, error_min, num=points)
    inverse_errors = 1.0 / target_errors
    accuracy = AccuracySpec(
        epsilon=representative_error,
        delta=delta,
        metric=metric,
        norm="downstream_reduced_state_infidelity",
        error_type="state",
        output_space="signed_downstream_control_register",
        normalization="mean_over_committed_tasks",
        success_event=success_event,
    )
    q_parameters = {
        "cost_coefficient": coherent_fit["cost_coefficient"],
        "precision_exponent": coherent_fit["precision_exponent"],
        "additive_calls": 0.0,
    }
    c_native_parameters = {
        "cost_coefficient": classical_fit["cost_coefficient"],
        "precision_exponent": classical_fit["precision_exponent"],
        "additive_calls": 0.0,
    }
    c_aligned_parameters = {**c_native_parameters, "additive_calls": reprepare_calls}

    quantum_model = _model(
        claim_id=claim_id,
        model_id="qru_coherent_signed_register",
        output=OutputType.QUANTUM_STATE,
        access=AccessType.QUANTUM_ORACLE,
        cost_model_id="qru_coherent_precision_empirical",
        parameters=q_parameters,
        accuracy=accuracy,
        assumptions=(
            "The QRU state is converted coherently into a signed binary control register and uncomputed after downstream use.",
            "The empirical call fit is restricted to the committed matched-call ablation domain.",
        ),
    )
    query = BaselineQuery(case_family="QRU", task=task_id)
    specs = baseline_registry.discover(query)
    if tuple(spec.baseline_id for spec in specs) != ("qru_measure_reprepare",):
        raise RuntimeError("QRU baseline query must retrieve exactly qru_measure_reprepare.")
    baseline_spec = specs[0]
    classical_model = baseline_spec.instantiate(
        claim_id=claim_id,
        task_id=task_id,
        model_id=baseline_spec.baseline_id,
        parameters=c_native_parameters,
        accuracy=accuracy,
    )
    output_edge = make_conversion_edge(
        AlignmentDimension.OUTPUT,
        OutputType.CLASSICAL_SCALAR.value,
        OutputType.QUANTUM_STATE.value,
        target_cost_model_id="qru_measured_reprepare_empirical",
        target_parameters=c_aligned_parameters,
    )
    access_edge = make_conversion_edge(
        AlignmentDimension.ACCESS,
        AccessType.SEQUENTIAL.value,
        AccessType.QUANTUM_ORACLE.value,
    )
    policy = ComposedAlignmentPolicy(
        policy_id="qru_measure_estimate_reprepare_alignment",
        classical_edges=(output_edge, access_edge),
    )
    report = assess_registered_candidate(
        spec=baseline_spec,
        query=query,
        quantum=quantum_model,
        classical=classical_model,
        policy=policy,
        registry=registry,
        problem_sizes=inverse_errors,
        require_executed_trace=True,
    )
    candidate, q_eval, c_aligned_eval = candidate_audit(
        baseline_spec.baseline_id,
        classical_model,
        report,
        registry=registry,
        sizes=inverse_errors,
    )
    if q_eval is None or c_aligned_eval is None or candidate.pairwise_ratio is None:
        raise RuntimeError("The QRU repair baseline must be executable and admissible.")
    c_native_eval = registry.evaluate(classical_model, inverse_errors)
    ratios = aligned_advantage(c_aligned_eval.values, q_eval.values)
    native_reference = native_advantage(c_native_eval.values, q_eval.values)
    survival = survival_factor(native_reference, ratios)
    representative_index = int(np.argmin(np.abs(target_errors - representative_error)))
    representative_ratio = float(ratios[representative_index])

    repair = RepairPlan(
        repair_id="qru:measure_estimate_reprepare",
        candidate_id=baseline_spec.baseline_id,
        source_claim_id=None,
        derived_claim_id=claim_id,
        quantum_conversions=(),
        classical_conversions=(output_edge.conversion_id, access_edge.conversion_id),
        utility_target="reduced signed downstream-control state",
        utility_preserving=True,
        executed=report.admissible,
        access_contract="freshly_reprepared_quantum_control_per_downstream_use",
    )
    search = baseline_search_result(
        baseline_registry=baseline_registry,
        query=query,
        candidates=[candidate],
        repairs=(repair,),
        coverage_status="declared_registry_subset",
        completeness_basis=(
            "The registry contains the matched-call measure-estimate-reprepare baseline used in the committed ablation; it is not claimed complete over all classical estimators or compilers."
        ),
    )

    coherent_channel = [row for row in coherence_rows if row["method"] == coherent_method]
    measured_channel = [row for row in coherence_rows if row["method"] == classical_method]
    coherent_negativity = float(
        np.mean([float(row["readout_channel_choi_negativity"]) for row in coherent_channel])
    )
    measured_negativity = float(
        np.mean([float(row["readout_channel_choi_negativity"]) for row in measured_channel])
    )
    coherent_purity = float(
        np.mean([float(row["readout_channel_choi_purity"]) for row in coherent_channel])
    )
    measured_purity = float(
        np.mean([float(row["readout_channel_choi_purity"]) for row in measured_channel])
    )

    precision_rows = [
        {
            "target_error": float(error),
            "inverse_error": float(inverse_errors[index]),
            "coherent_calls": float(q_eval.values[index]),
            "measured_native_calls": float(c_native_eval.values[index]),
            "measured_reprepare_calls": float(c_aligned_eval.values[index]),
            "classical_over_quantum": float(ratios[index]),
            "native_misaligned_reference": float(native_reference[index]),
            "repair_survival_factor": float(survival[index]),
        }
        for index, error in enumerate(target_errors)
    ]
    method_rows: list[dict[str, Any]] = []
    for fit in (coherent_fit, control_fit, classical_fit):
        for calls, error in zip(fit["calls"], fit["errors"], strict=True):
            method_rows.append(
                {
                    "method": fit["method"],
                    "state_preparation_oracle_calls": float(calls),
                    "mean_reduced_downstream_infidelity": float(error),
                    "fit_error_slope": fit["error_slope"],
                    "fit_precision_exponent": fit["precision_exponent"],
                    "fit_r2_loglog": fit["r2_loglog"],
                }
            )
    geometry_view = [
        {
            key: row[key]
            for key in (
                "task",
                "gauge_profile",
                "gauge_amplitude",
                "method",
                "axis_drift_deg",
                "coordinate_rmse",
                "downstream_infidelity",
                "eigengap",
            )
        }
        for row in geometry_rows
    ]
    register_view = [
        {
            key: row[key]
            for key in (
                "task",
                "phase_bits",
                "magnitude_bits",
                "state_axis_rmse",
                "register_internal_abs_error",
                "coherent_infidelity",
                "downstream_error_bound",
            )
        }
        for row in register_rows
    ]
    summary_row = {
        "claim_id": claim_id,
        "representative_error": representative_error,
        "representative_coherent_calls": float(q_eval.values[representative_index]),
        "representative_measured_native_calls": float(c_native_eval.values[representative_index]),
        "representative_measured_reprepare_calls": float(
            c_aligned_eval.values[representative_index]
        ),
        "representative_classical_over_quantum": representative_ratio,
        "coherent_error_slope": coherent_fit["error_slope"],
        "measured_error_slope": classical_fit["error_slope"],
        "coherent_precision_exponent": coherent_fit["precision_exponent"],
        "measured_precision_exponent": classical_fit["precision_exponent"],
        "coherent_fit_r2": coherent_fit["r2_loglog"],
        "measured_fit_r2": classical_fit["r2_loglog"],
        "coherent_choi_negativity": coherent_negativity,
        "measured_choi_negativity": measured_negativity,
        "coherent_choi_purity": coherent_purity,
        "measured_choi_purity": measured_purity,
        "minimum_state_fidelity": float(interface_summary["minimum_state_fidelity"]),
        "minimum_signed_zero_probability": float(
            interface_summary["minimum_signed_zero_probability"]
        ),
        "anf_full_compiled_cx": float(interface_summary["recommended"]["anf_full_compiled_cx"]),
        "full_compiled_cx_reduction": float(
            interface_summary["recommended"]["full_compiled_cx_reduction"]
        ),
        "maximum_quotient_axis_drift_deg": float(
            benchmark_summary["gauge_stress"]["maximum_quotient_axis_drift_deg"]
        ),
        "median_raw_axis_drift_deg": float(
            benchmark_summary["gauge_stress"]["median_raw_axis_drift_deg"]
        ),
    }
    prefix = project.case("qru").relative_to(project.root).as_posix()
    views = {
        f"{prefix}/summary.csv": [summary_row],
        f"{prefix}/precision_cost.csv": precision_rows,
        f"{prefix}/coherence_methods.csv": method_rows,
        f"{prefix}/features.csv": _aggregate_feature_rows(feature_rows),
        f"{prefix}/geometry.csv": geometry_view,
        f"{prefix}/register.csv": register_view,
    }

    claim = ScientificClaim(
        claim_id=claim_id,
        case_family="QRU",
        task=task_id,
        scientific_question=(
            "Can an output-type mismatch between a coherent QRU and a classical measure-estimate baseline be repaired explicitly, while separating reduced-state utility from channel-level coherence?"
        ),
        quantum_model=quantum_model,
        classical_candidates=(candidate,),
        baseline_set_scope=BaselineSetScope.DECLARED_SUBSET,
        problem_size_scope=ProblemSizeScope.FINITE_GRID,
        policy_id=policy.policy_id,
        parameter_scope={
            "varied": ["target downstream infidelity epsilon"],
            "fixed": [
                "committed task ensemble",
                f"oracle-call fit domain [{minimum_calls}, {maximum_calls}]",
                "one fresh re-preparation call per downstream use",
            ],
            "representative_error": representative_error,
            "fit_domain": [minimum_calls, maximum_calls],
        },
        finite_evidence=ProofTuple.empirical(
            representative_ratio,
            target="finite_empirical_repaired_baseline_ratio",
            relation="declared_empirical_fit_only",
        ),
        global_evidence=ProofTuple.empirical(
            representative_ratio,
            target="declared_empirical_fit_ratio",
            relation="declared_scenario_only",
        ),
        finite_status=finite_status(representative_ratio, candidate.pairwise_evidence),
        asymptotic_status="no_asymptotic_advantage_claim_from_empirical_fit",
        representative_N=float(inverse_errors[representative_index]),
        minimizing_baseline=baseline_spec.baseline_id,
        quantum_cost=as_tuple(q_eval.values),
        raa_series=as_tuple(ratios),
        native_advantage_series=as_tuple(native_reference),
        survival_series=as_tuple(survival),
        problem_sizes=as_tuple(inverse_errors),
        diagnostics={
            "ordered_path_contributions": ordered_contributions(report, representative_index),
            "isolated_fragility": {
                "output_repair": float(
                    np.log(
                        c_aligned_eval.values[representative_index]
                        / c_native_eval.values[representative_index]
                    )
                ),
                "interpretation": "secondary_one_factor_diagnostic",
            },
            "dominant_isolated_dimension": "output",
            "dominant_isolated_rho": float(
                -np.log(
                    c_aligned_eval.values[representative_index]
                    / c_native_eval.values[representative_index]
                )
            ),
            "empirical_fits": {
                "coherent": {
                    key: value
                    for key, value in coherent_fit.items()
                    if key not in {"calls", "errors"}
                },
                "measured": {
                    key: value
                    for key, value in classical_fit.items()
                    if key not in {"calls", "errors"}
                },
                "coherent_control": {
                    key: value
                    for key, value in control_fit.items()
                    if key not in {"calls", "errors"}
                },
            },
            "coherence_witness": {
                "coherent_choi_negativity": coherent_negativity,
                "measured_choi_negativity": measured_negativity,
                "coherent_choi_purity": coherent_purity,
                "measured_choi_purity": measured_purity,
                "scope": "readout channel benchmark; exact numerical channel diagnostic, not a complexity ratio",
            },
            "interface_resources": interface_summary["recommended"],
            "gauge_stress": benchmark_summary["gauge_stress"],
            "no_asymptotic_advantage_claim": True,
        },
        resource_mode=ResourceComparisonMode.SCALARIZED,
        scalarization_policy=scalarization,
        assumptions=(
            "The reduced downstream-state utility is matched after classical estimation and re-preparation.",
            "The re-prepared baseline is not equivalent to the coherent channel because it destroys branch coherence.",
            "The empirical interpolation is used only inside the observed call range and configured target-error interval.",
        ),
        domains=(
            f"{error_min} <= epsilon <= {error_max}",
            f"{minimum_calls} <= state-preparation calls <= {maximum_calls}",
            "committed synthetic QRU task ensemble",
        ),
        citations=CITATIONS,
        source_hashes=source_hashes(
            project,
            ("configs/qru.json", "configs/baselines.json"),
            "src/qmaudit/studies/qru.py",
            extra_paths=(
                str(feature_path.relative_to(project.root)),
                str(geometry_path.relative_to(project.root)),
                str(coherence_path.relative_to(project.root)),
                str(register_path.relative_to(project.root)),
                str(interface_path.relative_to(project.root)),
                str(benchmark_path.relative_to(project.root)),
                "src/qru_registerization/coherent_register.py",
                "src/qru_registerization/quaternion_geometry.py",
                "src/qru_registerization/fixed_point.py",
            ),
        ),
        permitted_conclusions=(
            "the output mismatch is repaired by an executed measure-estimate-reprepare route",
            "the coherent and repaired baselines are comparable for reduced downstream-state infidelity on the declared finite domain",
            "the coherent route preserves a channel-level coherence witness that measure-and-reprepare destroys",
            "no global or asymptotic quantum-advantage claim follows from the empirical fit",
        ),
        baseline_search=search,
        lineage=ClaimLineage(
            source_claim_id=None,
            derivation_type="constructive_output_interface_repair",
            utility_target="reduced signed downstream-control state",
            quantum_transform=(),
            classical_transform=(output_edge.conversion_id, access_edge.conversion_id),
            preserves_original_claim=False,
        ),
    )
    return StudyResult((claim,), views)
