from __future__ import annotations

import json
import math
from fractions import Fraction
from typing import Any

from .configuration import ConfigRegistry
from .constants import SCHEMA_VERSION
from .io import read_csv, write_json, write_text
from .project import ProjectPaths


def _float(value: str | float | int) -> float:
    return float(value)


def _format_number(value: float, *, digits: int = 4) -> str:
    if value == 0:
        return "0"
    absolute = abs(value)
    if absolute < 1e-3 or absolute >= 1e6:
        exponent = math.floor(math.log10(absolute))
        coefficient = value / (10**exponent)
        return rf"{coefficient:.{digits}g}\times 10^{{{exponent}}}"
    return f"{value:.{digits}g}"


def _format_rational(value: float, *, max_denominator: int = 64) -> str:
    fraction = Fraction(value).limit_denominator(max_denominator)
    if abs(float(fraction) - value) > 1e-12:
        return _format_number(value)
    if fraction.denominator == 1:
        return str(fraction.numerator)
    return rf"{fraction.numerator}/{fraction.denominator}"


def _macro(name: str, latex_value: str) -> str:
    return rf"\newcommand{{\{name}}}{{{latex_value}}}"


def _publication_values(project: ProjectPaths) -> list[dict[str, Any]]:
    data = project.root / "experiments" / "aligned_evidence" / "results"
    stress_path = data / "stress_test.csv"
    stress = {row["method"]: row for row in read_csv(stress_path)}
    old = stress["precedence minimum"]
    endpoint = stress["endpoint propagation"]
    workload_path = data / "workload.csv"
    workload = {(row["distinct"], row["epochs"]): row for row in read_csv(workload_path)}
    three_epochs = workload["128", "3"]
    four_epochs = workload["128", "4"]
    parity_path = data / "workload_crossover.json"
    parity = json.loads(parity_path.read_text(encoding="utf-8"))["distinct_solves_per_epoch"]

    def value(name, raw, latex, path, row):
        return {
            "macro": name,
            "latex": latex,
            "raw": raw,
            "source": f"{path.relative_to(project.root).as_posix()}#{row}",
            "claim_id": "",
        }

    decisions = int(endpoint["valid_classical"]) + int(endpoint["valid_quantum"])
    counts = (
        ("EvidenceCases", endpoint, "evaluations"),
        ("PrecedenceWrongQuantum", old, "false_quantum"),
        ("PrecedenceInvalidLower", old, "invalid_lower"),
        ("EndpointClassical", endpoint, "valid_classical"),
        ("EndpointQuantum", endpoint, "valid_quantum"),
    )
    return [
        *(
            value(name, int(row[key]), f"{int(row[key]):,}", stress_path, f"{row['method']}/{key}")
            for name, row, key in counts
        ),
        value(
            "EndpointDecisions",
            decisions,
            f"{decisions:,}",
            stress_path,
            "endpoint propagation/valid_classical+valid_quantum",
        ),
        value("WorkloadParity", parity, f"{parity:.2f}", parity_path, "distinct_solves_per_epoch"),
        *(
            value(
                name,
                float(row["classical_over_quantum"]),
                f"{float(row['classical_over_quantum']):.4f}",
                workload_path,
                f"distinct=128/epochs={row['epochs']}",
            )
            for name, row in (
                ("WorkloadThreeEpochRatio", three_epochs),
                ("WorkloadFourEpochRatio", four_epochs),
            )
        ),
        value(
            "WorkloadCacheMargin",
            abs(float(four_epochs["quantum_cache_cost_margin_per_request"])),
            f"{abs(float(four_epochs['quantum_cache_cost_margin_per_request'])):.0f}",
            workload_path,
            "distinct=128/epochs=4/quantum_cache_cost_margin_per_request",
        ),
        *_matched_pricing_values(project),
    ]


def _matched_pricing_values(project: ProjectPaths) -> list[dict[str, Any]]:
    source = "experiments/matched_pricing/results/summary.json"
    summary = json.loads((project.root / source).read_text(encoding="utf-8"))
    classical = "classical/certified_method"
    refined = "classical/verification_only/interval_usd"
    quantum = "logical_resources"
    clean = "exploratory_clean_auxiliary/logical_resources"
    guarantee = "quantum_guarantee_ideal_logical_model"
    paths = (
        ("PriceClassicalCells", f"{classical}/cells", "integer"),
        ("PriceClassicalRadius", f"{classical}/error_upper_usd", "upper"),
        ("PriceClassicalMs", f"{classical}/median_time_s", "milliseconds"),
        ("PriceReferenceLo", f"{refined}/0", "lower"),
        ("PriceReferenceHi", f"{refined}/1", "upper"),
        ("PriceQuantumCells", "quantum_representation/slots", "integer"),
        ("PriceRepresentationRadius", "quantum_representation/continuum_bias_upper_usd", "upper"),
        (
            "PriceQuantumRadius",
            f"{guarantee}/combined_radius_usd_using_full_numeric_allowance",
            "upper",
        ),
        ("PriceQuantumSuccess", f"{guarantee}/median_failure_upper", "success"),
        ("PricePhaseBits", f"{quantum}/phase_bits", "integer"),
        ("PriceShots", f"{quantum}/shots", "integer"),
        ("PricePlainQubits", f"{quantum}/logical_qubits", "integer"),
        ("PriceCleanQubits", f"{clean}/logical_qubits", "integer"),
        ("PricePlainCX", f"{quantum}/cx_total_all_shots", "integer"),
        ("PriceCleanCX", f"{clean}/cx_total_all_shots", "integer"),
        ("PriceSetupMs", f"{clean}/cold_table_build_cpu_s", "milliseconds"),
        ("PriceCompileMs", f"{clean}/cold_circuit_build_and_compile_cpu_s", "milliseconds"),
        ("PriceCleanDepth", f"{clean}/cx_depth_per_shot", "integer"),
        ("PriceCXReduction", "exploratory_clean_auxiliary/cx_count_reduction_fraction", "percent"),
        (
            "PriceWarmThreshold",
            "exploratory_clean_auxiliary/necessary_cx_layer_latency_ns_to_beat_cpu_median",
            "two_decimals",
        ),
    )
    render = {
        "integer": lambda x: f"{int(x):,}",
        "upper": lambda x: f"{math.ceil(x * 1e5) / 1e5:.5f}",
        "lower": lambda x: f"{math.floor(x * 1e5) / 1e5:.5f}",
        "milliseconds": lambda x: f"{x * 1e3:.2f}",
        "success": lambda x: f"{math.floor((1 - x) * 1e5) / 1e3:.3f}",
        "percent": lambda x: f"{100 * x:.1f}",
        "two_decimals": lambda x: f"{x:.2f}",
    }
    values = []
    for name, path, style in paths:
        raw = summary
        for key in path.split("/"):
            raw = raw[int(key)] if isinstance(raw, list) else raw[key]
        values.append(
            {
                "macro": name,
                "raw": raw,
                "latex": render[style](raw),
                "source": f"{source}#/{path}",
                "claim_id": "",
            }
        )
    return values


def generate_scientific_macros(project: ProjectPaths, configs: ConfigRegistry) -> dict[str, Any]:
    grid = configs.get("grover.json", consumer="generate_scientific_macros")
    rec_cfg = configs.get("recommendation.json", consumer="generate_scientific_macros")
    qru_cfg = configs.get("qru.json", consumer="generate_scientific_macros")
    release_cfg = configs.get("release.json", consumer="generate_scientific_macros")
    grover_build_cfg = configs.get(
        "grover/asymmetric_oracle_build.json", consumer="generate_scientific_macros"
    )

    grover_examples = {
        row["example_id"]: row for row in read_csv(project.case("grover") / "numeric_examples.csv")
    }
    grover_summary = {
        row["scenario_id"]: row for row in read_csv(project.case("grover") / "summary.csv")
    }
    claims = {row["claim_id"]: row for row in read_csv(project.audit / "claims.csv")}
    rec_last = read_csv(project.case("recommendation") / "curves.csv")[-1]
    qru_summary = read_csv(project.case("qru") / "summary.csv")[0]
    candidate_certificates = read_csv(project.audit / "candidate_certificates.csv")
    conditional_extrema = read_csv(project.audit / "conditional_fragility_extrema.csv")
    conditional_status = {
        row["claim_id"]: row
        for row in read_csv(project.audit / "conditional_sensitivity_status.csv")
    }
    resource_status = read_csv(project.audit / "resource_claim_status.csv")
    proof_obligations = json.loads(
        (project.audit / "proof_obligations.json").read_text(encoding="utf-8")
    )
    proof_summary = proof_obligations["summary"]
    axis_orientation = proof_obligations["qru_axis_orientation"]

    admitted_candidates = sum(
        row["decision"] in {"admitted_direct", "admitted_after_conversion"}
        for row in candidate_certificates
    )
    rejected_candidates = sum(row["decision"] == "rejected" for row in candidate_certificates)
    maximum_context_spread = max(
        (abs(_float(row["maximum_order_context_spread_over_grid"])) for row in conditional_extrema),
        default=0.0,
    )
    grover_coalitions = conditional_status["grover:black_box_shared"]
    qram_claims = sum(row["idealized_qram_present"] == "True" for row in resource_status)

    crossover = _float(grover_summary["amortized_oracle_build"]["largest_finite_crossover_N"])
    values: list[dict[str, Any]] = [
        {
            "macro": "ArtifactURL",
            "latex": str(release_cfg["artifact_url"]),
            "raw": str(release_cfg["artifact_url"]),
            "source": "configs/release.json#/artifact_url",
            "claim_id": "",
        },
        {
            "macro": "CandidateCertificateCount",
            "latex": str(len(candidate_certificates)),
            "raw": len(candidate_certificates),
            "source": "outputs/audit/candidate_certificates.csv#rows",
            "claim_id": "",
        },
        {
            "macro": "CandidateAdmittedCount",
            "latex": str(admitted_candidates),
            "raw": admitted_candidates,
            "source": "outputs/audit/candidate_certificates.csv#decision/admitted",
            "claim_id": "",
        },
        {
            "macro": "CandidateRejectedCount",
            "latex": str(rejected_candidates),
            "raw": rejected_candidates,
            "source": "outputs/audit/candidate_certificates.csv#decision/rejected",
            "claim_id": "",
        },
        {
            "macro": "ConditionalMaxSpread",
            "latex": _format_number(maximum_context_spread, digits=3),
            "raw": maximum_context_spread,
            "source": "outputs/audit/conditional_fragility_extrema.csv#maximum_order_context_spread_over_grid",
            "claim_id": "",
        },
        {
            "macro": "GroverValidCoalitions",
            "latex": str(int(grover_coalitions["valid_coalition_count"])),
            "raw": int(grover_coalitions["valid_coalition_count"]),
            "source": "outputs/audit/conditional_sensitivity_status.csv#grover:black_box_shared/valid_coalition_count",
            "claim_id": "grover:black_box_shared",
        },
        {
            "macro": "GroverInvalidCoalitions",
            "latex": str(int(grover_coalitions["invalid_coalition_count"])),
            "raw": int(grover_coalitions["invalid_coalition_count"]),
            "source": "outputs/audit/conditional_sensitivity_status.csv#grover:black_box_shared/invalid_coalition_count",
            "claim_id": "grover:black_box_shared",
        },
        {
            "macro": "IdealizedQRAMClaimCount",
            "latex": str(qram_claims),
            "raw": qram_claims,
            "source": "outputs/audit/resource_claim_status.csv#idealized_qram_present",
            "claim_id": "",
        },
        {
            "macro": "AlignmentSoundnessCertificateCount",
            "latex": str(int(proof_summary["alignment_certificate_count"])),
            "raw": int(proof_summary["alignment_certificate_count"]),
            "source": "outputs/audit/proof_obligations.json#/summary/alignment_certificate_count",
            "claim_id": "",
        },
        {
            "macro": "AlignmentTransportRelativeResidual",
            "latex": _format_number(
                float(proof_summary["maximum_transport_relative_residual"]), digits=3
            ),
            "raw": float(proof_summary["maximum_transport_relative_residual"]),
            "source": "outputs/audit/proof_obligations.json#/summary/maximum_transport_relative_residual",
            "claim_id": "",
        },
        {
            "macro": "QRUOrientationEigengap",
            "latex": _format_number(float(axis_orientation["quotient_eigengap"]), digits=3),
            "raw": float(axis_orientation["quotient_eigengap"]),
            "source": "outputs/audit/proof_obligations.json#/qru_axis_orientation/quotient_eigengap",
            "claim_id": "qru:coherent_interface_repair",
        },
        {
            "macro": "QRUOrientationPivotMargin",
            "latex": _format_number(float(axis_orientation["pivot_margin"]), digits=3),
            "raw": float(axis_orientation["pivot_margin"]),
            "source": "outputs/audit/proof_obligations.json#/qru_axis_orientation/pivot_margin",
            "claim_id": "qru:coherent_interface_repair",
        },
        {
            "macro": "QRUTailGridCount",
            "latex": str(int(proof_summary["qru_tail_grid_count"])),
            "raw": int(proof_summary["qru_tail_grid_count"]),
            "source": "outputs/audit/proof_obligations.json#/summary/qru_tail_grid_count",
            "claim_id": "qru:coherent_interface_repair",
        },
        {
            "macro": "QRUMaxTailBound",
            "latex": _format_number(float(proof_summary["maximum_qru_tail_bound"]), digits=3),
            "raw": float(proof_summary["maximum_qru_tail_bound"]),
            "source": "outputs/audit/proof_obligations.json#/summary/maximum_qru_tail_bound",
            "claim_id": "qru:coherent_interface_repair",
        },
        {
            "macro": "QRUMaxRMSBranchError",
            "latex": _format_number(float(proof_summary["maximum_qru_rms_branch_error"]), digits=3),
            "raw": float(proof_summary["maximum_qru_rms_branch_error"]),
            "source": "outputs/audit/proof_obligations.json#/summary/maximum_qru_rms_branch_error",
            "claim_id": "qru:coherent_interface_repair",
        },
        {
            "macro": "GroverReferenceSize",
            "latex": rf"2^{{{int(grid['audit_log2_max'])}}}",
            "raw": 2 ** int(grid["audit_log2_max"]),
            "source": "configs/grover.json#/audit_log2_max",
            "claim_id": "grover:asymmetric_oracle_build",
        },
        {
            "macro": "GroverBlackBoxRatio",
            "latex": _format_number(_float(claims["grover:black_box_shared"]["raa"])),
            "raw": _float(claims["grover:black_box_shared"]["raa"]),
            "source": "outputs/audit/claims.csv#grover:black_box_shared/raa",
            "claim_id": "grover:black_box_shared",
        },
        {
            "macro": "GroverOneShotRatio",
            "latex": _format_number(_float(claims["grover:asymmetric_oracle_build"]["raa"])),
            "raw": _float(claims["grover:asymmetric_oracle_build"]["raa"]),
            "source": "outputs/audit/claims.csv#grover:asymmetric_oracle_build/raa",
            "claim_id": "grover:asymmetric_oracle_build",
        },
        {
            "macro": "GroverAmortizedRatio",
            "latex": _format_number(_float(claims["grover:amortized_oracle_build"]["raa"])),
            "raw": _float(claims["grover:amortized_oracle_build"]["raa"]),
            "source": "outputs/audit/claims.csv#grover:amortized_oracle_build/raa",
            "claim_id": "grover:amortized_oracle_build",
        },
        {
            "macro": "GroverCrossoverSize",
            "latex": rf"2^{{{round(math.log2(crossover))}}}",
            "raw": crossover,
            "source": "outputs/cases/grover/summary.csv#amortized_oracle_build/largest_finite_crossover_N",
            "claim_id": "grover:amortized_oracle_build",
        },
        {
            "macro": "GroverPreimageBits",
            "latex": str(int(grid["preimage_example_log2_N"])),
            "raw": int(grid["preimage_example_log2_N"]),
            "source": "configs/grover.json#/preimage_example_log2_N",
            "claim_id": "grover:black_box_shared",
        },
        {
            "macro": "GroverBuildAmortizationCount",
            "latex": str(int(grover_examples["compiled_predicate_amortized"]["repetitions_K"])),
            "raw": int(float(grover_examples["compiled_predicate_amortized"]["repetitions_K"])),
            "source": "outputs/cases/grover/numeric_examples.csv#compiled_predicate_amortized/repetitions_K",
            "claim_id": "grover:amortized_oracle_build",
        },
        {
            "macro": "GroverBuildExponent",
            "latex": _format_rational(float(grover_build_cfg["quantum"]["build_exponent"])),
            "raw": float(grover_build_cfg["quantum"]["build_exponent"]),
            "source": "configs/grover/asymmetric_oracle_build.json#/quantum/build_exponent",
            "claim_id": "grover:asymmetric_oracle_build",
        },
        {
            "macro": "HHLSolutionSampleRatio",
            "latex": _format_number(_float(claims["hhl:solution_sample"]["raa"])),
            "raw": _float(claims["hhl:solution_sample"]["raa"]),
            "source": "outputs/audit/claims.csv#hhl:solution_sample/raa",
            "claim_id": "hhl:solution_sample",
        },
        {
            "macro": "HHLObservableRatio",
            "latex": _format_number(_float(claims["hhl:observable"]["raa"]), digits=3),
            "raw": _float(claims["hhl:observable"]["raa"]),
            "source": "outputs/audit/claims.csv#hhl:observable/raa",
            "claim_id": "hhl:observable",
        },
        {
            "macro": "HHLKEntryRatio",
            "latex": _format_number(_float(claims["hhl:k_entry"]["raa"]), digits=3),
            "raw": _float(claims["hhl:k_entry"]["raa"]),
            "source": "outputs/audit/claims.csv#hhl:k_entry/raa",
            "claim_id": "hhl:k_entry",
        },
        {
            "macro": "RecommendationEffectiveDimensionExponent",
            "latex": _format_rational(
                float(rec_cfg["sample_query_classical"]["dimension_power"])
                - float(rec_cfg["quantum"]["dimension_power"])
                + float(rec_cfg["rank_exponent"])
                * (
                    float(rec_cfg["sample_query_classical"]["rank_power"])
                    - float(rec_cfg["quantum"]["rank_power"])
                )
                + float(rec_cfg["precision_exponent"])
                * (
                    float(rec_cfg["sample_query_classical"]["precision_power"])
                    - float(rec_cfg["quantum"]["precision_power"])
                )
            ),
            "raw": (
                float(rec_cfg["sample_query_classical"]["dimension_power"])
                - float(rec_cfg["quantum"]["dimension_power"])
                + float(rec_cfg["rank_exponent"])
                * (
                    float(rec_cfg["sample_query_classical"]["rank_power"])
                    - float(rec_cfg["quantum"]["rank_power"])
                )
                + float(rec_cfg["precision_exponent"])
                * (
                    float(rec_cfg["sample_query_classical"]["precision_power"])
                    - float(rec_cfg["quantum"]["precision_power"])
                )
            ),
            "source": "outputs/release/scientific_summary.json#claims/recommendation:matched_sample_query/parameter_scope/effective_dimension_exponent",
            "claim_id": "recommendation:matched_sample_query",
        },
        {
            "macro": "RecommendationLogPower",
            "latex": _format_rational(float(rec_cfg["quantum"]["log_power"])),
            "raw": float(rec_cfg["quantum"]["log_power"]),
            "source": "configs/recommendation.json#/quantum/log_power",
            "claim_id": "recommendation:matched_sample_query",
        },
        {
            "macro": "RecommendationQuantumRankPower",
            "latex": _format_rational(float(rec_cfg["quantum"]["rank_power"])),
            "raw": float(rec_cfg["quantum"]["rank_power"]),
            "source": "configs/recommendation.json#/quantum/rank_power",
            "claim_id": "recommendation:matched_sample_query",
        },
        {
            "macro": "RecommendationQuantumPrecisionPower",
            "latex": _format_rational(float(rec_cfg["quantum"]["precision_power"])),
            "raw": float(rec_cfg["quantum"]["precision_power"]),
            "source": "configs/recommendation.json#/quantum/precision_power",
            "claim_id": "recommendation:matched_sample_query",
        },
        {
            "macro": "RecommendationClassicalRankPower",
            "latex": _format_rational(float(rec_cfg["sample_query_classical"]["rank_power"])),
            "raw": float(rec_cfg["sample_query_classical"]["rank_power"]),
            "source": "configs/recommendation.json#/sample_query_classical/rank_power",
            "claim_id": "recommendation:matched_sample_query",
        },
        {
            "macro": "RecommendationClassicalPrecisionPower",
            "latex": _format_rational(float(rec_cfg["sample_query_classical"]["precision_power"])),
            "raw": float(rec_cfg["sample_query_classical"]["precision_power"]),
            "source": "configs/recommendation.json#/sample_query_classical/precision_power",
            "claim_id": "recommendation:matched_sample_query",
        },
        {
            "macro": "RecommendationMatchedRatio",
            "latex": _format_number(_float(rec_last["raa_matched_access"])),
            "raw": _float(rec_last["raa_matched_access"]),
            "source": "outputs/cases/recommendation/curves.csv#last/raa_matched_access",
            "claim_id": "recommendation:matched_sample_query",
        },
        {
            "macro": "RecommendationAmortizedRatio",
            "latex": _format_number(_float(rec_last["amortized_shared_build_ratio"])),
            "raw": _float(rec_last["amortized_shared_build_ratio"]),
            "source": "outputs/cases/recommendation/curves.csv#last/amortized_shared_build_ratio",
            "claim_id": "recommendation:shared_build_amortized",
        },
        {
            "macro": "RecommendationOneShotRatio",
            "latex": _format_number(_float(rec_last["one_shot_shared_build_ratio"]), digits=6),
            "raw": _float(rec_last["one_shot_shared_build_ratio"]),
            "source": "outputs/cases/recommendation/curves.csv#last/one_shot_shared_build_ratio",
            "claim_id": "recommendation:shared_build_one_shot",
        },
        {
            "macro": "QRUTargetError",
            "latex": _format_number(float(qru_cfg["precision_grid"]["representative_error"])),
            "raw": float(qru_cfg["precision_grid"]["representative_error"]),
            "source": "configs/qru.json#/precision_grid/representative_error",
            "claim_id": "qru:coherent_interface_repair",
        },
        {
            "macro": "QRUCoherentCalls",
            "latex": _format_number(_float(qru_summary["representative_coherent_calls"]), digits=3),
            "raw": _float(qru_summary["representative_coherent_calls"]),
            "source": "outputs/cases/qru/summary.csv#representative_coherent_calls",
            "claim_id": "qru:coherent_interface_repair",
        },
        {
            "macro": "QRUMeasuredReprepareCalls",
            "latex": _format_number(
                _float(qru_summary["representative_measured_reprepare_calls"]), digits=3
            ),
            "raw": _float(qru_summary["representative_measured_reprepare_calls"]),
            "source": "outputs/cases/qru/summary.csv#representative_measured_reprepare_calls",
            "claim_id": "qru:coherent_interface_repair",
        },
        {
            "macro": "QRUEmpiricalRatio",
            "latex": _format_number(
                _float(qru_summary["representative_classical_over_quantum"]), digits=3
            ),
            "raw": _float(qru_summary["representative_classical_over_quantum"]),
            "source": "outputs/cases/qru/summary.csv#representative_classical_over_quantum",
            "claim_id": "qru:coherent_interface_repair",
        },
        {
            "macro": "QRUCoherentSlope",
            "latex": _format_number(_float(qru_summary["coherent_error_slope"]), digits=3),
            "raw": _float(qru_summary["coherent_error_slope"]),
            "source": "outputs/cases/qru/summary.csv#coherent_error_slope",
            "claim_id": "qru:coherent_interface_repair",
        },
        {
            "macro": "QRUMeasuredSlope",
            "latex": _format_number(_float(qru_summary["measured_error_slope"]), digits=3),
            "raw": _float(qru_summary["measured_error_slope"]),
            "source": "outputs/cases/qru/summary.csv#measured_error_slope",
            "claim_id": "qru:coherent_interface_repair",
        },
        {
            "macro": "QRUCoherentNegativity",
            "latex": _format_number(_float(qru_summary["coherent_choi_negativity"]), digits=3),
            "raw": _float(qru_summary["coherent_choi_negativity"]),
            "source": "outputs/cases/qru/summary.csv#coherent_choi_negativity",
            "claim_id": "qru:coherent_interface_repair",
        },
        {
            "macro": "QRUMeasuredNegativity",
            "latex": _format_number(_float(qru_summary["measured_choi_negativity"]), digits=3),
            "raw": _float(qru_summary["measured_choi_negativity"]),
            "source": "outputs/cases/qru/summary.csv#measured_choi_negativity",
            "claim_id": "qru:coherent_interface_repair",
        },
        {
            "macro": "QRUANFCX",
            "latex": str(round(_float(qru_summary["anf_full_compiled_cx"]))),
            "raw": _float(qru_summary["anf_full_compiled_cx"]),
            "source": "outputs/cases/qru/summary.csv#anf_full_compiled_cx",
            "claim_id": "qru:coherent_interface_repair",
        },
        {
            "macro": "QRUANFCXReduction",
            "latex": _format_number(
                100.0 * _float(qru_summary["full_compiled_cx_reduction"]), digits=3
            ),
            "raw": 100.0 * _float(qru_summary["full_compiled_cx_reduction"]),
            "source": "outputs/cases/qru/summary.csv#full_compiled_cx_reduction",
            "claim_id": "qru:coherent_interface_repair",
        },
    ]
    values.extend(_publication_values(project))
    for file, specs in {
        "simon": [
            ("SimonFloor", "bounds/classical_floor", ",d"),
            ("SimonShots", "bounds/ideal_shots", "d"),
            ("SimonSplit", "cpu/split/calls", ",d"),
            ("SimonSplitMs", "cpu/split/median_ms", ".2f"),
            ("SimonFastMs", "cpu/affine/median_ms", ".3f"),
            ("SimonUpper", "cpu/affine/iid_median_upper_ms", "ceil3"),
            ("SimonRatioUpper", "timing/ratio_upper_iid", "ceil3"),
            ("SimonCriticalGap", "cpu/affine/iid_median_upper_ms", "gap"),
            ("SimonHits", "ideal/success", ",d"),
            ("SimonTrials", "ideal/groups", ",d"),
            ("MiniIdeal", "mini/ideal/success", ",d"),
            ("MiniNoise", "mini/snapshot/success", ",d"),
            ("SimonGap", "timing/serial_gap_only_ms", ".2f"),
            ("SimonShotTime", "timing/model_one_shot_us", ".2f"),
        ],
        "parity_budget": [("ParityRivals", "proof/rivals", ",d")],
        "public_replay": [
            ("OsakaTail", "sensitivity/raw_p", ".4e"),
            ("ArchiveFiles", "stats/simple/files", "d"),
            ("ArchivePass", "stats/simple/enough/243", "d"),
            ("ArchiveFail", "stats/simple/impossible", "d"),
            ("OsakaTrue", "sensitivity/record/violations", "d"),
            ("OsakaRival", "sensitivity/record/rival_violations", "d"),
        ],
        "dense_budget": [("DenseMinimum", "interval/1", "d")],
        "window": [
            ("WindowAtPrice", "points/table/taper", ".4f"),
            ("TaperClean", "resources/1/gates/cx", ",d"),
            ("TaperPlain", "resources/0/gates/cx", ",d"),
            ("TaperExtra", "resources/1/added_cx", "d"),
            ("TaperHits", "hits", ",d"),
            ("TaperRadius", "certificate/price_radius_upper", ".5f"),
        ],
        "fault_tolerant": [
            ("FtPlainSpace", "runs/2/frontier/0/physical", ",d"),
            ("FtCleanSpace", "runs/6/frontier/1/physical", ",d"),
        ],
        "routing": [
            ("RoutePlain", "schedules/0/modeled_seconds_per_shot", ".2f"),
            ("RouteClean", "schedules/1/modeled_seconds_per_shot", ".2f"),
            ("RouteCount", "schedules/1/ecr_per_shot", ",d"),
        ],
        "audit": [("LoadCount", "output/loader_gates/cx", "d")],
    }.items():
        source = f"experiments/contract_checks/results/{file}.json"
        data = json.loads((project.root / source).read_text())
        for name, path, style in specs:
            value = data
            for key in path.split("/"):
                value = value[int(key)] if isinstance(value, list) else value[key]
            latex = (
                f"{math.ceil(1000 * value) / 1000:.3f}"
                if style in {"ceil3", "gap"}
                else format(value, style)
            )
            if style.endswith("e") and "e" in latex:
                mantissa, exp = latex.split("e")
                latex = rf"{mantissa}\times 10^{{{int(exp)}}}"
            if style == "gap":
                latex = f"{math.ceil(1000 * value) / 25:.2f}"
            values.append(
                {
                    "macro": name,
                    "raw": value,
                    "latex": latex,
                    "source": f"{source}#/{path}",
                    "claim_id": "",
                }
            )
    lines = ["% Generated by qmaudit; do not edit."] + [
        _macro(item["macro"], item["latex"]) for item in values
    ]
    write_text(project.generated / "scientific_values.tex", "\n".join(lines))
    payload = {"schema_version": SCHEMA_VERSION, "values": values}
    write_json(project.release / "scientific_values.json", payload)
    return payload


def generate_claim_provenance(project: ProjectPaths, configs: ConfigRegistry) -> dict[str, Any]:
    """Project manuscript anchors and executed claim provenance without manual traces."""
    mapping_cfg = configs.get("manuscript_claims.json", consumer="generate_claim_provenance")
    mappings = {item["claim_id"]: item for item in mapping_cfg["claims"]}
    summary = json.loads((project.release / "scientific_summary.json").read_text(encoding="utf-8"))
    canonical_claims = summary["claims"]
    macro_payload = json.loads(
        (project.release / "scientific_values.json").read_text(encoding="utf-8")
    )
    macros_by_claim: dict[str, list[str]] = {}
    for item in macro_payload["values"]:
        if item["claim_id"]:
            macros_by_claim.setdefault(item["claim_id"], []).append(item["macro"])

    claim_ids = set(canonical_claims)
    if claim_ids != set(mappings):
        missing = sorted(claim_ids - set(mappings))
        extra = sorted(set(mappings) - claim_ids)
        raise RuntimeError(f"Claim provenance mapping mismatch; missing={missing}, extra={extra}")

    rows: list[dict[str, Any]] = []
    for claim_id in sorted(claim_ids):
        claim = canonical_claims[claim_id]
        mapping = mappings[claim_id]
        executed_trace: list[str] = []
        alignment_hashes: list[str] = []
        for candidate in claim["models"]["classical_candidates"]:
            alignment = candidate["admissibility"].get("alignment_result")
            if not alignment:
                continue
            alignment_hashes.append(alignment["alignment_hash"])
            for execution in alignment["conversion_trace"]:
                conversion_id = execution["conversion_id"]
                if conversion_id not in executed_trace:
                    executed_trace.append(conversion_id)
        configured_paths = list(mapping["config_paths"])
        missing_hashes = [
            path
            for path in configured_paths
            if path not in claim["domain_and_provenance"]["source_hashes"]
        ]
        if missing_hashes:
            raise RuntimeError(
                f"Canonical claim {claim_id} is missing source hashes for {missing_hashes}."
            )
        rows.append(
            {
                "claim_id": claim_id,
                "claim_hash": claim["claim_hash"],
                "case_family": claim["case_family"],
                "text_anchor": mapping["text_anchor"],
                "tables": list(mapping["tables"]),
                "figures": list(mapping["figures"]),
                "config_paths": configured_paths,
                "source_hashes": {
                    path: claim["domain_and_provenance"]["source_hashes"][path]
                    for path in configured_paths
                },
                "citations": list(claim["domain_and_provenance"]["citations"]),
                "quantum_model": claim["models"]["quantum"]["model_id"],
                "admitted_classical_models": list(claim["models"]["admitted_candidate_ids"]),
                "rejected_classical_models": list(claim["models"]["rejected_candidate_ids"]),
                "policy": claim["alignment_policy"],
                "evidence_type": claim["evidence"]["global_claim"]["tau"],
                "claim_status": claim["semantics"]["claim_status"],
                "conversion_trace": executed_trace,
                "alignment_hashes": sorted(set(alignment_hashes)),
                "macros": sorted(macros_by_claim.get(claim_id, [])),
            }
        )

    payload = {
        "schema_version": SCHEMA_VERSION,
        "scientific_summary_hash": summary["summary_hash"],
        "claims": rows,
    }
    write_json(project.release / "claim_provenance.json", payload)
    return payload
