from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .admissibility import assess_admissibility
from .alignment import AlignedModelPair, AlignmentPolicy, FullOutputPolicy, MatchedAccessPolicy, NativeQueryPolicy
from .enums import AccessType, InputType, OracleType, OutputType, ResourceType
from .models import AccuracySpec, ComparisonModel, PreprocessingSpec
from .reporting import write_csv, write_json


@dataclass(frozen=True)
class StrictNativePolicy:
    """Declared-model comparison without semantic conversions.

    This is used only to audit which candidate baselines would be rejected before a
    policy introduces a costed conversion. It intentionally does not repair input,
    oracle, access, or output mismatches.
    """

    policy_id: str = "strict_declared_native"

    def align(self, quantum: ComparisonModel, classical: ComparisonModel) -> AlignedModelPair:
        return AlignedModelPair(
            quantum_native=quantum,
            classical_native=classical,
            quantum_aligned=quantum,
            classical_aligned=classical,
            policy_id=self.policy_id,
            aligned_dimensions=(),
            conversion_trace=(),
        )


@dataclass(frozen=True)
class CandidatePair:
    candidate_id: str
    case_family: str
    quantum: ComparisonModel
    classical: ComparisonModel
    policy: AlignmentPolicy
    expected_role: str


def _model(
    model_id: str,
    *,
    claim_id: str,
    task_id: str,
    input_type: InputType,
    oracle_type: OracleType | None,
    output_type: OutputType,
    access_type: AccessType,
    resources: tuple[ResourceType, ...] = (ResourceType.QUERY,),
    cost_model_id: str | None = None,
) -> ComparisonModel:
    return ComparisonModel(
        model_id=model_id,
        claim_id=claim_id,
        task_id=task_id,
        input_type=input_type,
        oracle_type=oracle_type,
        output_type=output_type,
        access_type=access_type,
        preprocessing=PreprocessingSpec(),
        accuracy=AccuracySpec(epsilon=0.01, delta=0.05),
        resource_types=resources,
        cost_model_id=cost_model_id or f"{model_id}_cost",
    )


def build_candidate_pairs() -> list[CandidatePair]:
    strict = StrictNativePolicy()
    return [
        CandidatePair(
            candidate_id="grover_black_box_shared_admissible",
            case_family="Grover",
            quantum=_model(
                "q_grover_black_box",
                claim_id="grover_search",
                task_id="marked_item_search",
                input_type=InputType.PREDICATE,
                oracle_type=OracleType.PHASE_OR_PREDICATE_ORACLE,
                output_type=OutputType.CLASSICAL_INDEX,
                access_type=AccessType.BLACK_BOX,
            ),
            classical=_model(
                "c_grover_black_box",
                claim_id="grover_search",
                task_id="marked_item_search",
                input_type=InputType.PREDICATE,
                oracle_type=OracleType.PHASE_OR_PREDICATE_ORACLE,
                output_type=OutputType.CLASSICAL_INDEX,
                access_type=AccessType.BLACK_BOX,
            ),
            policy=NativeQueryPolicy(),
            expected_role="admissible_reference",
        ),
        CandidatePair(
            candidate_id="amplitude_state_vs_explicit_vector_rejected",
            case_family="GenericLoading",
            quantum=_model(
                "q_amplitude_state_algorithm",
                claim_id="loading_claim",
                task_id="scalar_estimation",
                input_type=InputType.AMPLITUDE_ENCODED_STATE,
                oracle_type=OracleType.STATE_PREPARATION,
                output_type=OutputType.CLASSICAL_SCALAR,
                access_type=AccessType.BLACK_BOX,
            ),
            classical=_model(
                "c_explicit_vector_baseline",
                claim_id="loading_claim",
                task_id="scalar_estimation",
                input_type=InputType.EXPLICIT_CLASSICAL,
                oracle_type=OracleType.STATE_PREPARATION,
                output_type=OutputType.CLASSICAL_SCALAR,
                access_type=AccessType.BLACK_BOX,
            ),
            policy=strict,
            expected_role="rejected_input_mismatch",
        ),
        CandidatePair(
            candidate_id="block_encoding_vs_sparse_matrix_rejected",
            case_family="HHL",
            quantum=_model(
                "q_block_encoded_linear_system",
                claim_id="hhl_claim",
                task_id="linear_system_solution",
                input_type=InputType.BLOCK_ENCODED_MATRIX,
                oracle_type=OracleType.BLOCK_ENCODING,
                output_type=OutputType.QUANTUM_STATE,
                access_type=AccessType.QUANTUM_ORACLE,
            ),
            classical=_model(
                "c_sparse_explicit_linear_system",
                claim_id="hhl_claim",
                task_id="linear_system_solution",
                input_type=InputType.SPARSE_CLASSICAL,
                oracle_type=OracleType.SPARSE_MATRIX_ORACLE,
                output_type=OutputType.QUANTUM_STATE,
                access_type=AccessType.QUANTUM_ORACLE,
            ),
            policy=strict,
            expected_role="rejected_input_oracle_mismatch",
        ),
        CandidatePair(
            candidate_id="phase_oracle_vs_boolean_predicate_rejected",
            case_family="Grover",
            quantum=_model(
                "q_phase_oracle_search",
                claim_id="oracle_claim",
                task_id="marked_item_search",
                input_type=InputType.PREDICATE,
                oracle_type=OracleType.PHASE_ORACLE,
                output_type=OutputType.CLASSICAL_INDEX,
                access_type=AccessType.BLACK_BOX,
            ),
            classical=_model(
                "c_boolean_predicate_search",
                claim_id="oracle_claim",
                task_id="marked_item_search",
                input_type=InputType.PREDICATE,
                oracle_type=OracleType.BOOLEAN_PREDICATE,
                output_type=OutputType.CLASSICAL_INDEX,
                access_type=AccessType.BLACK_BOX,
            ),
            policy=strict,
            expected_role="rejected_oracle_mismatch",
        ),
        CandidatePair(
            candidate_id="explicit_scan_vs_sample_query_rejected",
            case_family="Recommendation",
            quantum=_model(
                "q_structured_recommendation_access",
                claim_id="recommendation_claim",
                task_id="recommendation_sample",
                input_type=InputType.SAMPLE_QUERY_STRUCTURE,
                oracle_type=OracleType.SAMPLE_QUERY_ORACLE,
                output_type=OutputType.SAMPLE,
                access_type=AccessType.SAMPLE_QUERY,
            ),
            classical=_model(
                "c_explicit_matrix_scan",
                claim_id="recommendation_claim",
                task_id="recommendation_sample",
                input_type=InputType.EXPLICIT_CLASSICAL,
                oracle_type=OracleType.NONE,
                output_type=OutputType.SAMPLE,
                access_type=AccessType.EXPLICIT,
            ),
            policy=strict,
            expected_role="rejected_access_input_oracle_mismatch",
        ),
        CandidatePair(
            candidate_id="matched_sample_query_baseline_admissible",
            case_family="Recommendation",
            quantum=_model(
                "q_sample_query_recommendation",
                claim_id="recommendation_claim",
                task_id="recommendation_sample",
                input_type=InputType.SAMPLE_QUERY_STRUCTURE,
                oracle_type=OracleType.SAMPLE_QUERY_ORACLE,
                output_type=OutputType.SAMPLE,
                access_type=AccessType.SAMPLE_QUERY,
            ),
            classical=_model(
                "c_quantum_inspired_sample_query",
                claim_id="recommendation_claim",
                task_id="recommendation_sample",
                input_type=InputType.SAMPLE_QUERY_STRUCTURE,
                oracle_type=OracleType.SAMPLE_QUERY_ORACLE,
                output_type=OutputType.SAMPLE,
                access_type=AccessType.SAMPLE_QUERY,
            ),
            policy=MatchedAccessPolicy(AccessType.SAMPLE_QUERY),
            expected_role="admissible_matched_access",
        ),
        CandidatePair(
            candidate_id="hhl_state_to_full_vector_output_conversion",
            case_family="HHL",
            quantum=_model(
                "q_hhl_state_output",
                claim_id="hhl_full_output_claim",
                task_id="recover_full_classical_solution",
                input_type=InputType.SPARSE_SPD_LINEAR_SYSTEM,
                oracle_type=OracleType.SPARSE_MATRIX_ORACLE,
                output_type=OutputType.QUANTUM_STATE,
                access_type=AccessType.RANDOM_ACCESS,
                resources=(ResourceType.WALL_TIME,),
            ),
            classical=_model(
                "c_full_vector_solver",
                claim_id="hhl_full_output_claim",
                task_id="recover_full_classical_solution",
                input_type=InputType.SPARSE_SPD_LINEAR_SYSTEM,
                oracle_type=OracleType.SPARSE_MATRIX_ORACLE,
                output_type=OutputType.CLASSICAL_VECTOR,
                access_type=AccessType.RANDOM_ACCESS,
                resources=(ResourceType.WALL_TIME,),
            ),
            policy=FullOutputPolicy(),
            expected_role="admissible_output_conversion_with_lower_bound_edge",
        ),
    ]


def build_admissibility_candidate_tables() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    candidate_rows: list[dict[str, str]] = []
    rejection_rows: list[dict[str, str]] = []
    for candidate in build_candidate_pairs():
        report = assess_admissibility(candidate.quantum, candidate.classical, candidate.policy)
        conversion_ids = ""
        if report.aligned_pair is not None:
            conversion_ids = ";".join(edge.conversion_id for edge in report.aligned_pair.conversion_trace)
        violation_dimensions = ";".join(v.dimension for v in report.violations)
        candidate_rows.append({
            "candidate_id": candidate.candidate_id,
            "case_family": candidate.case_family,
            "quantum_model_id": candidate.quantum.model_id,
            "classical_model_id": candidate.classical.model_id,
            "policy_id": candidate.policy.policy_id,
            "admissible": str(report.admissible).lower(),
            "expected_role": candidate.expected_role,
            "violation_count": str(len(report.violations)),
            "violation_dimensions": violation_dimensions,
            "conversion_ids": conversion_ids,
        })
        for violation in report.violations:
            row = violation.to_row(
                quantum_model_id=candidate.quantum.model_id,
                classical_model_id=candidate.classical.model_id,
                policy_id=candidate.policy.policy_id,
            )
            row["candidate_id"] = candidate.candidate_id
            row["case_family"] = candidate.case_family
            row["expected_role"] = candidate.expected_role
            rejection_rows.append(row)
    return candidate_rows, rejection_rows


def export_admissibility_candidate_tables(outputs_root: Path) -> None:
    candidates, rejections = build_admissibility_candidate_tables()
    write_csv(outputs_root / "tables" / "admissibility_candidates.csv", candidates)
    write_csv(outputs_root / "tables" / "admissibility_rejections.csv", rejections)
    write_json(outputs_root / "reports" / "admissibility_candidates.json", {"rows": candidates})
    write_json(outputs_root / "reports" / "admissibility_rejections.json", {"rows": rejections})
