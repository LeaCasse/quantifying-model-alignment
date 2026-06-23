from __future__ import annotations

from dataclasses import dataclass

from .enums import (
    BaselineSetScope,
    CertificationDirection,
    ClaimStatus,
    ProblemSizeScope,
    RatioEvidence,
)


@dataclass(frozen=True)
class ClaimRecord:
    claim_target: str
    claim_status: ClaimStatus
    certification_direction: CertificationDirection
    baseline_set_scope: BaselineSetScope
    problem_size_scope: ProblemSizeScope
    ratio_evidence: RatioEvidence


def classify_claim_status(
    *,
    ratio_evidence: RatioEvidence | str,
    baseline_set_scope: BaselineSetScope | str,
    problem_size_scope: ProblemSizeScope | str,
    admissible: bool = True,
    theorem_class: bool = False,
) -> ClaimStatus:
    ratio = RatioEvidence.coerce(ratio_evidence)
    scope = BaselineSetScope.coerce(baseline_set_scope)
    _ = ProblemSizeScope.coerce(problem_size_scope)
    if theorem_class:
        return ClaimStatus.THEOREM_CLASS
    if not admissible or scope is BaselineSetScope.EMPTY or ratio is RatioEvidence.UNDEFINED:
        return ClaimStatus.UNDEFINED
    if ratio is RatioEvidence.STYLIZED_ESTIMATE:
        return ClaimStatus.STYLIZED_SCENARIO
    if ratio is RatioEvidence.EMPIRICAL_ESTIMATE:
        return ClaimStatus.EMPIRICAL_SCENARIO
    if ratio is RatioEvidence.INDETERMINATE:
        return ClaimStatus.INDETERMINATE
    if theorem_class:
        return ClaimStatus.THEOREM_CLASS
    if ratio is RatioEvidence.EXACT and scope is BaselineSetScope.COMPLETE_UNDER_DECLARED_MODEL:
        return ClaimStatus.CERTIFIED_EXACT
    if ratio is RatioEvidence.EXACT and scope is BaselineSetScope.DECLARED_SUBSET:
        return ClaimStatus.MODEL_EXACT_DECLARED_SET
    if ratio is RatioEvidence.UPPER_BOUND:
        return ClaimStatus.CERTIFIED_UPPER_BOUND
    if ratio is RatioEvidence.LOWER_BOUND:
        return ClaimStatus.CERTIFIED_LOWER_BOUND
    return ClaimStatus.INDETERMINATE


def classify_certification_direction(
    *,
    ratio_lower: float | None = None,
    ratio_upper: float | None = None,
    ratio_point: float | None = None,
    ratio_evidence: RatioEvidence | str,
) -> CertificationDirection:
    ratio = RatioEvidence.coerce(ratio_evidence)
    if ratio in {RatioEvidence.UNDEFINED}:
        return CertificationDirection.UNDEFINED
    if ratio in {RatioEvidence.STYLIZED_ESTIMATE, RatioEvidence.EMPIRICAL_ESTIMATE}:
        return CertificationDirection.DECLARED_SCENARIO_ONLY
    if ratio_lower is not None and ratio_lower > 1.0:
        return CertificationDirection.QUANTUM_CERTIFIED
    if ratio_upper is not None and ratio_upper < 1.0:
        return CertificationDirection.CLASSICAL_CERTIFIED
    if ratio is RatioEvidence.EXACT and ratio_point is not None:
        if ratio_point > 1.0:
            return CertificationDirection.QUANTUM_CERTIFIED
        if ratio_point < 1.0:
            return CertificationDirection.CLASSICAL_CERTIFIED
    return CertificationDirection.INCONCLUSIVE


def validate_claim_record(row: dict) -> None:
    status = ClaimStatus.coerce(row["claim_status"])
    ratio = RatioEvidence.coerce(row["ratio_evidence"])
    if ratio is RatioEvidence.STYLIZED_ESTIMATE and status not in {ClaimStatus.STYLIZED_SCENARIO, ClaimStatus.UNDEFINED}:
        raise ValueError("Stylized ratios cannot be exported as theorem-level or certified claims.")
    if ratio is RatioEvidence.EMPIRICAL_ESTIMATE and status not in {ClaimStatus.EMPIRICAL_SCENARIO, ClaimStatus.UNDEFINED}:
        raise ValueError("Empirical ratios cannot be exported as theorem-level or certified claims.")
    if status is ClaimStatus.THEOREM_CLASS and ratio not in {RatioEvidence.UNDEFINED, RatioEvidence.EXACT}:
        raise ValueError("Theorem-class claims must be qualitative or exact theorem-level statements, not proxy ratios.")
