from __future__ import annotations

from .enums import (
    BaselineSetScope,
    CertificationDirection,
    ClaimStatus,
    ProblemSizeScope,
    RatioEvidence,
)


def classify_claim_status(
    *,
    ratio_evidence: RatioEvidence | str,
    baseline_set_scope: BaselineSetScope | str,
    problem_size_scope: ProblemSizeScope | str,
    admissible: bool = True,
    theorem_class: bool = False,
    global_raa_relation: str | None = None,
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
    relation = global_raa_relation or ratio.value
    if ratio is RatioEvidence.EXACT and relation == "exact":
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
    baseline_set_scope: BaselineSetScope | str = BaselineSetScope.COMPLETE_UNDER_DECLARED_MODEL,
    global_raa_relation: str | None = None,
) -> CertificationDirection:
    ratio = RatioEvidence.coerce(ratio_evidence)
    scope = BaselineSetScope.coerce(baseline_set_scope)
    relation = global_raa_relation or ratio.value
    if scope is BaselineSetScope.EMPTY or ratio is RatioEvidence.UNDEFINED:
        return CertificationDirection.UNDEFINED
    if ratio in {RatioEvidence.STYLIZED_ESTIMATE, RatioEvidence.EMPIRICAL_ESTIMATE}:
        return CertificationDirection.DECLARED_SCENARIO_ONLY
    if ratio is RatioEvidence.INDETERMINATE:
        return CertificationDirection.INCONCLUSIVE
    if (
        scope is BaselineSetScope.COMPLETE_UNDER_DECLARED_MODEL
        and ratio_lower is not None
        and ratio_lower > 1.0
    ):
        return CertificationDirection.QUANTUM_CERTIFIED
    if ratio_upper is not None and ratio_upper < 1.0:
        return CertificationDirection.CLASSICAL_CERTIFIED
    if (
        ratio is RatioEvidence.EXACT
        and ratio_point is not None
        and scope is BaselineSetScope.COMPLETE_UNDER_DECLARED_MODEL
        and relation == "exact"
    ):
        if ratio_point > 1.0:
            return CertificationDirection.QUANTUM_CERTIFIED
        if ratio_point < 1.0:
            return CertificationDirection.CLASSICAL_CERTIFIED
    return CertificationDirection.INCONCLUSIVE


def validate_claim_record(row: dict) -> None:
    status = ClaimStatus.coerce(row["claim_status"])
    ratio = RatioEvidence.coerce(row["ratio_evidence"])
    scope = BaselineSetScope.coerce(row["baseline_set_scope"])
    direction = CertificationDirection.coerce(row["certification_direction"])
    if ratio is RatioEvidence.STYLIZED_ESTIMATE and status not in {
        ClaimStatus.STYLIZED_SCENARIO,
        ClaimStatus.UNDEFINED,
    }:
        raise ValueError("Stylized ratios cannot be exported as theorem-level or certified claims.")
    if ratio is RatioEvidence.EMPIRICAL_ESTIMATE and status not in {
        ClaimStatus.EMPIRICAL_SCENARIO,
        ClaimStatus.UNDEFINED,
    }:
        raise ValueError(
            "Empirical ratios cannot be exported as theorem-level or certified claims."
        )
    if status is ClaimStatus.THEOREM_CLASS and ratio not in {
        RatioEvidence.UNDEFINED,
        RatioEvidence.EXACT,
    }:
        raise ValueError(
            "Theorem-class claims must be qualitative or exact theorem-level statements, not proxy ratios."
        )
    if (
        scope is BaselineSetScope.DECLARED_SUBSET
        and direction is CertificationDirection.QUANTUM_CERTIFIED
    ):
        raise ValueError(
            "Registry evidence from a declared subset cannot certify global quantum advantage."
        )
    if ratio in {RatioEvidence.STYLIZED_ESTIMATE, RatioEvidence.EMPIRICAL_ESTIMATE} and (
        row.get("L_Pi") not in {None, "", "nan"} or row.get("U_Pi") not in {None, "", "nan"}
    ):
        raise ValueError("Proxy and empirical points cannot populate certified global bounds.")
