from qmaudit.claims import classify_claim_status, classify_certification_direction
from qmaudit.enums import BaselineSetScope, ClaimStatus, CertificationDirection, ProblemSizeScope, RatioEvidence


def test_proxy_can_only_be_scenario_status():
    assert classify_claim_status(
        ratio_evidence=RatioEvidence.STYLIZED_ESTIMATE,
        baseline_set_scope=BaselineSetScope.DECLARED_SUBSET,
        problem_size_scope=ProblemSizeScope.FINITE_GRID,
    ) is ClaimStatus.STYLIZED_SCENARIO


def test_empty_admissibility_is_undefined():
    assert classify_claim_status(
        ratio_evidence=RatioEvidence.UNDEFINED,
        baseline_set_scope=BaselineSetScope.EMPTY,
        problem_size_scope=ProblemSizeScope.FINITE_GRID,
        admissible=False,
    ) is ClaimStatus.UNDEFINED


def test_interval_direction_rules():
    assert classify_certification_direction(ratio_lower=2.0, ratio_evidence=RatioEvidence.LOWER_BOUND) is CertificationDirection.QUANTUM_CERTIFIED
    assert classify_certification_direction(ratio_upper=0.5, ratio_evidence=RatioEvidence.UPPER_BOUND) is CertificationDirection.CLASSICAL_CERTIFIED
    assert classify_certification_direction(ratio_upper=2.0, ratio_evidence=RatioEvidence.UPPER_BOUND) is CertificationDirection.INCONCLUSIVE


def test_theorem_class_can_be_qualitative_without_numeric_ratio():
    assert classify_claim_status(
        ratio_evidence=RatioEvidence.UNDEFINED,
        baseline_set_scope=BaselineSetScope.DECLARED_SUBSET,
        problem_size_scope=ProblemSizeScope.ANALYTIC,
        theorem_class=True,
    ) is ClaimStatus.THEOREM_CLASS
