from qmaudit.evidence import EvidenceInterval, ratio_interval
from qmaudit.enums import RatioEvidence


def test_exact_ratio_interval():
    interval, evidence = ratio_interval(EvidenceInterval.exact(6.0), EvidenceInterval.exact(2.0))
    assert evidence is RatioEvidence.EXACT
    assert interval.lower == interval.upper == interval.point_estimate == 3.0


def test_upper_over_lower_is_upper_bound():
    interval, evidence = ratio_interval(EvidenceInterval.upper_bound(6.0), EvidenceInterval.lower_bound(2.0))
    assert evidence is RatioEvidence.UPPER_BOUND
    assert interval.upper == 3.0


def test_stylized_stays_stylized():
    interval, evidence = ratio_interval(EvidenceInterval.stylized(6.0), EvidenceInterval.exact(2.0))
    assert evidence is RatioEvidence.STYLIZED_ESTIMATE
