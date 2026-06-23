from __future__ import annotations

from dataclasses import dataclass
import math

from .enums import EvidenceType, RatioEvidence


@dataclass(frozen=True)
class EvidenceInterval:
    lower: float | None = None
    upper: float | None = None
    point_estimate: float | None = None
    evidence_type: EvidenceType = EvidenceType.UNDEFINED

    def __post_init__(self) -> None:
        for name in ("lower", "upper", "point_estimate"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and strictly positive when defined.")
        if self.lower is not None and self.upper is not None and self.lower > self.upper:
            raise ValueError("lower cannot exceed upper.")

    @classmethod
    def exact(cls, value: float) -> "EvidenceInterval":
        return cls(lower=value, upper=value, point_estimate=value, evidence_type=EvidenceType.EXACT)

    @classmethod
    def upper_bound(cls, value: float) -> "EvidenceInterval":
        return cls(upper=value, evidence_type=EvidenceType.UPPER_BOUND)

    @classmethod
    def lower_bound(cls, value: float) -> "EvidenceInterval":
        return cls(lower=value, evidence_type=EvidenceType.LOWER_BOUND)

    @classmethod
    def stylized(cls, value: float) -> "EvidenceInterval":
        return cls(point_estimate=value, evidence_type=EvidenceType.STYLIZED_PROXY)


def from_value(value: float | None, evidence_type: EvidenceType | str) -> EvidenceInterval:
    evidence = EvidenceType.coerce(evidence_type)
    if value is None:
        return EvidenceInterval(evidence_type=EvidenceType.UNDEFINED)
    if evidence is EvidenceType.EXACT:
        return EvidenceInterval.exact(value)
    if evidence is EvidenceType.UPPER_BOUND:
        return EvidenceInterval.upper_bound(value)
    if evidence is EvidenceType.LOWER_BOUND:
        return EvidenceInterval.lower_bound(value)
    if evidence is EvidenceType.STYLIZED_PROXY:
        return EvidenceInterval.stylized(value)
    if evidence is EvidenceType.EMPIRICAL:
        return EvidenceInterval(point_estimate=value, evidence_type=EvidenceType.EMPIRICAL)
    return EvidenceInterval(evidence_type=EvidenceType.UNDEFINED)


def ratio_interval(numerator: EvidenceInterval, denominator: EvidenceInterval) -> tuple[EvidenceInterval, RatioEvidence]:
    if numerator.evidence_type is EvidenceType.UNDEFINED or denominator.evidence_type is EvidenceType.UNDEFINED:
        return EvidenceInterval(evidence_type=EvidenceType.UNDEFINED), RatioEvidence.UNDEFINED
    if EvidenceType.STYLIZED_PROXY in {numerator.evidence_type, denominator.evidence_type}:
        point = None
        if numerator.point_estimate is not None and denominator.point_estimate is not None:
            point = numerator.point_estimate / denominator.point_estimate
        return EvidenceInterval(point_estimate=point, evidence_type=EvidenceType.STYLIZED_PROXY), RatioEvidence.STYLIZED_ESTIMATE
    if EvidenceType.EMPIRICAL in {numerator.evidence_type, denominator.evidence_type}:
        point = None
        if numerator.point_estimate is not None and denominator.point_estimate is not None:
            point = numerator.point_estimate / denominator.point_estimate
        return EvidenceInterval(point_estimate=point, evidence_type=EvidenceType.EMPIRICAL), RatioEvidence.EMPIRICAL_ESTIMATE
    lower = numerator.lower / denominator.upper if numerator.lower is not None and denominator.upper is not None else None
    upper = numerator.upper / denominator.lower if numerator.upper is not None and denominator.lower is not None else None
    if lower is not None and upper is not None and abs(lower - upper) <= 1e-14:
        return EvidenceInterval.exact(lower), RatioEvidence.EXACT
    if upper is not None and lower is None:
        return EvidenceInterval(upper=upper, evidence_type=EvidenceType.UPPER_BOUND), RatioEvidence.UPPER_BOUND
    if lower is not None and upper is None:
        return EvidenceInterval(lower=lower, evidence_type=EvidenceType.LOWER_BOUND), RatioEvidence.LOWER_BOUND
    if lower is not None or upper is not None:
        return EvidenceInterval(lower=lower, upper=upper, evidence_type=EvidenceType.EXACT), RatioEvidence.INDETERMINATE
    return EvidenceInterval(evidence_type=EvidenceType.UNDEFINED), RatioEvidence.INDETERMINATE
