"""Typed model-alignment audits for quantum-advantage claims."""

from .admissibility import (
    AdmissibilityReport,
    AdmissibilityViolation,
    assess_admissibility,
)
from .alignment import (
    EndToEndPolicy,
    FullOutputPolicy,
    MatchedAccessPolicy,
    NativeQueryPolicy,
)
from .audit import (
    RAAResult,
    aggregate_aligned_ratios,
    aligned_advantage,
    aligned_power_exponent,
    evaluate_raa_result,
    infer_ratio_evidence,
    joint_penalty,
    native_advantage,
    robust_aligned_advantage,
    survival_factor,
)
from .cost_registry import CostEvaluation, CostRegistry, build_default_cost_registry
from .enums import (
    AccessType,
    BaselineSetScope,
    ClaimStatus,
    EvidenceType,
    OutputType,
    ProblemSizeScope,
    RatioEvidence,
    ResourceType,
)
from .models import AccuracySpec, ComparisonModel, PreprocessingSpec

__all__ = [
    "AccessType",
    "AccuracySpec",
    "AdmissibilityReport",
    "AdmissibilityViolation",
    "BaselineSetScope",
    "ClaimStatus",
    "ComparisonModel",
    "CostEvaluation",
    "CostRegistry",
    "EndToEndPolicy",
    "EvidenceType",
    "FullOutputPolicy",
    "MatchedAccessPolicy",
    "NativeQueryPolicy",
    "OutputType",
    "PreprocessingSpec",
    "ProblemSizeScope",
    "RAAResult",
    "RatioEvidence",
    "ResourceType",
    "aggregate_aligned_ratios",
    "aligned_advantage",
    "aligned_power_exponent",
    "assess_admissibility",
    "build_default_cost_registry",
    "evaluate_raa_result",
    "infer_ratio_evidence",
    "joint_penalty",
    "native_advantage",
    "robust_aligned_advantage",
    "survival_factor",
]
