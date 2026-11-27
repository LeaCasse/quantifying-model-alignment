from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .admissibility import AdmissibilityReport
from .baselines import BaselineSearchResult, ClaimLineage
from .canonical import content_hash, file_hash
from .claims import (
    classify_certification_direction,
    classify_claim_status,
    validate_claim_record,
)
from .enums import (
    BaselineSetScope,
    CertificationDirection,
    ClaimStatus,
    ProblemSizeScope,
    ProofLevel,
    RatioEvidence,
    ResourceComparisonMode,
)
from .models import ComparisonModel
from .resources import ScalarizationPolicy


def _positive_or_none(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0:
        raise ValueError(f"{name} must be finite and strictly positive when defined.")
    return numeric


@dataclass(frozen=True)
class ProofTuple:
    lower: float | None
    upper: float | None
    point: float | None
    tau: RatioEvidence
    proof_level: ProofLevel
    target: str
    relation: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "tau", RatioEvidence.coerce(self.tau))
        object.__setattr__(self, "proof_level", ProofLevel.coerce(self.proof_level))
        for name in ("lower", "upper", "point"):
            object.__setattr__(self, name, _positive_or_none(getattr(self, name), name))
        if self.lower is not None and self.upper is not None and self.lower > self.upper:
            raise ValueError("Proof lower bound cannot exceed upper bound.")
        if self.tau in {RatioEvidence.STYLIZED_ESTIMATE, RatioEvidence.EMPIRICAL_ESTIMATE}:
            if self.lower is not None or self.upper is not None:
                raise ValueError("Proxy or empirical evidence cannot carry certified bounds.")
            if self.point is None:
                raise ValueError("Proxy or empirical evidence requires a point estimate.")
        if self.tau in {RatioEvidence.UNDEFINED, RatioEvidence.INDETERMINATE} and any(
            value is not None for value in (self.lower, self.upper, self.point)
        ):
            raise ValueError("Undefined/indeterminate claim evidence must not carry a ratio.")
        if self.tau is RatioEvidence.EXACT and (
            self.point is None or self.lower != self.point or self.upper != self.point
        ):
            raise ValueError("Exact evidence requires identical lower, upper and point values.")
        if self.tau is RatioEvidence.UPPER_BOUND and self.upper is None:
            raise ValueError("Upper-bound evidence requires an upper value.")
        if self.tau is RatioEvidence.LOWER_BOUND and self.lower is None:
            raise ValueError("Lower-bound evidence requires a lower value.")

    @classmethod
    def exact(
        cls,
        value: float,
        *,
        target: str,
        relation: str,
        proof_level: ProofLevel = ProofLevel.MODEL_EXACT,
    ) -> ProofTuple:
        return cls(value, value, value, RatioEvidence.EXACT, proof_level, target, relation)

    @classmethod
    def upper_bound(
        cls,
        value: float,
        *,
        target: str,
        relation: str,
        proof_level: ProofLevel = ProofLevel.CERTIFIED_BOUND,
    ) -> ProofTuple:
        return cls(None, value, None, RatioEvidence.UPPER_BOUND, proof_level, target, relation)

    @classmethod
    def lower_bound(
        cls,
        value: float,
        *,
        target: str,
        relation: str,
        proof_level: ProofLevel = ProofLevel.CERTIFIED_BOUND,
    ) -> ProofTuple:
        return cls(value, None, None, RatioEvidence.LOWER_BOUND, proof_level, target, relation)

    @classmethod
    def stylized(cls, value: float, *, target: str, relation: str) -> ProofTuple:
        return cls(
            None,
            None,
            value,
            RatioEvidence.STYLIZED_ESTIMATE,
            ProofLevel.STYLIZED,
            target,
            relation,
        )

    @classmethod
    def empirical(cls, value: float, *, target: str, relation: str) -> ProofTuple:
        return cls(
            None,
            None,
            value,
            RatioEvidence.EMPIRICAL_ESTIMATE,
            ProofLevel.EMPIRICAL,
            target,
            relation,
        )

    @classmethod
    def indeterminate(cls, *, target: str, relation: str) -> ProofTuple:
        return cls(
            None,
            None,
            None,
            RatioEvidence.INDETERMINATE,
            ProofLevel.INDETERMINATE,
            target,
            relation,
        )

    @classmethod
    def undefined(cls, *, target: str, relation: str = "undefined") -> ProofTuple:
        return cls(
            None,
            None,
            None,
            RatioEvidence.UNDEFINED,
            ProofLevel.UNDEFINED,
            target,
            relation,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "L_Pi": self.lower,
            "U_Pi": self.upper,
            "p": self.point,
            "tau": self.tau.value,
            "proof_level": self.proof_level.value,
            "target": self.target,
            "relation": self.relation,
        }


@dataclass(frozen=True)
class CandidateAudit:
    candidate_id: str
    model: ComparisonModel
    admitted: bool
    admissibility: AdmissibilityReport
    aligned_cost: tuple[float, ...] | None = None
    cost_evidence: str | None = None
    pairwise_ratio: tuple[float, ...] | None = None
    pairwise_evidence: RatioEvidence = RatioEvidence.UNDEFINED

    def __post_init__(self) -> None:
        if self.admitted != self.admissibility.admissible:
            raise ValueError("Candidate admitted flag must equal the admissibility report.")
        if self.admitted:
            if self.admissibility.alignment_result is None:
                raise ValueError("Admitted candidates require an AlignmentResult.")
            if not self.admissibility.alignment_result.execution_complete:
                raise ValueError("Admitted scientific candidates require an executed trace.")
            if self.aligned_cost is None:
                raise ValueError("Admitted candidates require aligned cost values.")
        elif self.aligned_cost is not None or self.pairwise_ratio is not None:
            raise ValueError("Rejected candidates cannot carry costs or ratios.")
        if self.pairwise_ratio is not None and self.aligned_cost is None:
            raise ValueError("Pairwise ratios require admitted aligned costs.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "model": self.model.to_dict(),
            "admitted": self.admitted,
            "admissibility": self.admissibility.to_dict(),
            "aligned_cost": None if self.aligned_cost is None else list(self.aligned_cost),
            "cost_evidence": self.cost_evidence,
            "pairwise_ratio": (None if self.pairwise_ratio is None else list(self.pairwise_ratio)),
            "pairwise_evidence": self.pairwise_evidence.value,
        }


@dataclass(frozen=True)
class ScientificClaim:
    claim_id: str
    case_family: str
    task: str
    scientific_question: str
    quantum_model: ComparisonModel
    classical_candidates: tuple[CandidateAudit, ...]
    baseline_set_scope: BaselineSetScope
    problem_size_scope: ProblemSizeScope
    policy_id: str
    parameter_scope: dict[str, Any]
    finite_evidence: ProofTuple
    global_evidence: ProofTuple
    finite_status: str
    asymptotic_status: str
    representative_N: float | None
    minimizing_baseline: str | None
    quantum_cost: tuple[float, ...] | None
    raa_series: tuple[float, ...] | None
    native_advantage_series: tuple[float, ...] | None
    survival_series: tuple[float, ...] | None
    problem_sizes: tuple[float, ...]
    diagnostics: dict[str, Any]
    resource_mode: ResourceComparisonMode
    scalarization_policy: ScalarizationPolicy | None
    assumptions: tuple[str, ...]
    domains: tuple[str, ...]
    citations: tuple[str, ...]
    source_hashes: dict[str, str]
    permitted_conclusions: tuple[str, ...]
    baseline_search: BaselineSearchResult
    lineage: ClaimLineage
    resource_accounting: dict[str, Any] = field(default_factory=dict)
    theorem_class: bool = False
    validated_claim_status: ClaimStatus | None = None
    validated_certification_direction: CertificationDirection | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "baseline_set_scope", BaselineSetScope.coerce(self.baseline_set_scope)
        )
        object.__setattr__(
            self, "problem_size_scope", ProblemSizeScope.coerce(self.problem_size_scope)
        )
        object.__setattr__(self, "resource_mode", ResourceComparisonMode.coerce(self.resource_mode))
        if not self.claim_id or not self.policy_id:
            raise ValueError("claim_id and policy_id must not be empty.")
        if not self.problem_sizes and not self.theorem_class:
            raise ValueError("Numeric claims require an evaluation grid.")
        for values_name in (
            "quantum_cost",
            "raa_series",
            "native_advantage_series",
            "survival_series",
        ):
            values = getattr(self, values_name)
            if values is None:
                continue
            if len(values) != len(self.problem_sizes):
                raise ValueError(f"{values_name} must match problem_sizes.")
            if any(not math.isfinite(value) or value <= 0 for value in values):
                raise ValueError(f"{values_name} must contain positive finite values.")
        admitted = [candidate for candidate in self.classical_candidates if candidate.admitted]
        if self.baseline_set_scope is BaselineSetScope.EMPTY and admitted:
            raise ValueError("EMPTY baseline scope cannot contain admitted candidates.")
        if (
            self.baseline_set_scope is not BaselineSetScope.EMPTY
            and not admitted
            and not self.theorem_class
        ):
            raise ValueError("Numeric non-empty claims require at least one admitted baseline.")
        if (
            self.global_evidence.tau
            in {
                RatioEvidence.EXACT,
                RatioEvidence.UPPER_BOUND,
                RatioEvidence.LOWER_BOUND,
            }
            and not admitted
        ):
            raise ValueError("Certified global evidence requires admitted candidates.")
        if (
            self.resource_mode is ResourceComparisonMode.SCALARIZED
            and self.scalarization_policy is None
        ):
            raise ValueError("Scalarized claims require a declared scalarization policy.")
        if self.resource_mode is ResourceComparisonMode.PARETO and self.global_evidence.tau not in {
            RatioEvidence.UNDEFINED,
            RatioEvidence.INDETERMINATE,
        }:
            raise ValueError("Pareto claims cannot carry scalar ratio evidence.")
        if set(self.baseline_search.retrieved_candidate_ids) != {
            candidate.candidate_id for candidate in self.classical_candidates
        }:
            raise ValueError("Baseline search retrieval must equal the scientific candidate set.")
        if set(self.baseline_search.admitted_ids) != {
            candidate.candidate_id for candidate in self.classical_candidates if candidate.admitted
        }:
            raise ValueError(
                "Baseline search admitted ids must equal admitted scientific candidates."
            )
        if self.lineage.source_claim_id == self.claim_id:
            raise ValueError("A claim cannot be derived from itself.")
        if self.theorem_class and self.finite_evidence.proof_level not in {
            ProofLevel.QUALITATIVE_THEOREM,
            ProofLevel.UNDEFINED,
        }:
            raise ValueError("Theorem-class claims cannot be backed by proxy finite evidence.")

    @property
    def claim_status(self) -> ClaimStatus:
        if self.validated_claim_status is not None:
            return ClaimStatus.coerce(self.validated_claim_status)
        return classify_claim_status(
            ratio_evidence=self.global_evidence.tau,
            baseline_set_scope=self.baseline_set_scope,
            problem_size_scope=self.problem_size_scope,
            admissible=any(candidate.admitted for candidate in self.classical_candidates)
            or self.theorem_class,
            theorem_class=self.theorem_class,
            global_raa_relation=self.global_evidence.relation,
        )

    @property
    def certification_direction(self) -> CertificationDirection:
        if self.validated_certification_direction is not None:
            return CertificationDirection.coerce(self.validated_certification_direction)
        return classify_certification_direction(
            ratio_lower=self.global_evidence.lower,
            ratio_upper=self.global_evidence.upper,
            ratio_point=self.global_evidence.point,
            ratio_evidence=self.global_evidence.tau,
            baseline_set_scope=self.baseline_set_scope,
            global_raa_relation=self.global_evidence.relation,
        )

    def to_payload(self) -> dict[str, Any]:
        admitted = [
            candidate.candidate_id for candidate in self.classical_candidates if candidate.admitted
        ]
        rejected = [
            candidate.candidate_id
            for candidate in self.classical_candidates
            if not candidate.admitted
        ]
        return {
            "claim_id": self.claim_id,
            "case_family": self.case_family,
            "task": self.task,
            "scientific_question": self.scientific_question,
            "models": {
                "quantum": self.quantum_model.to_dict(),
                "classical_candidates": [
                    candidate.to_dict() for candidate in self.classical_candidates
                ],
                "admitted_candidate_ids": admitted,
                "rejected_candidate_ids": rejected,
            },
            "baseline_set_scope": self.baseline_set_scope.value,
            "baseline_search_coverage": self.baseline_search.coverage_status,
            "baseline_registry_id": self.baseline_search.registry_id,
            "problem_size_scope": self.problem_size_scope.value,
            "alignment_policy": self.policy_id,
            "baseline_search": self.baseline_search.to_dict(),
            "lineage": self.lineage.to_dict(),
            "parameter_scope": self.parameter_scope,
            "evidence": {
                "finite_declared_set": self.finite_evidence.to_dict(),
                "global_claim": self.global_evidence.to_dict(),
            },
            "semantics": {
                "finite_status": self.finite_status,
                "asymptotic_status": self.asymptotic_status,
                "claim_status": self.claim_status.value,
                "certification_direction": self.certification_direction.value,
                "permitted_conclusions": list(self.permitted_conclusions),
            },
            "numeric_series": {
                "problem_sizes": list(self.problem_sizes),
                "quantum_cost": None if self.quantum_cost is None else list(self.quantum_cost),
                "raa": None if self.raa_series is None else list(self.raa_series),
                "native_advantage": (
                    None
                    if self.native_advantage_series is None
                    else list(self.native_advantage_series)
                ),
                "survival_factor": (
                    None if self.survival_series is None else list(self.survival_series)
                ),
                "representative_N": self.representative_N,
                "minimizing_baseline": self.minimizing_baseline,
            },
            "diagnostics": self.diagnostics,
            "resources": {
                "comparison_mode": self.resource_mode.value,
                "scalarization": (
                    None
                    if self.scalarization_policy is None
                    else self.scalarization_policy.to_dict()
                ),
                "accounting": self.resource_accounting,
            },
            "domain_and_provenance": {
                "assumptions": list(self.assumptions),
                "domains": list(self.domains),
                "citations": list(self.citations),
                "source_hashes": self.source_hashes,
            },
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self.to_payload()
        payload["claim_hash"] = content_hash(payload)
        return payload

    def to_claim_row(self) -> dict[str, Any]:
        finite_point = self.finite_evidence.point
        global_proof = self.global_evidence
        raa = None
        if self.raa_series:
            raa = self.raa_series[-1]
        native = None if not self.native_advantage_series else self.native_advantage_series[-1]
        survival = None if not self.survival_series else self.survival_series[-1]
        dominant = self.diagnostics.get("dominant_isolated_dimension", "")
        rho = self.diagnostics.get("dominant_isolated_rho")
        admitted = [candidate for candidate in self.classical_candidates if candidate.admitted]
        minimizing_baseline = self.minimizing_baseline or ""
        classical_model = minimizing_baseline or (admitted[0].model.model_id if admitted else "")
        row = {
            "claim_id": self.claim_id,
            "case_family": self.case_family,
            "task": self.task,
            "policy": self.policy_id,
            "admissible": bool(admitted) or self.theorem_class,
            "evidence_type": self.finite_evidence.proof_level.value,
            "representative_N": "" if self.representative_N is None else self.representative_N,
            "native_advantage": "" if native is None else native,
            "aligned_advantage": "" if raa is None else raa,
            "raa": "" if raa is None else raa,
            "survival_factor": "" if survival is None else survival,
            "minimizing_baseline": minimizing_baseline,
            "quantum_model": self.quantum_model.model_id,
            "classical_model": classical_model,
            "dominant_fragility": dominant,
            "rho_dominant": "" if rho is None else rho,
            "finite_status": self.finite_status,
            "scaling_status": self.asymptotic_status,
            "claim_target": self.global_evidence.target,
            "ratio_evidence": self.global_evidence.tau.value,
            "finite_ratio_evidence": self.finite_evidence.tau.value,
            "baseline_set_scope": self.baseline_set_scope.value,
            "baseline_search_coverage": self.baseline_search.coverage_status,
            "baseline_registry_id": self.baseline_search.registry_id,
            "problem_size_scope": self.problem_size_scope.value,
            "global_raa_relation": self.global_evidence.relation,
            "claim_status": self.claim_status.value,
            "certification_direction": self.certification_direction.value,
            "ratio_lower_bound": "" if global_proof.lower is None else global_proof.lower,
            "ratio_upper_bound": "" if global_proof.upper is None else global_proof.upper,
            "ratio_point_estimate": "" if global_proof.point is None else global_proof.point,
            "finite_ratio_point": "" if finite_point is None else finite_point,
            "L_Pi": "" if global_proof.lower is None else global_proof.lower,
            "U_Pi": "" if global_proof.upper is None else global_proof.upper,
            "claim_hash": self.to_dict()["claim_hash"],
        }
        validate_claim_record(row)
        return row


@dataclass(frozen=True)
class ScientificSummary:
    schema_version: str
    claims: tuple[ScientificClaim, ...]
    repository_hashes: dict[str, str]
    generated_from: tuple[str, ...]
    view_payloads: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        ids = [claim.claim_id for claim in self.claims]
        if len(ids) != len(set(ids)):
            raise ValueError("Scientific claim ids must be unique.")
        if ids != sorted(ids):
            raise ValueError("Scientific claims must be stored in deterministic id order.")

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "generated_from": list(self.generated_from),
            "repository_hashes": self.repository_hashes,
            "view_payloads": self.view_payloads,
            "metadata": self.metadata,
            "claims": {claim.claim_id: claim.to_dict() for claim in self.claims},
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self.to_payload()
        payload["summary_hash"] = content_hash(payload)
        return payload

    def by_id(self) -> dict[str, ScientificClaim]:
        return {claim.claim_id: claim for claim in self.claims}


def derive_global_proof(
    finite: ProofTuple,
    scope: BaselineSetScope,
    *,
    force_indeterminate: bool = False,
) -> ProofTuple:
    scope = BaselineSetScope.coerce(scope)
    if force_indeterminate:
        return ProofTuple.indeterminate(
            target="global_raa", relation="insufficient_proof_propagation"
        )
    if scope is BaselineSetScope.EMPTY:
        return ProofTuple.undefined(target="global_raa")
    if finite.tau is RatioEvidence.EXACT:
        assert finite.point is not None
        if scope is BaselineSetScope.COMPLETE_UNDER_DECLARED_MODEL:
            return ProofTuple.exact(
                finite.point,
                target="global_raa",
                relation="exact",
                proof_level=finite.proof_level,
            )
        return ProofTuple.upper_bound(
            finite.point,
            target="global_raa",
            relation="upper_bound_on_global_raa",
            proof_level=ProofLevel.CERTIFIED_BOUND,
        )
    if finite.tau is RatioEvidence.UPPER_BOUND:
        assert finite.upper is not None
        if scope is BaselineSetScope.COMPLETE_UNDER_DECLARED_MODEL:
            return ProofTuple(
                lower=finite.lower,
                upper=finite.upper,
                point=None,
                tau=finite.tau,
                proof_level=finite.proof_level,
                target="global_raa",
                relation="upper_bound",
            )
        return ProofTuple.upper_bound(
            finite.upper,
            target="global_raa",
            relation="upper_bound_on_global_raa",
        )
    if finite.tau is RatioEvidence.LOWER_BOUND:
        if scope is BaselineSetScope.COMPLETE_UNDER_DECLARED_MODEL:
            assert finite.lower is not None
            return ProofTuple.lower_bound(finite.lower, target="global_raa", relation="lower_bound")
        return ProofTuple.indeterminate(
            target="global_raa", relation="finite_lower_bound_does_not_bound_global_infimum"
        )
    if finite.tau is RatioEvidence.STYLIZED_ESTIMATE:
        assert finite.point is not None
        return ProofTuple.stylized(
            finite.point,
            target="declared_scenario_ratio",
            relation="declared_scenario_only",
        )
    if finite.tau is RatioEvidence.EMPIRICAL_ESTIMATE:
        assert finite.point is not None
        return ProofTuple.empirical(
            finite.point,
            target="declared_scenario_ratio",
            relation="declared_scenario_only",
        )
    if finite.tau is RatioEvidence.UNDEFINED:
        return ProofTuple.undefined(target="global_raa")
    return ProofTuple.indeterminate(target="global_raa", relation="indeterminate")


def hash_sources(root: Path, relative_paths: tuple[str, ...]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for relative in relative_paths:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        hashes[relative] = file_hash(path)
    return hashes
