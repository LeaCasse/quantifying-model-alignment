from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..admissibility import (
    AdmissibilityReport,
    AdmissibilityViolation,
    assess_admissibility,
)
from ..alignment import AlignmentPolicy
from ..audit import RAAResult, infer_ratio_evidence
from ..baselines import (
    BaselineQuery,
    BaselineRegistry,
    BaselineSearchOutcome,
    BaselineSearchResult,
    BaselineSpec,
    RepairPlan,
)
from ..cost_registry import CostEvaluation, CostRegistry
from ..enums import ProofLevel, RatioEvidence
from ..models import ComparisonModel
from ..project import ProjectPaths
from ..scientific import CandidateAudit, ProofTuple, ScientificClaim, hash_sources


@dataclass(frozen=True)
class StudyResult:
    claims: tuple[ScientificClaim, ...]
    views: dict[str, list[dict[str, Any]]]


def as_tuple(values: np.ndarray) -> tuple[float, ...]:
    return tuple(float(value) for value in np.asarray(values, dtype=float))


def last_by(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    selected: dict[str, dict[str, Any]] = {}
    for row in rows:
        current = selected.get(str(row[key]))
        if current is None or float(row["N"]) > float(current["N"]):
            selected[str(row[key])] = row
    return selected


def finite_status(value: float, evidence: RatioEvidence) -> str:
    tolerance = 1e-12
    if evidence is RatioEvidence.EXACT:
        if value > 1 + tolerance:
            return "quantum_cheaper_at_max_N"
        if value < 1 - tolerance:
            return "classical_cheaper_at_max_N"
        return "equal_cost_at_max_N"
    if evidence is RatioEvidence.UPPER_BOUND:
        return (
            "classical_cheaper_certified_at_max_N"
            if value < 1 - tolerance
            else "inconclusive_from_upper_bound_at_max_N"
        )
    if evidence is RatioEvidence.LOWER_BOUND:
        return (
            "quantum_cheaper_certified_at_max_N"
            if value > 1 + tolerance
            else "inconclusive_from_lower_bound_at_max_N"
        )
    if evidence in {RatioEvidence.STYLIZED_ESTIMATE, RatioEvidence.EMPIRICAL_ESTIMATE}:
        if value > 1 + tolerance:
            return "quantum_cheaper_in_declared_scenario_at_max_N"
        if value < 1 - tolerance:
            return "classical_cheaper_in_declared_scenario_at_max_N"
        return "equal_in_declared_scenario_at_max_N"
    return "inconclusive_at_max_N"


def scaling_status(values: np.ndarray, sizes: np.ndarray) -> str:
    if values.size < 3:
        return "insufficient_points"
    tail = max(10, values.size // 4)
    slope = float(np.polyfit(np.log(sizes[-tail:]), np.log(values[-tail:]), 1)[0])
    if slope > 1e-3:
        return "ratio_increases_with_dimension"
    if slope < -1e-3:
        return "ratio_decreases_with_dimension"
    return "ratio_constant_in_dimension"


def registry_screening_violations(
    spec: BaselineSpec, query: BaselineQuery
) -> tuple[AdmissibilityViolation, ...]:
    """Return visible registry-screening failures for one declared candidate."""
    violations: list[AdmissibilityViolation] = []
    if query.task not in spec.query_tasks:
        violations.append(
            AdmissibilityViolation(
                dimension="task",
                quantum_value=query.task,
                classical_value=",".join(spec.query_tasks),
                reason=(
                    f"Candidate '{spec.baseline_id}' does not declare support for task "
                    f"'{query.task}'."
                ),
                code="TASK_NOT_DECLARED",
                category="registry_screening",
            )
        )
    if query.required_output is not None and spec.output_type is not query.required_output:
        violations.append(
            AdmissibilityViolation(
                dimension="output",
                quantum_value=query.required_output.value,
                classical_value=spec.output_type.value,
                reason="Candidate output does not satisfy the declared query output.",
                required_conversion=(
                    f"output:{spec.output_type.value}->{query.required_output.value}"
                ),
                code="QUERY_OUTPUT_MISMATCH",
                category="registry_screening",
            )
        )
    missing_tags = tuple(sorted(set(query.required_tags) - set(spec.tags)))
    if missing_tags:
        violations.append(
            AdmissibilityViolation(
                dimension="registry_tags",
                quantum_value=",".join(query.required_tags),
                classical_value=",".join(spec.tags),
                reason="Candidate lacks required registry tags: " + ", ".join(missing_tags),
                code="REQUIRED_TAG_MISSING",
                category="registry_screening",
                observed_parameters=tuple(("missing_tag", tag) for tag in missing_tags),
            )
        )
    return tuple(violations)


def assess_registered_candidate(
    *,
    spec: BaselineSpec,
    query: BaselineQuery,
    quantum: ComparisonModel,
    classical: ComparisonModel,
    policy: AlignmentPolicy,
    registry: CostRegistry,
    problem_sizes: np.ndarray,
    require_executed_trace: bool = True,
) -> AdmissibilityReport:
    """Screen a declared registry candidate, then execute alignment if in scope."""
    violations = registry_screening_violations(spec, query)
    if violations:
        return AdmissibilityReport(False, violations, None)
    return assess_admissibility(
        quantum,
        classical,
        policy,
        registry=registry,
        problem_sizes=problem_sizes,
        require_executed_trace=require_executed_trace,
    )


def candidate_audit(
    candidate_id: str,
    model: ComparisonModel,
    report: AdmissibilityReport,
    *,
    registry: CostRegistry,
    sizes: np.ndarray,
) -> tuple[CandidateAudit, CostEvaluation | None, CostEvaluation | None]:
    if not report.admissible:
        return (
            CandidateAudit(
                candidate_id=candidate_id,
                model=model,
                admitted=False,
                admissibility=report,
            ),
            None,
            None,
        )
    if report.alignment_result is None:
        raise ValueError("Admitted candidates require an AlignmentResult.")
    quantum = registry.evaluate(report.alignment_result.quantum_aligned, sizes)
    classical = registry.evaluate(report.alignment_result.classical_aligned, sizes)
    ratio_evidence = infer_ratio_evidence(
        classical.evidence_type.value,
        quantum.evidence_type.value,
    )
    ratios = classical.values / quantum.values
    return (
        CandidateAudit(
            candidate_id=candidate_id,
            model=model,
            admitted=True,
            admissibility=report,
            aligned_cost=as_tuple(classical.values),
            cost_evidence=classical.evidence_type.value,
            pairwise_ratio=(
                None if ratio_evidence is RatioEvidence.INDETERMINATE else as_tuple(ratios)
            ),
            pairwise_evidence=ratio_evidence,
        ),
        quantum,
        classical,
    )


def proof_from_ratio(value: float, evidence: RatioEvidence) -> ProofTuple:
    if evidence is RatioEvidence.EXACT:
        return ProofTuple.exact(
            value,
            target="finite_declared_set_ratio",
            relation="exact_on_declared_set",
            proof_level=ProofLevel.MODEL_EXACT,
        )
    if evidence is RatioEvidence.UPPER_BOUND:
        return ProofTuple.upper_bound(
            value,
            target="finite_declared_set_ratio",
            relation="upper_bound_on_declared_set_minimum",
        )
    if evidence is RatioEvidence.LOWER_BOUND:
        return ProofTuple.lower_bound(
            value,
            target="finite_declared_set_ratio",
            relation="lower_bound_on_declared_set_minimum",
        )
    if evidence is RatioEvidence.STYLIZED_ESTIMATE:
        return ProofTuple.stylized(
            value,
            target="finite_declared_scenario_ratio",
            relation="declared_scenario_only",
        )
    if evidence is RatioEvidence.EMPIRICAL_ESTIMATE:
        return ProofTuple.empirical(
            value,
            target="finite_declared_scenario_ratio",
            relation="declared_scenario_only",
        )
    return ProofTuple.indeterminate(
        target="finite_declared_set_ratio",
        relation="insufficient_pairwise_evidence",
    )


def finite_raa_proof(result: RAAResult) -> ProofTuple:
    """Project the final point on the registry grid into the existing claim schema."""
    if result.values is None:
        if result.ratio_evidence is RatioEvidence.UNDEFINED:
            return ProofTuple.undefined(target="finite_declared_set_ratio")
        return ProofTuple.indeterminate(
            target="finite_declared_set_ratio",
            relation="insufficient_pairwise_evidence",
        )
    if result.ratio_evidence is RatioEvidence.UPPER_BOUND and result.lower is not None:
        return ProofTuple(
            lower=float(result.lower[-1]),
            upper=float(result.values[-1]),
            point=None,
            tau=RatioEvidence.UPPER_BOUND,
            proof_level=ProofLevel.CERTIFIED_BOUND,
            target="finite_declared_set_ratio",
            relation="bounds_on_declared_set_minimum",
        )
    return proof_from_ratio(float(result.values[-1]), result.ratio_evidence)


def ordered_contributions(
    report: AdmissibilityReport,
    representative_index: int,
) -> list[dict[str, Any]]:
    if report.alignment_result is None:
        return []
    rows: list[dict[str, Any]] = []
    for execution in report.alignment_result.conversion_trace:
        before = execution.cost_before[representative_index]
        after = execution.cost_after[representative_index]
        signed = float(np.log(after / before))
        if execution.side == "classical":
            signed *= -1.0
        rows.append(
            {
                "sequence_index": execution.sequence_index,
                "side": execution.side,
                "conversion_id": execution.conversion_id,
                "dimension": execution.dimension.value,
                "signed_log_penalty_contribution": signed,
            }
        )
    return rows


def source_hashes(
    project: ProjectPaths,
    config_paths: tuple[str, ...],
    study_module: str,
    *,
    extra_paths: tuple[str, ...] = (),
) -> dict[str, str]:
    source_paths = (
        *config_paths,
        study_module,
        "src/qmaudit/studies/common.py",
        "src/qmaudit/scientific.py",
        "src/qmaudit/baselines.py",
        "src/qmaudit/alignment.py",
        "src/qmaudit/conversions.py",
        "src/qmaudit/admissibility.py",
        "src/qmaudit/resources.py",
        "src/qmaudit/cost_registry.py",
        *extra_paths,
    )
    return hash_sources(project.root, tuple(dict.fromkeys(source_paths)))


def baseline_search_result(
    *,
    baseline_registry: BaselineRegistry,
    query: BaselineQuery,
    candidates: list[CandidateAudit],
    repairs: tuple[RepairPlan, ...],
    coverage_status: str,
    completeness_basis: str,
) -> BaselineSearchResult:
    repairs_by_candidate: dict[str, list[RepairPlan]] = {}
    for repair in repairs:
        repairs_by_candidate.setdefault(repair.candidate_id, []).append(repair)
    outcomes: list[BaselineSearchOutcome] = []
    for candidate in candidates:
        linked = tuple(repairs_by_candidate.get(candidate.candidate_id, ()))
        rejection_dimensions = tuple(
            sorted({violation.dimension for violation in candidate.admissibility.violations})
        )
        if candidate.admitted:
            disposition = "admitted"
        elif linked and any(not repair.executed for repair in linked):
            disposition = "repairable_not_executed"
        else:
            disposition = "rejected"
        result = candidate.admissibility.alignment_result
        executed_conversions = (
            () if result is None else tuple(item.conversion_id for item in result.conversion_trace)
        )
        violation_reasons = tuple(
            violation.to_row() for violation in candidate.admissibility.violations
        )
        admission_reason = (
            (
                {
                    "code": "ADMITTED_AFTER_EXECUTED_CONVERSIONS",
                    "category": "decision",
                    "dimension": "alignment",
                    "message": "All model mismatches are covered by the executed conversion trace.",
                },
            )
            if candidate.admitted and executed_conversions
            else (
                (
                    {
                        "code": "ADMITTED_DIRECT",
                        "category": "decision",
                        "dimension": "alignment",
                        "message": "The candidate satisfies the declared comparison contract directly.",
                    },
                )
                if candidate.admitted
                else ()
            )
        )
        reasons = (*violation_reasons, *admission_reason)
        required_conversions = tuple(
            dict.fromkeys(
                (
                    *executed_conversions,
                    *(
                        violation.required_conversion
                        for violation in candidate.admissibility.violations
                        if violation.required_conversion
                    ),
                    *(
                        conversion_id
                        for repair in linked
                        for conversion_id in (
                            *repair.quantum_conversions,
                            *repair.classical_conversions,
                        )
                    ),
                )
            )
        )
        missing_costs = tuple(
            dict.fromkeys(
                violation.missing_cost_model_id
                for violation in candidate.admissibility.violations
                if violation.missing_cost_model_id
            )
        )
        domain_failures = tuple(
            violation.to_row()
            for violation in candidate.admissibility.violations
            if violation.dimension == "domain" or violation.category == "domain"
        )
        scope = (
            "complete_under_declared_model"
            if coverage_status == "complete_under_declared_model"
            else "registry_relative_empty"
            if coverage_status == "registry_relative_empty"
            else "declared_subset"
        )
        outcomes.append(
            BaselineSearchOutcome(
                candidate_id=candidate.candidate_id,
                disposition=disposition,
                admitted=candidate.admitted,
                direct_match=candidate.admitted and not executed_conversions,
                rejection_dimensions=rejection_dimensions,
                repair_ids=tuple(repair.repair_id for repair in linked),
                structured_reasons=reasons,
                required_conversions=required_conversions,
                executed_conversions=executed_conversions,
                missing_cost_model_ids=missing_costs,
                domain_failures=domain_failures,
                classical_set_scope=scope,
            )
        )
    return BaselineSearchResult(
        registry_id=baseline_registry.registry_id,
        registry_hash=baseline_registry.registry_hash,
        query=query,
        retrieved_candidate_ids=tuple(candidate.candidate_id for candidate in candidates),
        outcomes=tuple(outcomes),
        repair_plans=repairs,
        coverage_status=coverage_status,
        completeness_basis=completeness_basis,
    )
