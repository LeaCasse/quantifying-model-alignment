from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .conversions import ConversionEdge, ConversionExecution
from .cost_registry import CostRegistry
from .enums import AlignmentDimension, ResourceType
from .models import AccuracySpec, ComparisonModel, PreprocessingSpec
from .scientific import CandidateAudit, ScientificClaim


@dataclass(frozen=True)
class CoalitionEvaluation:
    factor_ids: tuple[str, ...]
    valid: bool
    log_penalty_series: tuple[float, ...] | None
    quantum_cost: tuple[float, ...] | None
    classical_cost: tuple[float, ...] | None
    failure_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_ids": list(self.factor_ids),
            "valid": self.valid,
            "log_penalty_series": (
                None if self.log_penalty_series is None else list(self.log_penalty_series)
            ),
            "quantum_cost": None if self.quantum_cost is None else list(self.quantum_cost),
            "classical_cost": (None if self.classical_cost is None else list(self.classical_cost)),
            "failure_reason": self.failure_reason,
        }


def _model(payload: dict[str, Any]) -> ComparisonModel:
    return ComparisonModel(
        model_id=str(payload["model_id"]),
        claim_id=str(payload["claim_id"]),
        task_id=str(payload["task_id"]),
        input_type=payload["input_type"],
        oracle_type=payload["oracle_type"],
        output_type=payload["output_type"],
        access_type=payload["access_type"],
        preprocessing=PreprocessingSpec(**payload["preprocessing"]),
        accuracy=AccuracySpec(**payload["accuracy"]),
        resource_types=tuple(payload["resource_types"]),
        cost_model_id=str(payload["cost_model_id"]),
        assumptions=tuple(payload.get("assumptions", ())),
        citations=tuple(payload.get("citations", ())),
        parameters=dict(payload.get("parameters", {})),
    )


def _edge_values(execution: ConversionExecution) -> tuple[str, str]:
    suffix = execution.conversion_id.split(":", 1)[-1]
    if "->" in suffix:
        source, target = suffix.split("->", 1)
        return source, target
    source = _model(execution.source_model)
    target = _model(execution.target_model)
    dimension = execution.dimension
    if dimension is AlignmentDimension.INPUT:
        return source.input_type.value, target.input_type.value
    if dimension is AlignmentDimension.ORACLE:
        return source.oracle_type.value, target.oracle_type.value
    if dimension is AlignmentDimension.OUTPUT:
        return source.output_type.value, target.output_type.value
    if dimension is AlignmentDimension.ACCESS:
        return source.access_type.value, target.access_type.value
    if dimension is AlignmentDimension.PREPROCESSING:
        before = "build" if source.preprocessing.build_cost_id else "none"
        after = "build" if target.preprocessing.build_cost_id else "none"
        return before, after
    if dimension is AlignmentDimension.RESOURCES:
        before = "native_query" if source.resource_types == (ResourceType.QUERY,) else "declared"
        after = "native_query" if target.resource_types == (ResourceType.QUERY,) else "declared"
        return before, after
    return "declared", "declared"


def edge_from_execution(execution: ConversionExecution) -> ConversionEdge:
    target_model = _model(execution.target_model)
    source_value, target_value = _edge_values(execution)
    changed = set(execution.changed_fields)
    return ConversionEdge(
        conversion_id=execution.conversion_id,
        dimension=execution.dimension,
        source_value=source_value,
        target_value=target_value,
        cost_transform_id=execution.cost_transform_id,
        evidence_type=execution.conversion_evidence,
        assumptions=execution.assumptions,
        error_transform=execution.error_transform_id,
        citations=execution.citations,
        kind=execution.kind,
        target_cost_model_id=(target_model.cost_model_id if "cost_model_id" in changed else None),
        target_accuracy=target_model.accuracy if "accuracy" in changed else None,
        target_preprocessing=(target_model.preprocessing if "preprocessing" in changed else None),
        target_resource_types=(
            target_model.resource_types if "resource_types" in changed else None
        ),
        target_parameters=(dict(target_model.parameters) if "parameters" in changed else None),
        component_evidence=execution.component_evidence,
    )


def _factor_id(execution: ConversionExecution) -> str:
    return f"{execution.sequence_index}:{execution.side}:{execution.conversion_id}"


def _coalition_key(factor_ids: tuple[str, ...]) -> str:
    return "|".join(factor_ids) if factor_ids else "empty"


def _evaluate_coalition(
    candidate: CandidateAudit,
    selected: frozenset[str],
    registry: CostRegistry,
    sizes: np.ndarray,
) -> CoalitionEvaluation:
    result = candidate.admissibility.alignment_result
    if result is None:
        raise ValueError("Conditional sensitivity requires an AlignmentResult.")
    q_model = result.quantum_source
    c_model = result.classical_source
    q_eval = registry.evaluate(q_model, sizes)
    c_eval = registry.evaluate(c_model, sizes)
    selected_ids: list[str] = []
    try:
        for execution in result.conversion_trace:
            factor_id = _factor_id(execution)
            if factor_id not in selected:
                continue
            edge = edge_from_execution(execution)
            if execution.side == "quantum":
                q_model, q_eval, _ = edge.execute(
                    q_model,
                    side="quantum",
                    sequence_index=len(selected_ids),
                    problem_sizes=sizes,
                    registry=registry,
                    previous_evaluation=q_eval,
                )
            else:
                c_model, c_eval, _ = edge.execute(
                    c_model,
                    side="classical",
                    sequence_index=len(selected_ids),
                    problem_sizes=sizes,
                    registry=registry,
                    previous_evaluation=c_eval,
                )
            selected_ids.append(factor_id)
    except (KeyError, ValueError) as exc:
        return CoalitionEvaluation(
            factor_ids=tuple(sorted(selected)),
            valid=False,
            log_penalty_series=None,
            quantum_cost=None,
            classical_cost=None,
            failure_reason=str(exc),
        )

    log_penalty = np.log(q_eval.values / c_eval.values)
    if not np.all(np.isfinite(log_penalty)):
        return CoalitionEvaluation(
            factor_ids=tuple(sorted(selected)),
            valid=False,
            log_penalty_series=None,
            quantum_cost=None,
            classical_cost=None,
            failure_reason="Coalition produced a non-finite log cost ratio.",
        )
    return CoalitionEvaluation(
        factor_ids=tuple(sorted(selected)),
        valid=True,
        log_penalty_series=tuple(float(value) for value in log_penalty),
        quantum_cost=tuple(float(value) for value in q_eval.values),
        classical_cost=tuple(float(value) for value in c_eval.values),
    )


def conditional_sensitivity(
    claim: ScientificClaim,
    candidate: CandidateAudit,
    registry: CostRegistry,
) -> dict[str, Any]:
    result = candidate.admissibility.alignment_result
    if result is None or not candidate.admitted:
        return {"status": "undefined_without_admitted_alignment"}
    if not claim.problem_sizes:
        return {"status": "qualitative_claim_without_cost_grid"}

    sizes = np.asarray(claim.problem_sizes, dtype=float)
    representative_index = (
        len(sizes) - 1
        if claim.representative_N is None
        else int(np.argmin(np.abs(sizes - float(claim.representative_N))))
    )
    factors = tuple(_factor_id(item) for item in result.conversion_trace)
    factor_metadata = {
        _factor_id(item): {
            "sequence_index": item.sequence_index,
            "side": item.side,
            "conversion_id": item.conversion_id,
            "dimension": item.dimension.value,
            "cost_transform_id": item.cost_transform_id,
        }
        for item in result.conversion_trace
    }

    evaluations: dict[frozenset[str], CoalitionEvaluation] = {}
    for count in range(len(factors) + 1):
        for subset in itertools.combinations(factors, count):
            selected = frozenset(subset)
            evaluations[selected] = _evaluate_coalition(candidate, selected, registry, sizes)

    empty = evaluations[frozenset()]
    full = evaluations[frozenset(factors)]
    if not empty.valid or not full.valid:
        raise ValueError(f"Canonical empty/full coalition failed for {claim.claim_id}.")
    assert empty.log_penalty_series is not None
    assert full.log_penalty_series is not None

    marginal_rows: list[dict[str, Any]] = []
    extrema: list[dict[str, Any]] = []
    singleton_rows: list[dict[str, Any]] = []
    canonical_path_rows: list[dict[str, Any]] = []
    for factor_index, factor_id in enumerate(factors):
        values: list[float] = []
        series_values: list[np.ndarray] = []
        contexts: list[tuple[str, ...]] = []
        for selected, base_eval in evaluations.items():
            if factor_id in selected or not base_eval.valid:
                continue
            extended = frozenset((*selected, factor_id))
            extended_eval = evaluations[extended]
            if not extended_eval.valid:
                continue
            assert base_eval.log_penalty_series is not None
            assert extended_eval.log_penalty_series is not None
            rho_series = np.asarray(extended_eval.log_penalty_series) - np.asarray(
                base_eval.log_penalty_series
            )
            rho = float(rho_series[representative_index])
            values.append(rho)
            series_values.append(rho_series)
            contexts.append(tuple(sorted(selected)))
            marginal_rows.append(
                {
                    "factor_id": factor_id,
                    "context": sorted(selected),
                    "rho_conditional": rho,
                    "rho_conditional_series": [float(value) for value in rho_series],
                }
            )
        if values:
            minimum = min(values)
            maximum = max(values)
            stacked = np.vstack(series_values)
            minimum_series = np.min(stacked, axis=0)
            maximum_series = np.max(stacked, axis=0)
            spread_series = maximum_series - minimum_series
            maximum_spread_index = int(np.argmax(spread_series))
            sign_stable_over_grid = bool(
                np.all(
                    (minimum_series == 0.0)
                    | (maximum_series == 0.0)
                    | (minimum_series * maximum_series > 0.0)
                )
            )
            extrema.append(
                {
                    **factor_metadata[factor_id],
                    "factor_id": factor_id,
                    "rho_min": minimum,
                    "rho_max": maximum,
                    "order_context_spread": maximum - minimum,
                    "context_at_min": list(contexts[values.index(minimum)]),
                    "context_at_max": list(contexts[values.index(maximum)]),
                    "valid_context_count": len(values),
                    "sign_stable": minimum == 0.0 or maximum == 0.0 or minimum * maximum > 0,
                    "rho_min_series": [float(value) for value in minimum_series],
                    "rho_max_series": [float(value) for value in maximum_series],
                    "order_context_spread_series": [float(value) for value in spread_series],
                    "maximum_order_context_spread_over_grid": float(
                        spread_series[maximum_spread_index]
                    ),
                    "problem_size_at_maximum_spread": float(sizes[maximum_spread_index]),
                    "sign_stable_over_grid": sign_stable_over_grid,
                }
            )
        singleton = evaluations[frozenset((factor_id,))]
        if singleton.valid:
            assert singleton.log_penalty_series is not None
            singleton_rows.append(
                {
                    **factor_metadata[factor_id],
                    "factor_id": factor_id,
                    "rho_singleton": float(
                        singleton.log_penalty_series[representative_index]
                        - empty.log_penalty_series[representative_index]
                    ),
                }
            )
        prefix = frozenset(factors[:factor_index])
        extended_prefix = frozenset(factors[: factor_index + 1])
        prefix_eval = evaluations[prefix]
        extended_prefix_eval = evaluations[extended_prefix]
        if not prefix_eval.valid or not extended_prefix_eval.valid:
            raise ValueError(f"Canonical path is invalid for {claim.claim_id}/{factor_id}.")
        assert prefix_eval.log_penalty_series is not None
        assert extended_prefix_eval.log_penalty_series is not None
        canonical_path_rows.append(
            {
                **factor_metadata[factor_id],
                "factor_id": factor_id,
                "rho_canonical_path": float(
                    extended_prefix_eval.log_penalty_series[representative_index]
                    - prefix_eval.log_penalty_series[representative_index]
                ),
            }
        )

    full_delta = float(
        full.log_penalty_series[representative_index]
        - empty.log_penalty_series[representative_index]
    )
    canonical_sum = float(sum(item["rho_canonical_path"] for item in canonical_path_rows))
    singleton_sum = float(sum(item["rho_singleton"] for item in singleton_rows))
    efficiency_residual = full_delta - canonical_sum
    singleton_residual = full_delta - singleton_sum
    tolerance = 1e-10 * max(1.0, abs(full_delta))
    valid_count = sum(item.valid for item in evaluations.values())
    total_count = 2 ** len(factors)

    return {
        "status": "computed",
        "candidate_id": candidate.candidate_id,
        "representative_index": representative_index,
        "representative_problem_size": float(sizes[representative_index]),
        "sign_convention": "positive_rho_weakens_quantum_negative_rho_strengthens_quantum",
        "active_factor_ids": list(factors),
        "factor_metadata": factor_metadata,
        "valid_coalition_count": valid_count,
        "invalid_coalition_count": total_count - valid_count,
        "complete_power_set": valid_count == total_count,
        "coalitions": {
            _coalition_key(tuple(sorted(selected))): evaluation.to_dict()
            for selected, evaluation in sorted(
                evaluations.items(), key=lambda item: (len(item[0]), sorted(item[0]))
            )
        },
        "conditional_marginals": marginal_rows,
        "conditional_extrema": extrema,
        "canonical_path": canonical_path_rows,
        "additive_singleton": {
            "interpretation": "secondary_one_factor_diagnostic",
            "rows": singleton_rows,
            "sum": singleton_sum,
            "residual_to_full_penalty": singleton_residual,
        },
        "efficiency_check": {
            "full_log_penalty": full_delta,
            "canonical_path_sum": canonical_sum,
            "residual": efficiency_residual,
            "tolerance": tolerance,
            "passed": math.isclose(full_delta, canonical_sum, rel_tol=1e-10, abs_tol=tolerance),
        },
        "cooperative_attribution_gate": {
            "all_subsets_valid": valid_count == total_count,
            "efficiency_passed": math.isclose(
                full_delta, canonical_sum, rel_tol=1e-10, abs_tol=tolerance
            ),
            "enabled": False,
            "reason": "No cooperative attribution is exported in this release.",
        },
    }


def attach_conditional_sensitivity(
    claim: ScientificClaim, registry: CostRegistry
) -> ScientificClaim:
    admitted = [candidate for candidate in claim.classical_candidates if candidate.admitted]
    selected: CandidateAudit | None = None
    if claim.minimizing_baseline is not None:
        selected = next(
            (
                candidate
                for candidate in admitted
                if candidate.candidate_id == claim.minimizing_baseline
            ),
            None,
        )
    if selected is None and admitted:
        selected = admitted[0]
    diagnostic = (
        {"status": "undefined_without_admitted_alignment"}
        if selected is None
        else conditional_sensitivity(claim, selected, registry)
    )
    diagnostics = dict(claim.diagnostics)
    diagnostics["conditional_sensitivity"] = diagnostic
    return replace(claim, diagnostics=diagnostics)
