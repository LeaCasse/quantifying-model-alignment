import csv
import json
from pathlib import Path

import numpy as np

from qmaudit.admissibility import assess_admissibility
from qmaudit.alignment import (
    EndToEndPolicy,
    FullOutputPolicy,
    MatchedAccessPolicy,
    NativeQueryPolicy,
)
from qmaudit.cost_registry import build_default_cost_registry
from qmaudit.enums import AccessType, OutputType, ResourceType
from qmaudit.models import AccuracySpec, ComparisonModel, PreprocessingSpec

ROOT = Path(__file__).resolve().parents[1]


def make_model(model_id: str, **overrides) -> ComparisonModel:
    payload = {
        "model_id": model_id,
        "claim_id": "grover",
        "task_id": "marked_item_search",
        "input_type": "predicate",
        "oracle_type": "phase_oracle",
        "output_type": OutputType.CLASSICAL_INDEX,
        "access_type": AccessType.BLACK_BOX,
        "preprocessing": PreprocessingSpec(),
        "accuracy": AccuracySpec(epsilon=0.01, delta=0.05),
        "resource_types": (ResourceType.QUERY,),
        "cost_model_id": f"{model_id}_cost",
    }
    payload.update(overrides)
    return ComparisonModel(**payload)


def test_native_query_models_are_admissible():
    report = assess_admissibility(make_model("q"), make_model("c"), NativeQueryPolicy())
    assert report.admissible
    assert report.violations == ()


def test_task_mismatch_is_rejected():
    report = assess_admissibility(
        make_model("q"),
        make_model("c", task_id="minimum_finding"),
        NativeQueryPolicy(),
    )
    assert not report.admissible
    assert {violation.dimension for violation in report.violations} == {"task"}


def test_output_mismatch_requires_output_policy():
    q = make_model("q", output_type=OutputType.QUANTUM_STATE)
    c = make_model("c", output_type=OutputType.CLASSICAL_VECTOR)
    native = assess_admissibility(q, c, MatchedAccessPolicy(AccessType.BLACK_BOX))
    assert not native.admissible
    assert "output" in {violation.dimension for violation in native.violations}

    aligned = assess_admissibility(q, c, FullOutputPolicy())
    assert aligned.admissible
    assert aligned.aligned_pair is not None
    assert aligned.aligned_pair.quantum_aligned.output_type is OutputType.CLASSICAL_VECTOR


def test_access_mismatch_is_fixed_by_matched_access_policy():
    q = make_model("q", access_type=AccessType.QUANTUM_ORACLE)
    c = make_model("c", access_type=AccessType.EXPLICIT)
    report = assess_admissibility(q, c, MatchedAccessPolicy(AccessType.SAMPLE_QUERY))
    assert report.admissible
    assert report.aligned_pair is not None
    assert report.aligned_pair.aligned_dimensions == ("access", "oracle")


def test_accuracy_mismatch_is_rejected():
    q = make_model("q")
    c = make_model("c", accuracy=AccuracySpec(epsilon=0.1, delta=0.05))
    report = assess_admissibility(q, c, NativeQueryPolicy())
    assert not report.admissible
    assert "accuracy" in {violation.dimension for violation in report.violations}


def test_resource_mismatch_is_rejected_without_e2e_alignment():
    q = make_model("q", resource_types=(ResourceType.QUERY, ResourceType.DEPTH))
    c = make_model("c", resource_types=(ResourceType.QUERY,))
    report = assess_admissibility(q, c, MatchedAccessPolicy(AccessType.BLACK_BOX))
    assert not report.admissible
    assert "resources" in {violation.dimension for violation in report.violations}


def test_end_to_end_policy_adds_required_resources_to_both_models():
    report = assess_admissibility(make_model("q"), make_model("c"), EndToEndPolicy())
    assert report.admissible
    pair = report.aligned_pair
    assert pair is not None
    assert ResourceType.PREPROCESSING in pair.quantum_aligned.resource_types
    assert ResourceType.ABSTRACT_COST in pair.classical_aligned.resource_types


def test_missing_cost_model_is_a_structured_candidate_rejection():
    q = make_model("q", cost_model_id="grover_native_quantum_query")
    c = make_model("c", cost_model_id="unregistered_candidate_cost")
    report = assess_admissibility(
        q,
        c,
        NativeQueryPolicy(),
        registry=build_default_cost_registry(),
        problem_sizes=np.array([16.0, 32.0]),
        require_executed_trace=True,
    )
    assert not report.admissible
    violation = next(item for item in report.violations if item.code == "MISSING_COST_MODEL")
    assert violation.category == "cost"
    assert violation.missing_cost_model_id == "unregistered_candidate_cost"


def test_cost_domain_failure_is_a_structured_candidate_rejection():
    q = make_model("q", cost_model_id="grover_native_quantum_query")
    c = make_model(
        "c",
        cost_model_id="grover_search_cost",
        parameters={"repetitions": 0.0},
    )
    report = assess_admissibility(
        q,
        c,
        NativeQueryPolicy(),
        registry=build_default_cost_registry(),
        problem_sizes=np.array([16.0, 32.0]),
        require_executed_trace=True,
    )
    assert not report.admissible
    violation = next(item for item in report.violations if item.code == "COST_DOMAIN_FAILURE")
    assert violation.category == "domain"
    assert violation.domain_predicate.startswith("Grover domain:")
    assert ("failed_side", "classical") in violation.observed_parameters


def test_generated_admissibility_outputs_are_canonical_claim_candidates():
    summary = json.loads(
        (ROOT / "outputs" / "release" / "scientific_summary.json").read_text(encoding="utf-8")
    )
    expected_admitted = {
        (claim_id, candidate["candidate_id"])
        for claim_id, claim in summary["claims"].items()
        for candidate in claim["models"]["classical_candidates"]
        if candidate["admitted"]
    }
    expected_rejected = {
        (claim_id, candidate["candidate_id"])
        for claim_id, claim in summary["claims"].items()
        for candidate in claim["models"]["classical_candidates"]
        if not candidate["admitted"]
    }
    with (ROOT / "outputs" / "audit" / "admissibility_candidates.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        candidates = list(csv.DictReader(handle))
    with (ROOT / "outputs" / "audit" / "admissibility_rejections.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        rejections = list(csv.DictReader(handle))
    assert {(row["claim_id"], row["candidate_id"]) for row in candidates} == expected_admitted
    assert {(row["claim_id"], row["candidate_id"]) for row in rejections} == expected_rejected
    assert all(int(row["executed_conversion_count"]) >= 0 for row in candidates)
