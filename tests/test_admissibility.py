from qmaudit.admissibility import assess_admissibility
from qmaudit.alignment import EndToEndPolicy, FullOutputPolicy, MatchedAccessPolicy, NativeQueryPolicy
from qmaudit.enums import AccessType, OutputType, ResourceType
from qmaudit.models import AccuracySpec, ComparisonModel, PreprocessingSpec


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
    assert report.aligned_pair.aligned_dimensions == ("access",)


def test_accuracy_mismatch_is_rejected():
    q = make_model("q")
    c = make_model("c", accuracy=AccuracySpec(epsilon=0.1, delta=0.05))
    report = assess_admissibility(q, c, NativeQueryPolicy())
    assert not report.admissible
    assert "epsilon" in {violation.dimension for violation in report.violations}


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
    assert ResourceType.WALL_TIME in pair.classical_aligned.resource_types
