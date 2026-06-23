import pytest

from qmaudit.domains import domain_registry_rows, validate_cost_domain
from qmaudit.enums import AccessType, OutputType, ResourceType
from qmaudit.models import AccuracySpec, ComparisonModel, PreprocessingSpec


def _model(cost_model_id="grover_search_cost", params=None):
    return ComparisonModel(
        model_id="m",
        claim_id="c",
        task_id="t",
        input_type="predicate",
        oracle_type="phase_oracle",
        output_type=OutputType.CLASSICAL_INDEX,
        access_type=AccessType.BLACK_BOX,
        preprocessing=PreprocessingSpec(),
        accuracy=AccuracySpec(0.01, 0.05),
        resource_types=(ResourceType.WALL_TIME,),
        cost_model_id=cost_model_id,
        parameters=params or {},
    )


def test_grover_invalid_repetition_rejected():
    with pytest.raises(ValueError):
        validate_cost_domain(_model(params={"repetitions": 0}))


def test_domain_registry_contains_core_families():
    families = {row["task_family"] for row in domain_registry_rows()}
    assert {"Grover", "HHL", "Recommendation"} <= families
