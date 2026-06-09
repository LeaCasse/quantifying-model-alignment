import pytest

from qmaudit.enums import AccessType, OutputType, ResourceType
from qmaudit.models import AccuracySpec, ComparisonModel, PreprocessingSpec


def make_model(**overrides):
    payload = {
        "model_id": "q",
        "claim_id": "claim",
        "task_id": "search",
        "input_type": "predicate",
        "oracle_type": "phase_oracle",
        "output_type": OutputType.CLASSICAL_INDEX,
        "access_type": AccessType.BLACK_BOX,
        "preprocessing": PreprocessingSpec(),
        "accuracy": AccuracySpec(epsilon=0.01, delta=0.05),
        "resource_types": (ResourceType.QUERY,),
        "cost_model_id": "sqrt_n",
        "parameters": {"coefficient": 1.0},
    }
    payload.update(overrides)
    return ComparisonModel(**payload)


def test_accuracy_validation():
    with pytest.raises(ValueError):
        AccuracySpec(epsilon=0.0, delta=0.05)
    with pytest.raises(ValueError):
        AccuracySpec(epsilon=0.1, delta=1.0)


def test_reusable_preprocessing_requires_cost_id():
    with pytest.raises(ValueError):
        PreprocessingSpec(reusable=True)


def test_comparison_model_requires_resources():
    with pytest.raises(ValueError):
        make_model(resource_types=())


def test_comparison_model_parameters_are_immutable():
    model = make_model()
    with pytest.raises(TypeError):
        model.parameters["coefficient"] = 2.0
