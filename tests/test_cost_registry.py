import numpy as np
import pytest

from qmaudit.cost_registry import CostRegistry, build_default_cost_registry
from qmaudit.enums import AccessType, OutputType, ResourceType
from qmaudit.models import AccuracySpec, ComparisonModel, PreprocessingSpec


def model(cost_model_id: str) -> ComparisonModel:
    return ComparisonModel(
        model_id="m",
        claim_id="claim",
        task_id="task",
        input_type="input",
        oracle_type=None,
        output_type=OutputType.QUANTUM_STATE,
        access_type=AccessType.QUANTUM_ORACLE,
        preprocessing=PreprocessingSpec(),
        accuracy=AccuracySpec(0.01, 0.05),
        resource_types=(ResourceType.WALL_TIME,),
        cost_model_id=cost_model_id,
        parameters={"kappa": 2.0},
    )


def test_registry_evaluates_with_provenance():
    result = build_default_cost_registry().evaluate(
        model("hhl_state_proxy"), np.array([16.0, 32.0])
    )
    assert result.values.shape == (2,)
    assert result.evidence_type.value == "stylized_proxy"
    assert result.expression


def test_registry_rejects_unknown_model():
    with pytest.raises(KeyError):
        CostRegistry().evaluate(model("unknown"), np.array([16.0]))


def test_registry_rejects_shape_change():
    registry = CostRegistry()
    registry.register(
        "bad",
        lambda m, n: __import__("qmaudit").CostEvaluation(
            m.model_id,
            m.cost_model_id,
            np.array([1.0]),
            __import__("qmaudit").EvidenceType.EXACT,
            "1",
            (),
            (),
            {},
        ),
    )
    with pytest.raises(ValueError):
        registry.evaluate(model("bad"), np.array([2.0, 4.0]))


def test_registry_exposes_state_like_classical_solution_sampler():
    result = build_default_cost_registry().evaluate(
        model("low_rank_sq_solution_sample_proxy"), np.array([16.0, 32.0])
    )
    assert result.evidence_type.value == "stylized_proxy"
    assert "state-like classical interface" in " ".join(result.assumptions)
