import pytest

from qmaudit.enums import ParetoRelation, ResourceType
from qmaudit.resources import (
    ResourceVector,
    ScalarizationPolicy,
    pareto_dominates,
    pareto_relation,
)


def test_resource_vector_rejects_empty_and_negative():
    with pytest.raises(ValueError):
        ResourceVector()
    with pytest.raises(ValueError):
        ResourceVector(query=-1.0)


def test_single_resource_scalarization():
    vector = ResourceVector(query=5.0, depth=10.0)
    policy = ScalarizationPolicy.single_resource(ResourceType.QUERY)
    assert policy.scalarize(vector) == pytest.approx(5.0)


def test_scalarization_requires_present_resource():
    vector = ResourceVector(query=5.0)
    policy = ScalarizationPolicy.single_resource(ResourceType.DEPTH)
    with pytest.raises(ValueError):
        policy.scalarize(vector)


def test_pareto_dominance():
    left = ResourceVector(query=4.0, depth=8.0)
    right = ResourceVector(query=5.0, depth=8.0)
    assert pareto_dominates(left, right)
    assert not pareto_dominates(right, left)


def test_pareto_relation_distinguishes_equal_and_incomparable():
    equal_left = ResourceVector(query=4.0, depth=8.0)
    equal_right = ResourceVector(query=4.0, depth=8.0)
    assert pareto_relation(equal_left, equal_right) is ParetoRelation.EQUAL

    quantum = ResourceVector(query=4.0, depth=10.0)
    classical = ResourceVector(query=5.0, depth=8.0)
    assert pareto_relation(quantum, classical) is ParetoRelation.INCOMPARABLE


def test_scalarization_declares_units_and_reference_scales():
    policy = ScalarizationPolicy.single_resource(ResourceType.QUERY)
    payload = policy.to_dict()
    assert payload["units"] == {"query": "oracle_calls"}
    assert payload["reference_scales"] == {"query": 1.0}
    assert payload["dimensionless_output"] is True


def test_resource_registry_separates_qram_qrom_and_ft_placeholder():
    from pathlib import Path

    from qmaudit.configuration import ConfigRegistry
    from qmaudit.resources import build_resource_model_registry

    root = Path(__file__).resolve().parents[1]
    registry = build_resource_model_registry(ConfigRegistry(root))
    qram = registry.for_cost_model("recommendation_quantum_structured_proxy")
    assert qram.technology_model == "idealized_qram"
    assert qram.accounting_scope == "query_level"
    assert qram.certification_ceiling == "query_level"
    qrom = next(item for item in registry.contracts if item.technology_model == "compiled_qrom")
    assert qrom.accounting_scope == "logical_circuit"
    assert qrom.scalarization_allowed is False
    ft = next(
        item for item in registry.contracts if item.technology_model == "fault_tolerant_placeholder"
    )
    assert ft.value_status == "unknown"
    assert ft.scalarization_allowed is False
