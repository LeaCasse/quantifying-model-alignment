import pytest

from qmaudit.enums import ResourceType
from qmaudit.resources import ResourceVector, ScalarizationPolicy, pareto_dominates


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
