import pytest

from qmaudit.conversions import make_conversion_edge
from qmaudit.enums import AlignmentDimension, EvidenceType


def test_quantum_state_to_full_vector_is_lower_bound_edge():
    edge = make_conversion_edge(AlignmentDimension.OUTPUT, "quantum_state", "classical_vector")
    assert edge.evidence_type is EvidenceType.LOWER_BOUND
    assert "full_classical_vector" in edge.cost_transform_id


def test_missing_conversion_fails_closed():
    with pytest.raises(ValueError):
        make_conversion_edge(
            AlignmentDimension.INPUT, "amplitude_encoded_state", "explicit_classical"
        )
