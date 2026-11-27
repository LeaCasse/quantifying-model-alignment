from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from qmaudit.proof_obligations import CostInterval, ratio_interval, sum_cost_intervals
from qmaudit.resources import certification_ceiling_leq, meet_certification_ceilings
from qru_registerization.coherent_bounds import (
    coherent_control_tail_bound,
    optimize_coherent_control_tail_bound,
)
from qru_registerization.readout_geometry import canonical_axis_certificate

ROOT = Path(__file__).resolve().parents[1]


def test_positive_interval_ratio_transport():
    ratio = ratio_interval(CostInterval(8.0, 10.0), CostInterval(2.0, 4.0))
    assert ratio.lower == pytest.approx(2.0)
    assert ratio.upper == pytest.approx(5.0)
    exact = sum_cost_intervals((CostInterval.exact(2.0), CostInterval.exact(3.0)))
    assert exact == CostInterval.exact(5.0)
    with pytest.raises(ValueError):
        CostInterval(0.0, 1.0)


def test_resource_ceiling_is_a_partial_meet():
    assert certification_ceiling_leq("query_level", "logical_circuit")
    assert not certification_ceiling_leq("empirical_only", "query_level")
    assert meet_certification_ceilings("end_to_end_model", "query_level") == "query_level"
    assert meet_certification_ceilings("empirical_only", "empirical_only") == "empirical_only"
    assert meet_certification_ceilings("empirical_only", "logical_circuit") == "qualitative_only"


def test_axis_orientation_certificate_detects_ties_and_is_antipode_invariant():
    stable = canonical_axis_certificate(np.array([-0.9, 0.3, 0.1]))
    opposite = canonical_axis_certificate(np.array([0.9, -0.3, -0.1]))
    assert stable.locally_stable
    assert np.allclose(stable.oriented_axis, opposite.oriented_axis)
    tied = canonical_axis_certificate(np.array([1.0, -1.0, 0.0]))
    assert not tied.locally_stable


def test_coherent_tail_bound_covers_branchwise_rms_error():
    for probability in np.linspace(0.0, 1.0, 31):
        optimized = optimize_coherent_control_tail_bound(
            float(probability), 4, 3, 0.73, taper="sine"
        )
        assert optimized.passed
        direct = coherent_control_tail_bound(
            float(probability),
            4,
            3,
            0.73,
            probability_tolerance=optimized.probability_tolerance,
            taper="sine",
        )
        assert direct.theorem_bound == pytest.approx(optimized.theorem_bound)


def test_generated_proof_obligations_are_complete():
    payload = json.loads(
        (ROOT / "outputs" / "audit" / "proof_obligations.json").read_text(encoding="utf-8")
    )
    certificates = payload["alignment_soundness"]
    assert certificates
    assert all(item["passed"] for item in certificates)
    assert max(item["transport_relative_residual"] for item in certificates) <= 1e-12
    assert payload["hhl_total_interval_gate"]["passed"] is True
    assert payload["qru_axis_orientation"]["locally_stable"] is True
    assert payload["qru_axis_orientation"]["gauge_axis_drift_deg"] <= 1e-12
    assert all(item["passed"] for item in payload["qru_coherent_tail_bounds"])
