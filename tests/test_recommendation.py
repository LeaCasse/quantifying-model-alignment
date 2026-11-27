import csv
from pathlib import Path

import numpy as np
import pytest

from qmaudit.costs import (
    RecommendationCostParameters,
    recommendation_explicit_access_cost,
    recommendation_structured_cost,
)

ROOT = Path(__file__).resolve().parents[1]


def test_structured_cost_is_polylog_when_dimension_power_zero():
    N = np.array([2.0**10, 2.0**20])
    p = RecommendationCostParameters(
        rank_coefficient=2.0,
        precision=0.5,
        log_power=2.0,
        rank_power=2.0,
        precision_power=1.0,
        dimension_power=0.0,
    )
    values = recommendation_structured_cost(N, p)
    assert np.isclose(values[1] / values[0], 4.0)


def test_matched_sq_ratio_removes_ambient_dimension_growth():
    N = np.array([2.0**10, 2.0**20])
    q = RecommendationCostParameters(
        rank_coefficient=2.0,
        precision=0.5,
        log_power=2.0,
        rank_power=2.0,
        precision_power=1.0,
    )
    c = RecommendationCostParameters(
        rank_coefficient=2.0,
        precision=0.5,
        log_power=2.0,
        rank_power=6.0,
        precision_power=4.0,
    )
    ratio = recommendation_structured_cost(N, c) / recommendation_structured_cost(N, q)
    assert np.allclose(ratio, ratio[0])
    assert ratio[0] > 1.0


def test_survival_against_explicit_access_tends_down():
    N = np.array([2.0**10, 2.0**20])
    q = RecommendationCostParameters(rank_coefficient=2.0, precision=0.5)
    c = RecommendationCostParameters(
        rank_coefficient=2.0,
        precision=0.5,
        rank_power=6.0,
        precision_power=4.0,
    )
    q_cost = recommendation_structured_cost(N, q)
    sq_cost = recommendation_structured_cost(N, c)
    explicit = recommendation_explicit_access_cost(N)
    survival = (sq_cost / q_cost) / (explicit / q_cost)
    assert survival[1] < survival[0]


def test_shared_build_pushes_matched_ratio_toward_one():
    N = np.array([2.0**20])
    q_run = RecommendationCostParameters(rank_coefficient=2.0, precision=0.5)
    c_run = RecommendationCostParameters(
        rank_coefficient=2.0,
        precision=0.5,
        rank_power=6.0,
        precision_power=4.0,
    )
    q_build = RecommendationCostParameters(
        rank_coefficient=2.0,
        precision=0.5,
        build_coefficient=1.0,
        build_exponent=1.0,
        build_log_power=1.0,
    )
    c_build = RecommendationCostParameters(
        rank_coefficient=2.0,
        precision=0.5,
        rank_power=6.0,
        precision_power=4.0,
        build_coefficient=1.0,
        build_exponent=1.0,
        build_log_power=1.0,
    )
    ratio_given = recommendation_structured_cost(N, c_run) / recommendation_structured_cost(
        N, q_run
    )
    ratio_build = recommendation_structured_cost(N, c_build) / recommendation_structured_cost(
        N, q_build
    )
    assert abs(ratio_build[0] - 1.0) < abs(ratio_given[0] - 1.0)


def test_conditioning_and_norm_dependencies_are_executed_when_declared():
    N = np.array([2.0**10, 2.0**20])
    base = RecommendationCostParameters(
        rank_coefficient=2.0,
        precision=0.5,
        kappa_coefficient=1.0,
        kappa_exponent=0.25,
        norm_ratio_coefficient=1.0,
        norm_ratio_exponent=0.1,
    )
    active = RecommendationCostParameters(
        rank_coefficient=2.0,
        precision=0.5,
        kappa_coefficient=1.0,
        kappa_exponent=0.25,
        norm_ratio_coefficient=1.0,
        norm_ratio_exponent=0.1,
        kappa_power=2.0,
        norm_ratio_power=1.0,
    )
    base_cost = recommendation_structured_cost(N, base)
    active_cost = recommendation_structured_cost(N, active)
    expected_growth = (N[1] / N[0]) ** (2.0 * 0.25 + 0.1)
    assert (active_cost[1] / base_cost[1]) / (active_cost[0] / base_cost[0]) == pytest.approx(
        expected_growth
    )


def test_recommendation_theorem_class_is_not_numeric_proxy():
    with (ROOT / "outputs" / "audit" / "claims.csv").open(newline="", encoding="utf-8") as handle:
        rows = {row["claim_id"]: row for row in csv.DictReader(handle)}
    theorem = rows["recommendation:theorem_class_access"]
    numeric = rows["recommendation:matched_sample_query"]
    assert theorem["claim_status"] == "THEOREM_CLASS"
    assert theorem["claim_target"] == "scaling_exponent"
    assert theorem["ratio_evidence"] == "undefined"
    assert theorem["raa"] == ""
    assert numeric["claim_status"] == "STYLIZED_SCENARIO"
    assert numeric["ratio_evidence"] == "stylized_estimate"


def test_recommendation_scaling_statement_is_qualified():
    with (ROOT / "outputs" / "audit" / "claims.csv").open(newline="", encoding="utf-8") as handle:
        rows = {row["claim_id"]: row for row in csv.DictReader(handle)}
    statement = rows["recommendation:theorem_class_access"]
    assert "ambient_dimension" in statement["scaling_status"]
    assert statement["raa"] == ""
