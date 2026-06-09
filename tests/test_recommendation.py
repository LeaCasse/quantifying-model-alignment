import numpy as np

from qmaudit.costs import (
    RecommendationCostParameters,
    recommendation_explicit_access_cost,
    recommendation_structured_cost,
)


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
    ratio_given = recommendation_structured_cost(N, c_run) / recommendation_structured_cost(N, q_run)
    ratio_build = recommendation_structured_cost(N, c_build) / recommendation_structured_cost(N, q_build)
    assert abs(ratio_build[0] - 1.0) < abs(ratio_given[0] - 1.0)
