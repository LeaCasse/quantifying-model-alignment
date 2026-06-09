import numpy as np
import pytest

from qmaudit.costs import (
    GroverCostParameters,
    grover_amortization_threshold,
    grover_bilateral_costs,
    grover_dominant_exponents,
    grover_native_query_costs,
    hhl_output_penalty,
)


def test_grover_native_blackbox_advantage_is_sqrt_n():
    N = np.array([16.0, 256.0])
    q, c = grover_native_query_costs(N)
    np.testing.assert_allclose(c / q, np.sqrt(N))


def test_shared_predicate_cost_cancels_from_grover_ratio():
    N = np.array([16.0, 256.0, 4096.0])
    quantum = GroverCostParameters(evaluation_exponent=0.25, query_exponent=0.5)
    classical = GroverCostParameters(evaluation_exponent=0.25, query_exponent=1.0)
    q, c = grover_bilateral_costs(N, quantum, classical)
    np.testing.assert_allclose(c / q, np.sqrt(N))


def test_quantum_build_cost_can_remove_asymptotic_advantage():
    gamma_q, gamma_c = grover_dominant_exponents(1.25, 0.0, -np.inf, 0.0)
    assert gamma_q == pytest.approx(1.25)
    assert gamma_c == pytest.approx(1.0)
    assert gamma_c - gamma_q < 0


def test_amortization_reduces_quantum_cost():
    N = np.array([256.0, 4096.0])
    one_shot = GroverCostParameters(build_coefficient=1.0, build_exponent=1.25, repetitions=1)
    amortized = GroverCostParameters(build_coefficient=1.0, build_exponent=1.25, repetitions=256)
    classical = GroverCostParameters(query_exponent=1.0)
    q_one, _ = grover_bilateral_costs(N, one_shot, classical)
    q_amortized, _ = grover_bilateral_costs(N, amortized, classical)
    assert np.all(q_amortized < q_one)


def test_amortization_threshold_is_positive_when_runtime_advantage_exists():
    N = np.array([256.0, 4096.0])
    quantum = GroverCostParameters(build_coefficient=1.0, build_exponent=1.25)
    classical = GroverCostParameters(query_exponent=1.0)
    threshold = grover_amortization_threshold(N, quantum, classical)
    assert np.all(np.isfinite(threshold))
    assert np.all(threshold > 0)


def test_hhl_full_readout_penalty_is_at_least_one():
    N = np.array([16.0, 256.0, 4096.0])
    assert np.all(hhl_output_penalty(N) >= 1.0)


def test_hhl_task_costs_are_ordered_and_positive():
    from qmaudit.costs import (
        HHLCostParameters,
        hhl_full_output_size_lower_bound,
        hhl_k_entry_recovery_proxy,
        hhl_observable_estimation_proxy,
        hhl_state_preparation_proxy,
    )
    N = np.array([16.0, 256.0, 4096.0])
    p = HHLCostParameters(entries_exponent=0.5)
    state = hhl_state_preparation_proxy(N, p)
    observable = hhl_observable_estimation_proxy(N, p)
    k_entry = hhl_k_entry_recovery_proxy(N, p)
    full = hhl_full_output_size_lower_bound(N, p)
    assert np.all(state > 0)
    assert np.all(observable > state)
    assert np.all(k_entry >= observable)
    assert np.allclose(full, N)


def test_hhl_output_size_lower_bound_relative_to_proxy_depends_on_kappa_regime():
    from qmaudit.costs import HHLCostParameters, hhl_full_output_size_lower_bound, hhl_state_preparation_proxy
    N = np.array([2.0**20])
    low = HHLCostParameters(kappa_exponent=0.0)
    high = HHLCostParameters(kappa_exponent=0.5)
    low_penalty = hhl_full_output_size_lower_bound(N, low) / hhl_state_preparation_proxy(N, low)
    high_penalty = hhl_full_output_size_lower_bound(N, high) / hhl_state_preparation_proxy(N, high)
    assert low_penalty[0] > high_penalty[0]


def test_conjugate_gradient_cost_scales_with_sparsity_and_kappa():
    from qmaudit.costs import HHLCostParameters, conjugate_gradient_upper_bound
    N = np.array([1024.0])
    base = conjugate_gradient_upper_bound(N, HHLCostParameters())
    harder = conjugate_gradient_upper_bound(N, HHLCostParameters(sparsity_coefficient=4.0, kappa_coefficient=16.0))
    assert harder[0] > base[0]


def test_hhl_rejects_invalid_sparsity_and_condition_number_domains():
    from qmaudit.costs import HHLCostParameters, hhl_parameter_curves
    import pytest
    N = np.array([16.0])
    with pytest.raises(ValueError, match=r"s\(N\)"):
        hhl_parameter_curves(N, HHLCostParameters(sparsity_coefficient=32.0))
    with pytest.raises(ValueError, match="kappa"):
        hhl_parameter_curves(N, HHLCostParameters(kappa_coefficient=0.5))


def test_recommendation_rejects_rank_outside_matrix_dimension():
    from qmaudit.costs import RecommendationCostParameters, recommendation_rank_curve
    import pytest
    with pytest.raises(ValueError, match="rank"):
        recommendation_rank_curve(np.array([16.0]), RecommendationCostParameters(rank_coefficient=32.0))


def test_recommendation_rejects_non_accuracy_precision():
    from qmaudit.costs import RecommendationCostParameters
    import pytest
    with pytest.raises(ValueError, match="epsilon"):
        RecommendationCostParameters(precision=1.0)
