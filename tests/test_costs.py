import numpy as np
import pytest

from qmaudit.costs import (
    GroverCostParameters,
    grover_advantage_crossings,
    grover_advantage_ratio,
    grover_amortization_threshold,
    grover_bilateral_costs,
    grover_dominant_exponents,
    grover_exponent_regime,
    grover_native_query_costs,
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


def test_grover_regime_classifier_distinguishes_alignment_outcomes():
    assert grover_exponent_regime(1.25, 1.0) == "classical_advantage"
    assert grover_exponent_regime(1.0, 1.0) == "coefficient_dependent"
    assert grover_exponent_regime(0.8, 1.0) == "attenuated_quantum_advantage"
    assert grover_exponent_regime(0.5, 1.0) == "grover_quadratic_preserved"
    assert grover_exponent_regime(0.25, 1.0) == "super_grover_end_to_end_gap"


def test_shared_evaluation_exponent_translates_both_sides_without_changing_gap():
    native = grover_dominant_exponents(-np.inf, 0.0, -np.inf, 0.0)
    shared = grover_dominant_exponents(-np.inf, 0.25, -np.inf, 0.25)
    assert native == pytest.approx((0.5, 1.0))
    assert shared == pytest.approx((0.75, 1.25))
    assert native[1] - native[0] == pytest.approx(shared[1] - shared[0])


def test_declared_grover_numeric_examples_match_exact_model_values():
    N = np.array([2.0**20])
    classical = GroverCostParameters(query_exponent=1.0)
    one_shot = GroverCostParameters(build_coefficient=1.0, build_exponent=1.25, repetitions=1)
    amortized = GroverCostParameters(build_coefficient=1.0, build_exponent=1.25, repetitions=256)
    assert grover_advantage_ratio(N, one_shot, classical)[0] == pytest.approx(0.031249046354786536)
    assert grover_advantage_ratio(N, amortized, classical)[0] == pytest.approx(7.937984496124031)


def test_identically_equal_cost_models_have_no_isolated_crossover():
    same = GroverCostParameters(query_exponent=1.0)
    crossings = grover_advantage_crossings(same, same, log2_min=1.0, log2_max=8.0)
    assert crossings.size == 0


def test_amortized_build_has_large_finite_crossover_near_two_to_32():
    quantum = GroverCostParameters(build_coefficient=1.0, build_exponent=1.25, repetitions=256)
    classical = GroverCostParameters(query_exponent=1.0, repetitions=256)
    crossings = grover_advantage_crossings(quantum, classical, log2_min=4.0, log2_max=40.0)
    assert crossings.size == 1
    assert np.log2(crossings[0]) == pytest.approx(31.9999119415, abs=1e-6)
    ratio = grover_advantage_ratio(np.array([crossings[0]]), quantum, classical)[0]
    assert ratio == pytest.approx(1.0, abs=1e-12)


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
    from qmaudit.costs import (
        HHLCostParameters,
        hhl_full_output_size_lower_bound,
        hhl_state_preparation_proxy,
    )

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
    harder = conjugate_gradient_upper_bound(
        N, HHLCostParameters(sparsity_coefficient=4.0, kappa_coefficient=16.0)
    )
    assert harder[0] > base[0]


def test_hhl_rejects_invalid_sparsity_and_condition_number_domains():
    import pytest

    from qmaudit.costs import HHLCostParameters, hhl_parameter_curves

    N = np.array([16.0])
    with pytest.raises(ValueError, match=r"s\(N\)"):
        hhl_parameter_curves(N, HHLCostParameters(sparsity_coefficient=32.0))
    with pytest.raises(ValueError, match="kappa"):
        hhl_parameter_curves(N, HHLCostParameters(kappa_coefficient=0.5))


def test_recommendation_rejects_rank_outside_matrix_dimension():
    import pytest

    from qmaudit.costs import RecommendationCostParameters, recommendation_rank_curve

    with pytest.raises(ValueError, match="rank"):
        recommendation_rank_curve(
            np.array([16.0]), RecommendationCostParameters(rank_coefficient=32.0)
        )


def test_recommendation_rejects_non_accuracy_precision():
    import pytest

    from qmaudit.costs import RecommendationCostParameters

    with pytest.raises(ValueError, match="epsilon"):
        RecommendationCostParameters(precision=1.0)


def test_recommendation_dimensionless_conditioning_parameters_are_at_least_one():
    from qmaudit.costs import RecommendationCostParameters

    with pytest.raises(ValueError, match="at least one"):
        RecommendationCostParameters(kappa_coefficient=0.5)
    with pytest.raises(ValueError, match="at least one"):
        RecommendationCostParameters(norm_ratio_coefficient=0.5)
