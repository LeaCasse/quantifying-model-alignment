import numpy as np
import pytest

from qmaudit.audit import (
    aligned_advantage,
    joint_penalty,
    minimum_cost_ratio,
    native_advantage,
    robust_aligned_advantage,
    signed_penalty,
    survival_factor,
)


def test_minimum_cost_ratio_uses_best_classical_baseline():
    q = np.array([2.0, 4.0])
    c1 = np.array([10.0, 20.0])
    c2 = np.array([6.0, 12.0])
    np.testing.assert_allclose(minimum_cost_ratio(q, [c1, c2]), np.array([3.0, 3.0]))


def test_robust_aligned_advantage_returns_value_and_minimizer():
    q_aligned = np.array([2.0, 4.0, 8.0])
    c1_aligned = np.array([10.0, 12.0, 40.0])
    c2_aligned = np.array([6.0, 20.0, 16.0])
    values, minimizers = robust_aligned_advantage(q_aligned, [c1_aligned, c2_aligned])
    np.testing.assert_allclose(values, np.array([3.0, 3.0, 2.0]))
    np.testing.assert_array_equal(minimizers, np.array([1, 0, 1]))


def test_robust_aligned_advantage_requires_baseline():
    with pytest.raises(ValueError):
        robust_aligned_advantage(np.array([1.0]), [])


def test_advantage_factorization_identity():
    q_native = np.array([2.0, 4.0])
    c_native = np.array([8.0, 20.0])
    q_aligned = np.array([6.0, 8.0])
    c_aligned = np.array([12.0, 30.0])

    native = native_advantage(c_native, q_native)
    aligned = aligned_advantage(c_aligned, q_aligned)
    delta_q = joint_penalty(q_aligned, q_native)
    delta_c = joint_penalty(c_aligned, c_native)

    np.testing.assert_allclose(aligned, native * delta_c / delta_q)
    np.testing.assert_allclose(survival_factor(native, aligned), delta_c / delta_q)


def test_cost_functions_reject_nonpositive_values():
    with pytest.raises(ValueError):
        native_advantage(np.array([1.0]), np.array([0.0]))


def test_cost_functions_reject_shape_mismatch():
    with pytest.raises(ValueError):
        aligned_advantage(np.array([1.0, 2.0]), np.array([1.0]))


def test_signed_penalty_zero_when_symmetric():
    assert signed_penalty(2.0, 2.0) == pytest.approx(0.0)
