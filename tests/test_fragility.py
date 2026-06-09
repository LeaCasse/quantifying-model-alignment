import numpy as np
import pytest

from qmaudit.audit import (
    aligned_advantage,
    aligned_power_exponent,
    joint_penalty,
    native_advantage,
    robust_aligned_advantage,
    verify_advantage_factorization,
)
from qmaudit.fragility import conditional_penalty, signed_log_penalty


def test_factorization_identity():
    q_native = np.array([2.0, 4.0])
    c_native = np.array([8.0, 16.0])
    q_aligned = np.array([4.0, 12.0])
    c_aligned = np.array([8.0, 24.0])
    verify_advantage_factorization(
        native_advantage(c_native, q_native),
        aligned_advantage(c_aligned, q_aligned),
        joint_penalty(q_aligned, q_native),
        joint_penalty(c_aligned, c_native),
    )


def test_raa_monotonicity_under_baseline_enlargement():
    q = np.array([2.0, 4.0])
    small, _ = robust_aligned_advantage(q, [np.array([8.0, 16.0]), np.array([6.0, 12.0])])
    large, _ = robust_aligned_advantage(
        q,
        [np.array([8.0, 16.0]), np.array([6.0, 12.0]), np.array([4.0, 8.0])],
    )
    assert np.all(large <= small)


def test_conditional_penalty_composition():
    native = np.array([2.0, 4.0])
    after_s = np.array([4.0, 8.0])
    after_s_k = np.array([12.0, 24.0])
    delta_s = conditional_penalty(after_s, native)
    delta_k_given_s = conditional_penalty(after_s_k, after_s)
    delta_joint = conditional_penalty(after_s_k, native)
    assert np.allclose(delta_joint, delta_s * delta_k_given_s)


def test_signed_log_penalty_sign():
    rho = signed_log_penalty(np.array([2.0]), np.array([1.0]))
    assert rho[0] > 0


def test_aligned_power_exponent_regimes():
    assert aligned_power_exponent(2.0, 1.0) == 1.0
    assert aligned_power_exponent(1.0, 1.0) == 0.0
    assert aligned_power_exponent(1.0, 2.0) == -1.0


def test_signed_log_penalty_rejects_nonpositive():
    with pytest.raises(ValueError):
        signed_log_penalty(np.array([0.0]), np.array([1.0]))
