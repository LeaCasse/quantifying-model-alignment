import numpy as np
import pytest

from qmaudit.audit import robust_aligned_advantage, signed_penalty


def test_robust_aligned_advantage_uses_best_classical_baseline():
    q = np.array([2.0, 4.0])
    c1 = np.array([10.0, 20.0])
    c2 = np.array([6.0, 12.0])
    np.testing.assert_allclose(robust_aligned_advantage(q, [c1, c2]), np.array([3.0, 3.0]))


def test_robust_aligned_advantage_requires_baseline():
    with pytest.raises(ValueError):
        robust_aligned_advantage(np.array([1.0]), [])


def test_signed_penalty_zero_when_symmetric():
    assert signed_penalty(2.0, 2.0) == pytest.approx(0.0)
