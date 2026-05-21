import numpy as np

from qmaudit.costs import grover_advantage, hhl_output_penalty


def test_grover_blackbox_advantage_is_sqrt_n():
    N = np.array([16.0, 256.0])
    np.testing.assert_allclose(grover_advantage(N, 0.0), np.sqrt(N))


def test_grover_alpha_half_is_constant():
    N = np.array([16.0, 256.0, 4096.0])
    np.testing.assert_allclose(grover_advantage(N, 0.5), np.ones_like(N))


def test_hhl_full_readout_penalty_is_at_least_one():
    N = np.array([16.0, 256.0, 4096.0])
    assert np.all(hhl_output_penalty(N) >= 1.0)
