from __future__ import annotations

import numpy as np


def grover_costs(N: np.ndarray, oracle_exponent: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Return stylised quantum/classical costs for Grover-style search.

    Quantum: sqrt(N) * N^alpha.
    Classical: N.
    """
    N = np.asarray(N, dtype=float)
    quantum = np.sqrt(N) * np.power(N, oracle_exponent)
    classical = N
    return quantum, classical


def grover_advantage(N: np.ndarray, oracle_exponent: float = 0.0) -> np.ndarray:
    q, c = grover_costs(N, oracle_exponent)
    return c / q


def hhl_costs(
    N: np.ndarray,
    kappa: float = 10.0,
    epsilon: float = 1e-2,
    full_readout: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return stylised HHL-state and classical dense-solver costs.

    Quantum state-preparation proxy: log2(N)^2 * kappa^2 / epsilon.
    Full readout adds N.
    Classical dense baseline proxy: N^3.
    """
    N = np.asarray(N, dtype=float)
    state_cost = np.log2(N) ** 2 * (kappa**2) / epsilon
    quantum = state_cost + (N if full_readout else 0.0)
    classical = N**3
    return quantum, classical


def hhl_output_penalty(N: np.ndarray, kappa: float = 10.0, epsilon: float = 1e-2) -> np.ndarray:
    q_state, _ = hhl_costs(N, kappa=kappa, epsilon=epsilon, full_readout=False)
    q_full, _ = hhl_costs(N, kappa=kappa, epsilon=epsilon, full_readout=True)
    return q_full / q_state
