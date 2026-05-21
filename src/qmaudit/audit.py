from __future__ import annotations

import math
from typing import Mapping

import numpy as np


def robust_aligned_advantage(quantum_cost: np.ndarray, classical_costs: list[np.ndarray]) -> np.ndarray:
    """Worst-case advantage over admissible classical baselines."""
    if not classical_costs:
        raise ValueError("At least one admissible classical baseline is required.")
    stacked = np.vstack(classical_costs)
    best_classical = np.min(stacked, axis=0)
    return best_classical / quantum_cost


def signed_penalty(quantum_penalty: float, classical_penalty: float) -> float:
    """Log penalty difference: positive means realignment hurts quantum more."""
    if quantum_penalty <= 0 or classical_penalty <= 0:
        raise ValueError("Penalties must be positive.")
    return math.log(quantum_penalty) - math.log(classical_penalty)


def dominant_penalty(penalties: Mapping[str, float]) -> str:
    if not penalties:
        return "none"
    return max(penalties, key=lambda key: abs(penalties[key]))
