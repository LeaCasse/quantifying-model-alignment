from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _positive(values: np.ndarray | float, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.size == 0 or not np.all(np.isfinite(array)) or np.any(array <= 0):
        raise ValueError(f"{name} must contain finite, strictly positive values.")
    return array


def conditional_penalty(cost_after: np.ndarray, cost_before: np.ndarray) -> np.ndarray:
    after = _positive(cost_after, "cost_after")
    before = _positive(cost_before, "cost_before")
    if after.shape != before.shape:
        raise ValueError("Conditional-penalty arrays must have the same shape.")
    return after / before


def signed_log_penalty(
    quantum_penalty: np.ndarray,
    classical_penalty: np.ndarray,
) -> np.ndarray:
    quantum = _positive(quantum_penalty, "quantum_penalty")
    classical = _positive(classical_penalty, "classical_penalty")
    if quantum.shape != classical.shape:
        raise ValueError("Quantum and classical penalties must have the same shape.")
    return np.log(quantum) - np.log(classical)


@dataclass(frozen=True)
class FragilityProfile:
    claim_id: str
    policy_id: str
    problem_sizes: np.ndarray
    rho_by_dimension: Mapping[str, np.ndarray]
    quantum_penalties: Mapping[str, np.ndarray]
    classical_penalties: Mapping[str, np.ndarray]

    def __post_init__(self) -> None:
        sizes = _positive(self.problem_sizes, "problem_sizes")
        if not self.rho_by_dimension:
            raise ValueError("At least one fragility dimension is required.")
        for dimension, rho in self.rho_by_dimension.items():
            values = np.asarray(rho, dtype=float)
            if values.shape != sizes.shape or not np.all(np.isfinite(values)):
                raise ValueError(f"Invalid rho values for dimension '{dimension}'.")
        object.__setattr__(self, "problem_sizes", sizes)


def plot_fragility_vs_size(profile: FragilityProfile, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(7.2, 4.6))
    for dimension, values in profile.rho_by_dimension.items():
        axis.plot(profile.problem_sizes, values, label=dimension)
    axis.axhline(0.0, linewidth=1.0)
    axis.set_xscale("log", base=2)
    axis.set_xlabel("Problem size N")
    axis.set_ylabel("Signed log-penalty rho")
    axis.set_title(f"Fragility profile: {profile.claim_id} ({profile.policy_id})")
    axis.legend()
    axis.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
