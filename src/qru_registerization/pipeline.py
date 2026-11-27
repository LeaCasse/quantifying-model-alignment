from __future__ import annotations

import numpy as np

from .qru import bloch_vector, qru_state, qru_unitary
from .quaternion_geometry import bloch_from_quaternion, su2_to_quaternion


def compute_paths(params: np.ndarray, xs: np.ndarray) -> dict[str, np.ndarray]:
    """Evaluate the QRU state, Bloch, quaternion, and unitary paths."""
    quaternions, bloch_direct, bloch_quaternion, states, unitaries = [], [], [], [], []
    for x in np.asarray(xs, dtype=float):
        unitary = qru_unitary(params, float(x))
        state = qru_state(params, float(x))
        quaternion = su2_to_quaternion(unitary)
        unitaries.append(unitary)
        quaternions.append(quaternion)
        bloch_direct.append(bloch_vector(state))
        bloch_quaternion.append(bloch_from_quaternion(quaternion))
        states.append(state)
    return {
        "xs": np.asarray(xs, dtype=float),
        "quaternions": np.asarray(quaternions, dtype=float),
        "bloch_direct": np.asarray(bloch_direct, dtype=float),
        "bloch_quaternion": np.asarray(bloch_quaternion, dtype=float),
        "states": np.asarray(states, dtype=complex),
        "unitaries": np.asarray(unitaries, dtype=complex),
    }
