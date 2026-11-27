"""Exact indexed preparation for an affine binary grid of QRU inputs."""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit


def build_indexed_qru(
    parameters: np.ndarray, address_bits: int, origin: float, spacing: float
) -> QuantumCircuit:
    """Implement SELECT U(x) with the address on the low-order qubits."""
    circuit = QuantumCircuit(address_bits + 1, name="indexed_qru")
    target = address_bits
    for alpha, slope, gamma, offset in parameters:
        circuit.rx(float(alpha), target)
        circuit.ry(float(slope * origin + offset), target)
        for bit in range(address_bits):
            circuit.cry(float(slope * spacing * 2**bit), bit, target)
        circuit.rz(float(gamma), target)
    return circuit
