from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, state_fidelity

from qru_registerization.experiments.register import (
    _decoded_values,
    _point_statistics,
)
from qru_registerization.interface import (
    InterfaceLayout,
    build_coherent_qae,
    build_qae_interface,
)
from qru_registerization.readout_geometry import orient_axis_to_target


def test_axis_orientation_uses_train_target() -> None:
    bloch = np.asarray([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    target = np.asarray([1.0, -1.0])
    axis, orientation = orient_axis_to_target(np.asarray([0.0, 0.0, -1.0]), bloch, target)
    assert orientation == -1
    assert np.allclose(axis, np.asarray([0.0, 0.0, 1.0]))


def test_exact_half_probability_has_zero_register_error() -> None:
    values = _decoded_values(4, 3)
    result = _point_statistics(
        probability=0.5,
        exact_signed=0.0,
        teacher_signed=0.0,
        decoded_values=values,
        phase_bits=4,
        gamma=0.73,
    )
    assert result["internal_abs_error"] < 1e-12
    assert result["teacher_abs_error"] < 1e-12
    assert result["coherent_infidelity"] < 1e-12


def test_analytic_downstream_infidelity_matches_statevector() -> None:
    phase_bits = 3
    magnitude_bits = 2
    gamma = 0.41
    probability = 0.31
    teacher_signed = -0.18
    theta = float(np.arcsin(np.sqrt(probability)))
    amplitude = np.asarray(
        [
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta), np.cos(theta)],
        ],
        dtype=complex,
    )
    layout = InterfaceLayout(phase_bits, magnitude_bits, target_count=1)
    actual = Statevector.from_instruction(
        build_qae_interface(
            amplitude,
            phase_bits,
            magnitude_bits,
            gamma,
            method="anf",
        )
    )
    ideal_circuit = QuantumCircuit(layout.size)
    ideal_circuit.compose(
        build_coherent_qae(amplitude, phase_bits),
        qubits=[*layout.phase, layout.system],
        inplace=True,
    )
    ideal_circuit.h(layout.targets[0])
    ideal_circuit.rz(2.0 * gamma * teacher_signed, layout.targets[0])
    ideal = Statevector.from_instruction(ideal_circuit)

    result = _point_statistics(
        probability=probability,
        exact_signed=2.0 * probability - 1.0,
        teacher_signed=teacher_signed,
        decoded_values=_decoded_values(phase_bits, magnitude_bits),
        phase_bits=phase_bits,
        gamma=gamma,
    )
    assert np.isclose(
        state_fidelity(actual, ideal),
        1.0 - result["coherent_infidelity"],
        atol=1e-12,
    )
