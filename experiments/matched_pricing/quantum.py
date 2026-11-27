"""Factorized QAE circuits, exact schedule accounting, and ideal readout validation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import asin, pi, sqrt

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFTGate, StatePreparation, UCRYGate
from qiskit.quantum_info import Statevector
from qiskit.synthesis import synth_mcx_1_clean_b95
from scipy.stats import binom


@dataclass(frozen=True)
class PhaseDesign:
    phase_bits: int
    median_shots: int
    usd_radius: float
    failure_bound: float


def phase_design(span: float, epsilon: float, max_failure: float) -> PhaseDesign:
    bits = 1
    while span * (pi / 2**bits + pi**2 / 2 ** (2 * bits)) > epsilon:
        bits += 1
    shots = 1
    single_failure = 1 - 8 / pi**2
    while binom.sf(shots // 2, shots, single_failure) > max_failure:
        shots += 2
    return PhaseDesign(
        bits,
        shots,
        span * (pi / 2**bits + pi**2 / 2 ** (2 * bits)),
        float(binom.sf(shots // 2, shots, single_failure)),
    )


def payoff_preparation(probabilities, payoff_fractions) -> QuantumCircuit:
    """Load address probabilities and encode payoff as a flag probability."""
    indexes = len(probabilities).bit_length() - 1
    assert 2**indexes == len(probabilities)
    assert len(probabilities) == len(payoff_fractions)
    circuit = QuantumCircuit(indexes + 1, name="payoff_A")
    circuit.append(StatePreparation(np.sqrt(probabilities)), list(range(indexes)))
    angles = (2 * np.arcsin(np.sqrt(payoff_fractions))).tolist()
    circuit.append(UCRYGate(angles), [indexes, *range(indexes)])
    return circuit


def controlled_grover(preparation: QuantumCircuit, *, clean_auxiliary=False) -> QuantumCircuit:
    """Control the reflections only. A and A-inverse cancel on control zero."""
    work = preparation.num_qubits
    phase = work
    target = work - 1
    circuit = QuantumCircuit(work + 1 + int(clean_auxiliary), name="controlled_grover")
    circuit.cz(phase, target)
    circuit.compose(preparation.inverse(), range(work), inplace=True)
    circuit.x(range(work))
    circuit.h(target)
    if clean_auxiliary:
        reflection = synth_mcx_1_clean_b95(work)
        circuit.compose(reflection, [phase, *range(target), target, work + 1], inplace=True)
    else:
        circuit.mcx([phase, *range(target)], target)
    circuit.h(target)
    circuit.x(range(work))
    # The zero-state reflection in amplitude estimation is 2|0><0|-I.
    circuit.z(phase)
    circuit.compose(preparation, range(work), inplace=True)
    return circuit


def phase_blocks(bits: int) -> tuple[QuantumCircuit, QuantumCircuit]:
    hadamards = QuantumCircuit(bits, name="phase_init")
    hadamards.h(range(bits))
    readout = QuantumCircuit(bits, bits, name="phase_iqft_measure")
    readout.append(QFTGate(bits).inverse(), range(bits))
    readout.measure(range(bits), range(bits))
    return hadamards, readout


def compile_blocks(preparation, phase_bits, basis, seed, *, clean_auxiliary=False):
    hadamards, readout = phase_blocks(phase_bits)
    blocks = [
        preparation,
        controlled_grover(preparation, clean_auxiliary=clean_auxiliary),
        hadamards,
        readout,
    ]
    return transpile(blocks, basis_gates=basis, seed_transpiler=seed, optimization_level=1)


def schedule(work_wires, phase_bits, auxiliary=0) -> list[dict]:
    """Compact complete experiment for one independent shot, in execution order."""
    phase = list(range(work_wires + auxiliary, work_wires + auxiliary + phase_bits))
    work = list(range(work_wires))
    scratch = list(range(work_wires, work_wires + auxiliary))
    return [
        {"block": 0, "qubits": work, "repeats": 1},
        {"block": 2, "qubits": phase, "repeats": 1},
        *[
            {"block": 1, "qubits": [*work, bit, *scratch], "repeats": 2**power}
            for power, bit in enumerate(phase)
        ],
        {"block": 3, "qubits": phase, "classical_bits": list(range(phase_bits)), "repeats": 1},
    ]


def expand(blocks, schedule_rows, qubits, classical_bits) -> QuantumCircuit:
    """Explicit expansion for verification at a reduced phase-register size."""
    circuit = QuantumCircuit(qubits, classical_bits)
    for row in schedule_rows:
        for _ in range(row["repeats"]):
            circuit.compose(
                blocks[row["block"]], row["qubits"], row.get("classical_bits"), inplace=True
            )
    return circuit


def _max_plus(left, right):
    return np.max(left[:, :, None] + right[None, :, :], axis=1)


def _advance(transfer, repeats, depth_vector):
    while repeats:
        if repeats & 1:
            depth_vector = np.max(transfer + depth_vector[None, :], axis=1)
        repeats //= 2
        if repeats:
            transfer = _max_plus(transfer, transfer)
    return depth_vector


def depth(blocks, rows, qubits, *, two_qubit_only=False) -> int:
    """Exact ASAP wire-dependency depth of the specified emitted schedule.

    Single-qubit operations have weight zero in a two-qubit depth count.
    Repeated identical blocks are advanced by max-plus binary powering.
    """
    depths = np.zeros(qubits)
    for row in rows:
        transfer = np.full((qubits, qubits), -np.inf)
        np.fill_diagonal(transfer, 0)
        block = blocks[row["block"]]
        for operation in block.data:
            wires = [row["qubits"][block.find_bit(wire).index] for wire in operation.qubits]
            weight = int(not two_qubit_only or len(wires) == 2)
            transfer[wires] = np.max(transfer[wires], axis=0) + weight
        depths = _advance(transfer, row["repeats"], depths)
    return int(np.max(depths))


def gate_count(blocks, rows) -> dict[str, int]:
    result = Counter()
    for row in rows:
        for name, count in blocks[row["block"]].count_ops().items():
            result[name] += row["repeats"] * count
    return dict(result)


def phase_probabilities(a: float, phase_bits: int) -> np.ndarray:
    """Exact QPE distribution on the two Grover eigenphases, evaluated in float64."""
    m = 2**phase_bits
    phase = asin(sqrt(a)) / pi
    measured = np.arange(m) / m
    delta = np.concatenate([(phase - measured)[None, :], (-phase - measured)[None, :]])
    delta -= np.rint(delta)
    probabilities = np.mean((np.sinc(m * delta) / np.sinc(delta)) ** 2, axis=0)
    return probabilities / probabilities.sum()


def _compiled_subspace(block: QuantumCircuit, prepared: Statevector, amplitude: float) -> float:
    """Numerical residual of both control branches on the invariant subspace."""
    unit = 2**prepared.num_qubits
    bad, good = prepared.data.copy(), prepared.data.copy()
    bad[unit // 2 :] = 0
    good[: unit // 2] = 0
    states = np.stack([bad / sqrt(1 - amplitude), good / sqrt(amplitude)])
    rotation = np.array(
        [
            [1 - 2 * amplitude, -2 * sqrt(amplitude * (1 - amplitude))],
            [2 * sqrt(amplitude * (1 - amplitude)), 1 - 2 * amplitude],
        ]
    )
    zeros = np.zeros(unit)
    residuals = []
    scratch_zeros = np.zeros(2**block.num_qubits - 2 * unit)
    probe = np.r_[states[0], zeros, scratch_zeros]
    # Statevector evolution may apply a global phase in place to the input array.
    overlap = np.vdot(probe, Statevector(probe.copy()).evolve(block).data)
    phase = overlap / abs(overlap)
    for column, state in enumerate(states):
        off = np.r_[state, zeros, scratch_zeros]
        on = np.r_[zeros, state, scratch_zeros]
        expected = np.r_[zeros, rotation[:, column] @ states, scratch_zeros]
        residuals.append(np.linalg.norm(Statevector(off.copy()).evolve(block).data - phase * off))
        residuals.append(np.linalg.norm(Statevector(on).evolve(block).data - phase * expected))
    return float(max(residuals))


def verify_compilation(preparation, probabilities, fractions, blocks, small_bits, basis, seed):
    prepared = Statevector.from_instruction(blocks[0])
    amplitude = float(np.linalg.norm(prepared.data[len(probabilities) :]) ** 2)
    expected_pmf = np.r_[probabilities * (1 - fractions), probabilities * fractions]
    check = float(np.max(np.abs(prepared.probabilities() - expected_pmf)))
    np.testing.assert_allclose(prepared.probabilities(), expected_pmf, atol=1e-12, rtol=0)
    residual = _compiled_subspace(blocks[1], prepared, amplitude)
    assert residual < 1e-10

    small_phase = phase_blocks(small_bits)
    small = [
        *blocks[:2],
        *transpile(
            list(small_phase), basis_gates=basis, seed_transpiler=seed, optimization_level=1
        ),
    ]
    auxiliary = blocks[1].num_qubits - preparation.num_qubits - 1
    width = preparation.num_qubits + small_bits + auxiliary
    short_schedule = schedule(preparation.num_qubits, small_bits, auxiliary)
    literal = expand(small, short_schedule, width, small_bits)
    assert dict(literal.count_ops()) == gate_count(small, short_schedule)
    assert literal.depth() == depth(small, short_schedule, width)
    assert literal.depth(lambda instruction: len(instruction.qubits) == 2) == depth(
        small, short_schedule, width, two_qubit_only=True
    )
    observed = Statevector.from_instruction(literal.remove_final_measurements(inplace=False))
    marginal = observed.probabilities(qargs=list(range(width - small_bits, width)))
    theory = phase_probabilities(amplitude, small_bits)
    literal_delta = float(0.5 * np.abs(theory - marginal).sum())
    assert literal_delta < 1e-10
    # Check the final inverse Fourier transform at the full register size on
    # both phase kickback branches, without expanding millions of gates.
    phase_bits = blocks[2].num_qubits
    phi = asin(sqrt(amplitude)) / pi
    initial = Statevector.from_instruction(blocks[2]).data
    index = np.arange(len(initial))
    inverse = blocks[3].remove_final_measurements(inplace=False)
    branches = [
        Statevector(initial * np.exp(2j * np.pi * signed_phi * index))
        .evolve(inverse)
        .probabilities()
        for signed_phi in (phi, -phi)
    ]
    full_delta = float(
        0.5 * np.abs(np.mean(branches, axis=0) - phase_probabilities(amplitude, phase_bits)).sum()
    )
    assert full_delta < 1e-10
    return amplitude, {
        "max_payoff_preparation_probability_residual": check,
        "max_controlled_iterate_state_residual": residual,
        "literal_small_qae_total_variation": literal_delta,
        "literal_small_qae_phase_bits": small_bits,
        "full_phase_readout_total_variation": full_delta,
    }
