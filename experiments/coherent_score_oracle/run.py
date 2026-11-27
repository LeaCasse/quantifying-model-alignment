"""Finite channel pilot with Qiskit QAE and exactly simulated phase-word actions."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from indexed_qru import build_indexed_qru
from qiskit import QuantumCircuit
from qiskit.circuit.library import DiagonalGate
from qiskit.quantum_info import Operator, Statevector

from qru_registerization.coherent_bounds import (
    analytic_qae_phase_distribution,
    phase_index_to_signed_code,
)
from qru_registerization.experiments.resources import compile_metrics
from qru_registerization.interface import build_coherent_qae, directional_amplitude_unitary
from qru_registerization.qru import bloch_vector, qru_unitary, random_qru_params, rz
from qru_registerization.readout_geometry import select_quotient_axis

QUANTIZERS = ("unrounded", "truncate", "mean_preserving")


def score_rounding(values: np.ndarray, bits: int, method: str) -> tuple:
    step = 2.0**-bits
    if method == "unrounded":
        return values, values, np.zeros_like(values)
    if method == "truncate":
        phase_bits = len(values).bit_length() - 1
        truncated = np.asarray(
            [phase_index_to_signed_code(y, phase_bits, bits)[2] for y in range(len(values))]
        )
        return truncated, truncated, np.zeros_like(values)

    # The endpoint-inclusive grid is part of this proposed variant.
    lower = np.floor(values / step) * step
    upper = np.minimum(lower + step, 1.0)
    weight = (values - lower) / step
    return lower, upper, weight


def address_kernels(
    amplitudes: list[np.ndarray], phase_bits: int, gamma: float
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]]]:
    size = 2**phase_bits
    bits = phase_bits - 1
    phase_values = -np.cos(2 * np.pi * np.arange(size) / size)
    rounded = {method: score_rounding(phase_values, bits, method) for method in QUANTIZERS}
    workspaces: dict[str, list[np.ndarray]] = {method: [] for method in QUANTIZERS}
    biases: dict[str, list[float]] = {method: [] for method in QUANTIZERS}
    moments: dict[str, list[float]] = {method: [] for method in QUANTIZERS}

    for amplitude in amplitudes:
        p = float(np.clip(abs(amplitude[1, 0]) ** 2, 0, 1))
        score = 2.0 * p - 1.0
        qae = build_coherent_qae(amplitude, phase_bits, taper="sine")
        prepared = Statevector.from_instruction(qae)
        inverse = qae.inverse()
        phase_qargs = list(range(phase_bits))
        weights = prepared.probabilities(qargs=phase_qargs)
        analytic = np.fromiter(
            analytic_qae_phase_distribution(p, phase_bits, taper="sine").values(), dtype=float
        )
        np.testing.assert_allclose(weights, analytic, rtol=0, atol=1e-11)
        phase_index = np.arange(prepared.dim) % size
        np.testing.assert_allclose(
            weights @ phase_values, score * np.cos(np.pi / size), rtol=0, atol=1e-11
        )

        for method, (lower, upper, probability) in rounded.items():
            low_phase = np.exp(-1j * gamma * (lower - score))
            high_phase = np.exp(-1j * gamma * (upper - score))
            # This is R_y^dagger diag(low_phase, high_phase) R_y |0> on each phase word.
            still_zero = (1 - probability) * low_phase + probability * high_phase
            leaked = np.sqrt(probability * (1 - probability)) * (high_phase - low_phase)
            zero = Statevector(prepared.data * still_zero[phase_index]).evolve(inverse).data
            if method == "mean_preserving":
                one = Statevector(prepared.data * leaked[phase_index]).evolve(inverse).data
                output = np.concatenate((zero, one))
            else:
                output = zero
            np.testing.assert_allclose(np.vdot(output, output), 1.0, rtol=0, atol=1e-11)
            workspaces[method].append(output)
            mean = (1 - probability) * lower + probability * upper
            mses = (1 - probability) * (lower - score) ** 2 + probability * (upper - score) ** 2
            biases[method].append(float(weights @ (mean - score)))
            moments[method].append(float(weights @ mses))
            np.testing.assert_allclose(output[0], weights @ still_zero, rtol=0, atol=1e-11)

    kernels = {}
    metrics = {}
    for method, outputs in workspaces.items():
        vectors = np.stack(outputs)
        kernels[method] = vectors @ vectors.conj().T
        bias = max(abs(b) for b in biases[method])
        second_moment = max(moments[method])
        metrics[method] = {
            "max_score_bias": bias,
            "max_score_second_moment": second_moment,
            "max_workspace_leakage": float(max(0.0, np.max(1 - np.abs(vectors[:, 0]) ** 2))),
            "half_diamond_upper": min(1.0, abs(gamma) * bias + gamma**2 * second_moment),
        }
    return kernels, metrics


def mixer_unitary(address_bits: int, beta: float) -> np.ndarray:
    rotation = np.array([[np.cos(beta), -1j * np.sin(beta)], [-1j * np.sin(beta), np.cos(beta)]])
    mixer = np.eye(1, dtype=complex)
    for _ in range(address_bits):
        mixer = np.kron(mixer, rotation)
    return mixer


def mixer_distribution(kernel: np.ndarray, phases: np.ndarray, mixer: np.ndarray) -> np.ndarray:
    phase_state = np.outer(phases, phases.conj()) * kernel / len(phases)
    return np.real(np.diag(mixer @ phase_state @ mixer.conj().T))


def write_paper_views(destination: Path, rows: list[dict], summary: dict) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    colors = {"unrounded": "#526781", "truncate": "#ad4b34", "mean_preserving": "#1d776f"}
    names = {
        "unrounded": "Raw score",
        "truncate": "Truncation",
        "mean_preserving": "Mean-preserving",
    }
    fig, (first, second) = plt.subplots(1, 2, figsize=(7.2, 2.42), layout="constrained")
    for method in QUANTIZERS:
        values = [row for row in rows if row["rounding"] == method]
        calls = [row["preparation_calls_compute_and_inverse"] for row in values]
        pair_errors = [row["pair_probe_half_diamond_lower"] for row in values]
        mixer_errors = [row["mixer_total_variation_from_ideal"] for row in values]
        style = {"color": colors[method], "label": names[method], "marker": "o", "markersize": 2.7}
        if method == "unrounded":
            style.update(linestyle="--", markerfacecolor="none", markersize=4.5, zorder=3)
        first.loglog(calls, pair_errors, **style)
        second.loglog(calls, mixer_errors, **style)
    first.axhline(
        summary["address_dephasing_pair_probe_half_diamond_lower"],
        color="#353535",
        linestyle=":",
        label="Measure address",
    )
    second.axhline(
        summary["address_dephasing_mixer_total_variation_from_ideal"],
        color="#353535",
        linestyle=":",
    )
    first.set_ylabel("Pair-probe trace distance")
    second.set_ylabel("Mixer total variation")
    for axis in (first, second):
        axis.set_xlabel("Preparation/inverse calls")
        axis.grid(alpha=0.25)
    first.legend(fontsize=7, loc="lower left", framealpha=0.94)
    fig.savefig(
        destination / "score_oracle_pilot.pdf", metadata={"CreationDate": None, "ModDate": None}
    )
    plt.close(fig)

    def latex_number(value: float) -> str:
        rendered = f"{value:.3g}"
        if "e" in rendered:
            mantissa, exponent = rendered.split("e")
            return f"{mantissa}\\times 10^{{{int(exponent)}}}"
        return rendered

    largest_phase_bits = max(row["phase_bits"] for row in rows)
    final = {row["rounding"]: row for row in rows if row["phase_bits"] == largest_phase_bits}
    rounded = final["mean_preserving"]
    truncated = final["truncate"]
    values = {
        "PilotAddresses": str(len(summary["inputs"])),
        "PilotPhaseBits": str(rounded["phase_bits"]),
        "PilotCalls": str(rounded["preparation_calls_compute_and_inverse"]),
        "PilotDephasedTV": f"{summary['address_dephasing_mixer_total_variation_from_ideal']:.3f}",
        "PilotRoundedTV": latex_number(rounded["mixer_total_variation_from_ideal"]),
        "PilotRoundedPair": latex_number(rounded["pair_probe_half_diamond_lower"]),
        "PilotRoundedUpper": latex_number(rounded["half_diamond_upper"]),
        "PilotTruncatedPair": latex_number(truncated["pair_probe_half_diamond_lower"]),
        "PilotIndexedCX": str(summary["indexed_qru_preparation"]["compiled_cx"]),
        "PilotTableCX": str(summary["explicit_score_table_oracle"]["compiled_cx"]),
    }
    macros = [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in values.items()]
    (destination / "score_oracle_values.tex").write_text(
        "% Generated by experiments/coherent_score_oracle/run.py.\n" + "\n".join(macros) + "\n",
        encoding="utf-8",
    )


def run(config: dict, destination: Path, paper_destination: Path | None = None) -> None:
    if config["address_bits"] < 1 or config["x_min"] >= config["x_max"]:
        raise ValueError("Use at least two addresses on a strictly increasing grid.")
    if not config["phase_bits"] or min(config["phase_bits"]) < 2:
        raise ValueError("Use at least two phase bits to allow a fractional score bit.")
    n = 2 ** config["address_bits"]
    inputs = np.linspace(config["x_min"], config["x_max"], n)
    params = random_qru_params(config["qru_depth"], seed=config["qru_seed"])
    unitaries = [qru_unitary(params, x) for x in inputs]
    states = np.stack([unitary[:, 0] for unitary in unitaries])
    bloch = np.stack([bloch_vector(state) for state in states])
    axis = select_quotient_axis(bloch, states, inputs).axis
    if axis is None:
        raise ValueError("Pilot inputs must identify a quotient axis.")

    gamma = config["gamma"]
    scores = bloch @ axis
    phases = np.exp(-1j * gamma * scores)
    indexed = build_indexed_qru(
        params, config["address_bits"], float(inputs[0]), float(inputs[1] - inputs[0])
    )
    expected_indexed = np.zeros((2 * n, 2 * n), dtype=complex)
    for address, unitary in enumerate(unitaries):
        indices = [address, address + n]
        expected_indexed[np.ix_(indices, indices)] = unitary
    np.testing.assert_allclose(Operator(indexed).data, expected_indexed, rtol=0, atol=1e-11)
    tabulated = QuantumCircuit(config["address_bits"], name="compiled_table")
    tabulated.append(DiagonalGate(phases), range(config["address_bits"]))
    np.testing.assert_allclose(Operator(tabulated).data, np.diag(phases), rtol=0, atol=1e-11)
    mixer = mixer_unitary(config["address_bits"], config["beta"])
    ideal = mixer_distribution(np.ones((n, n)), phases, mixer)
    measured = mixer_distribution(np.eye(n), phases, mixer)
    np.testing.assert_allclose(measured, 1.0 / n, rtol=0, atol=1e-12)
    control_amplitudes = [directional_amplitude_unitary(unitary, axis) for unitary in unitaries]
    gauged_amplitudes = [
        amplitude @ rz(config["gauge_scale"] * x)
        for x, amplitude in zip(inputs, control_amplitudes, strict=True)
    ]
    for amplitudes in (control_amplitudes, gauged_amplitudes):
        amplitude_scores = [2 * abs(amplitude[1, 0]) ** 2 - 1 for amplitude in amplitudes]
        np.testing.assert_allclose(amplitude_scores, scores, rtol=0, atol=1e-11)

    rows = []
    for bits in config["phase_bits"]:
        kernels, metrics = address_kernels(control_amplitudes, bits, gamma)
        gauged_kernels, _ = address_kernels(gauged_amplitudes, bits, gamma)
        for method in QUANTIZERS:
            kernel = kernels[method]
            observed = mixer_distribution(kernel, phases, mixer)
            pair_lower = float(0.5 * np.max(np.abs(kernel - 1)))
            mixer_tv = float(0.5 * np.sum(np.abs(observed - ideal)))
            if max(pair_lower, mixer_tv) > metrics[method]["half_diamond_upper"] + 1e-11:
                raise AssertionError("The analytic channel upper bound failed.")
            rows.append(
                {
                    "phase_bits": bits,
                    "magnitude_bits": bits - 1,
                    "rounding": method,
                    "preparation_calls_compute_and_inverse": 4 * 2**bits - 2,
                    **metrics[method],
                    "pair_probe_half_diamond_lower": pair_lower,
                    "max_finite_gauge_kernel_drift": float(
                        np.max(np.abs(gauged_kernels[method] - kernel))
                    ),
                    "mixer_total_variation_from_ideal": mixer_tv,
                    "mixer_mean_score": float(observed @ scores),
                }
            )

    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "sweep.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "scope": (
            "Ideal per-address Qiskit simulation. Exact phase-word action with reciprocal "
            "workspace reconstruction. Separately validated indexed QRU and compiled table. "
            "No compilation of the complete indexed QAE circuit or its rounding rotations."
        ),
        "indexed_qru_preparation": compile_metrics(indexed),
        "explicit_score_table_oracle": {
            "classical_score_evaluations": n,
            **compile_metrics(tabulated),
        },
        "inputs": inputs.tolist(),
        "scores": scores.tolist(),
        "axis": axis.tolist(),
        "ideal_mixer_distribution": ideal.tolist(),
        "address_dephased_distribution": measured.tolist(),
        "ideal_mixer_mean_score": float(ideal @ scores),
        "dephased_mixer_mean_score": float(measured @ scores),
        "address_dephasing_pair_probe_half_diamond_lower": 0.5,
        "address_dephasing_mixer_total_variation_from_ideal": float(
            0.5 * np.sum(np.abs(measured - ideal))
        ),
        "config": config,
    }
    (destination / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    if paper_destination is not None:
        write_paper_views(paper_destination, rows, summary)
    print(f"Validated {len(rows)} pilot rows in {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("results"))
    parser.add_argument("--paper-output", type=Path)
    args = parser.parse_args()
    run(json.loads(args.config.read_text(encoding="utf-8")), args.output, args.paper_output)


if __name__ == "__main__":
    main()
