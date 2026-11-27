from __future__ import annotations

import numpy as np
from scipy.stats import binom

from ...encoding import decode_signed, encode_signed
from ...interface import (
    analytic_qae_phase_distribution,
    build_phase_taper_preparation,
    phase_index_to_signed_code,
    phase_taper_work_qubits,
)
from ...training import interlaced_grid
from ..resources import compile_metrics
from .config import AblationConfig
from .feature import target_values


def _quantize_signed(values: np.ndarray, magnitude_bits: int) -> np.ndarray:
    quantized = []
    for value in np.asarray(values, dtype=float).reshape(-1):
        sign, word = encode_signed(float(value), magnitude_bits)
        quantized.append(decode_signed(sign, word))
    return np.asarray(quantized, dtype=float)


def _weighted_quantile(
    values: np.ndarray,
    probabilities: np.ndarray,
    quantile: float,
) -> float:
    order = np.argsort(values)
    sorted_values = np.asarray(values, dtype=float)[order]
    cumulative = np.cumsum(np.asarray(probabilities, dtype=float)[order])
    return float(sorted_values[np.searchsorted(cumulative, quantile, side="left")])


def _partial_transpose(
    density: np.ndarray,
    dimensions: tuple[int, int],
    *,
    subsystem: int,
) -> np.ndarray:
    first, second = dimensions
    matrix = np.asarray(density, dtype=complex).reshape(first, second, first, second)
    if subsystem == 0:
        transposed = np.transpose(matrix, (2, 1, 0, 3))
    elif subsystem == 1:
        transposed = np.transpose(matrix, (0, 3, 2, 1))
    else:
        raise ValueError("subsystem must be zero or one")
    return transposed.reshape(first * second, first * second)


def _negativity(
    density: np.ndarray,
    dimensions: tuple[int, int],
) -> float:
    partial = _partial_transpose(density, dimensions, subsystem=0)
    eigenvalues = np.linalg.eigvalsh(0.5 * (partial + partial.conj().T))
    return float(np.sum(np.maximum(-eigenvalues, 0.0)))


def _readout_channel_witness(gamma: float) -> dict[str, dict[str, float]]:
    """Return Choi diagnostics for coherent and measure--prepare readout maps.

    The coherent map is the Stinespring isometry
    ``|b> -> |b>_record exp(-i gamma s_b Z)|+>`` with ``s_b in {-1,+1}``.
    Replacing the isometry by a projective measurement followed by the same
    conditional preparation gives the corresponding entanglement-breaking
    channel.
    """
    if not np.isfinite(gamma):
        raise ValueError("gamma must be finite")
    plus = np.array([1.0, 1.0], dtype=complex) / np.sqrt(2.0)
    outputs: list[np.ndarray] = []
    for bit, score in enumerate((-1.0, 1.0)):
        record = np.eye(2, dtype=complex)[:, bit]
        rotation = np.diag([np.exp(-1.0j * gamma * score), np.exp(1.0j * gamma * score)])
        outputs.append(np.kron(record, rotation @ plus))

    coherent_vector = (
        np.kron(np.array([1.0, 0.0]), outputs[0]) + np.kron(np.array([0.0, 1.0]), outputs[1])
    ) / np.sqrt(2.0)
    coherent_choi = np.outer(coherent_vector, coherent_vector.conj())
    measured_choi = np.zeros((8, 8), dtype=complex)
    for bit, output in enumerate(outputs):
        reference = np.eye(2, dtype=complex)[:, bit]
        branch = np.kron(reference, output)
        measured_choi += 0.5 * np.outer(branch, branch.conj())

    coherent = {
        "choi_negativity": _negativity(coherent_choi, (2, 4)),
        "choi_purity": float(np.real(np.trace(coherent_choi @ coherent_choi))),
        "choi_fidelity_to_coherent": 1.0,
    }
    measured = {
        "choi_negativity": _negativity(measured_choi, (2, 4)),
        "choi_purity": float(np.real(np.trace(measured_choi @ measured_choi))),
        "choi_fidelity_to_coherent": float(
            np.real(np.vdot(coherent_vector, measured_choi @ coherent_vector))
        ),
    }
    return {"coherent": coherent, "measured": measured}


def interface_rows(
    config: AblationConfig,
) -> list[dict[str, object]]:
    grids = interlaced_grid(config.n_per_split)
    score_by_task = {
        task: target_values(
            grids.test,
            seed=31000 + task,
            bandwidth=config.target_bandwidth,
            peak=config.target_peak,
        )
        for task in range(config.n_tasks)
    }
    rows: list[dict[str, object]] = []
    channel_witness = _readout_channel_witness(config.gamma)
    for phase_bits in config.interface_phase_bits:
        magnitude_bits = max(1, phase_bits - 1)
        decoded = np.asarray(
            [
                phase_index_to_signed_code(index, phase_bits, magnitude_bits)[2]
                for index in range(2**phase_bits)
            ],
            dtype=float,
        )
        grover_queries = 2**phase_bits - 1
        oracle_calls = 2 * grover_queries + 1
        preparation_metrics = {
            taper: compile_metrics(build_phase_taper_preparation(phase_bits, taper))
            for taper in config.coherent_tapers
        }

        for task, scores in score_by_task.items():
            method_values: dict[str, dict[str, list[float]]] = {}
            for taper in config.coherent_tapers:
                method_values[f"coherent_qae_{taper}"] = {
                    "q_error": [],
                    "reduced_infidelity": [],
                    "global_infidelity": [],
                    "score_bias": [],
                    "score_mse": [],
                }
            method_values["measured_sampling"] = {
                "q_error": [],
                "reduced_infidelity": [],
                "global_infidelity": [],
                "score_bias": [],
                "score_mse": [],
            }

            for score in scores:
                probability = float(np.clip(0.5 * (1.0 + score), 0.0, 1.0))
                for taper in config.coherent_tapers:
                    method = f"coherent_qae_{taper}"
                    qae_map = analytic_qae_phase_distribution(probability, phase_bits, taper=taper)
                    qae_probabilities = np.asarray(
                        [qae_map[index] for index in range(2**phase_bits)], dtype=float
                    )
                    qae_error = decoded - score
                    method_values[method]["q_error"].append(
                        _weighted_quantile(
                            np.abs(qae_error),
                            qae_probabilities,
                            config.success_probability,
                        )
                    )
                    method_values[method]["reduced_infidelity"].append(
                        float(qae_probabilities @ np.sin(config.gamma * qae_error) ** 2)
                    )
                    coherent_overlap = float(qae_probabilities @ np.cos(config.gamma * qae_error))
                    method_values[method]["global_infidelity"].append(
                        max(0.0, 1.0 - coherent_overlap**2)
                    )
                    mean_estimate = float(qae_probabilities @ decoded)
                    method_values[method]["score_bias"].append(mean_estimate - score)
                    method_values[method]["score_mse"].append(
                        float(qae_probabilities @ qae_error**2)
                    )

                counts = np.arange(oracle_calls + 1)
                sampling_probabilities = binom.pmf(counts, oracle_calls, probability)
                sampled_signed = _quantize_signed(
                    2.0 * counts / oracle_calls - 1.0,
                    magnitude_bits,
                )
                sampling_error = sampled_signed - score
                method_values["measured_sampling"]["q_error"].append(
                    _weighted_quantile(
                        np.abs(sampling_error),
                        sampling_probabilities,
                        config.success_probability,
                    )
                )
                sampled_infidelity = float(
                    sampling_probabilities @ np.sin(config.gamma * sampling_error) ** 2
                )
                method_values["measured_sampling"]["reduced_infidelity"].append(sampled_infidelity)
                method_values["measured_sampling"]["global_infidelity"].append(sampled_infidelity)
                sampled_mean = float(sampling_probabilities @ sampled_signed)
                method_values["measured_sampling"]["score_bias"].append(sampled_mean - score)
                method_values["measured_sampling"]["score_mse"].append(
                    float(sampling_probabilities @ sampling_error**2)
                )

            for method, values in method_values.items():
                coherent = method.startswith("coherent_qae_")
                taper = method.removeprefix("coherent_qae_") if coherent else "none"
                work_qubits = phase_taper_work_qubits(taper) if coherent else 0
                witness = channel_witness["coherent" if coherent else "measured"]
                preparation = preparation_metrics.get(taper)
                rows.append(
                    {
                        "task": task,
                        "method": method,
                        "phase_taper": taper,
                        "phase_bits": phase_bits,
                        "magnitude_bits": magnitude_bits,
                        "phase_ancillas": phase_bits + work_qubits,
                        "taper_work_qubits": work_qubits,
                        "grover_queries": grover_queries,
                        "max_grover_power": 2 ** (phase_bits - 1),
                        "state_preparation_oracle_calls": oracle_calls,
                        "success_probability": config.success_probability,
                        "mean_success_radius": float(np.mean(values["q_error"])),
                        "p95_success_radius": float(np.quantile(values["q_error"], 0.95)),
                        "mean_reduced_downstream_infidelity": float(
                            np.mean(values["reduced_infidelity"])
                        ),
                        "mean_global_downstream_infidelity": float(
                            np.mean(values["global_infidelity"])
                        ),
                        "mean_score_bias": float(np.mean(values["score_bias"])),
                        "mean_score_mse": float(np.mean(values["score_mse"])),
                        "readout_channel_choi_negativity": witness["choi_negativity"],
                        "readout_channel_choi_purity": witness["choi_purity"],
                        "readout_channel_choi_fidelity_to_coherent": witness[
                            "choi_fidelity_to_coherent"
                        ],
                        "taper_prep_compiled_cx": (
                            int(preparation["compiled_cx"]) if preparation else 0
                        ),
                        "taper_prep_compiled_depth": (
                            int(preparation["compiled_depth"]) if preparation else 0
                        ),
                        "mid_circuit_measurement": not coherent,
                    }
                )
    return rows
