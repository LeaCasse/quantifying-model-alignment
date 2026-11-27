from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from qiskit import transpile

from ..interface import (
    build_decoder,
    build_qae_interface,
    decoder_profile,
    directional_amplitude_unitary,
    validate_anf_interface,
)
from ..qru import qru_unitary
from ..readout_geometry import random_readout_case
from .runtime import (
    INTERFACE_RESOURCES_CSV,
    INTERFACE_SUMMARY_JSON,
    RESOURCE_RESULTS,
    fingerprint,
    implementation_digest,
    read_csv,
    read_json,
    write_csv,
    write_json,
)

PROTOCOL_VERSION = 2
DEFAULT_PRECISIONS = ((3, 2), (4, 3), (5, 4), (8, 7))
LOOKUP_PRECISIONS = frozenset(DEFAULT_PRECISIONS[:3])
DEFAULT_GAMMA = 0.73
BASIS_GATES = ("rz", "sx", "x", "cx")
TRANSPILER_SEED = 17


def reference_amplitude() -> tuple[np.ndarray, float]:
    """Return the fixed QRU amplitude case used for resource comparisons."""
    case = random_readout_case(depth=5, seed=13, n_x=161)
    probabilities = 0.5 * (1.0 + case.signed)
    index = int(np.argmin(np.abs(probabilities - 0.30)))
    x_value = float(case.trajectory.xs[index])
    amplitude = directional_amplitude_unitary(qru_unitary(case.params, x_value), case.axis)
    return amplitude, x_value


def compile_metrics(circuit, *, optimization_level: int = 0) -> dict[str, int]:
    compiled = transpile(
        circuit,
        basis_gates=list(BASIS_GATES),
        optimization_level=optimization_level,
        seed_transpiler=TRANSPILER_SEED,
    )
    return {
        "qubits": circuit.num_qubits,
        "logical_depth": circuit.depth(),
        "logical_size": circuit.size(),
        "compiled_depth": compiled.depth(),
        "compiled_cx": int(compiled.count_ops().get("cx", 0)),
        "compiled_size": compiled.size(),
    }


def _prefixed(prefix: str, values: dict[str, int]) -> dict[str, int]:
    return {f"{prefix}_{key}": value for key, value in values.items()}


def _empty_lookup_fields() -> dict[str, object]:
    prefixes = ("lookup_decoder", "anf_decoder", "lookup_full")
    metrics = (
        "qubits",
        "logical_depth",
        "logical_size",
        "compiled_depth",
        "compiled_cx",
        "compiled_size",
    )
    values: dict[str, object] = {
        f"{prefix}_{metric}": "" for prefix in prefixes for metric in metrics
    }
    for metric in ("compiled_cx", "compiled_depth", "compiled_size"):
        values[f"decoder_{metric}_reduction"] = ""
        values[f"full_{metric}_reduction"] = ""
    values.update(
        {
            "state_fidelity": "",
            "signed_zero_probability": "",
            "signed_register_purity": "",
        }
    )
    return values


def build_resource_profile(
    precisions: Sequence[tuple[int, int]] = DEFAULT_PRECISIONS,
    *,
    gamma: float = DEFAULT_GAMMA,
) -> list[dict[str, object]]:
    """Compile one ANF interface per precision and lookup baselines when feasible."""
    amplitude, _ = reference_amplitude()
    rows: list[dict[str, object]] = []
    for phase_bits, magnitude_bits in precisions:
        profile: dict[str, object] = {
            **decoder_profile(phase_bits, magnitude_bits),
            "grover_queries": 2**phase_bits - 1,
            **_empty_lookup_fields(),
        }
        anf_full = build_qae_interface(
            amplitude,
            phase_bits,
            magnitude_bits,
            gamma,
            method="anf",
        )
        profile.update(_prefixed("anf_full", compile_metrics(anf_full)))

        if (phase_bits, magnitude_bits) in LOOKUP_PRECISIONS:
            lookup_decoder = build_decoder(phase_bits, magnitude_bits, method="lookup")
            anf_decoder = build_decoder(phase_bits, magnitude_bits, method="anf")
            lookup_full = build_qae_interface(
                amplitude,
                phase_bits,
                magnitude_bits,
                gamma,
                method="lookup",
            )
            profile.update(
                {
                    **_prefixed("lookup_decoder", compile_metrics(lookup_decoder)),
                    **_prefixed("anf_decoder", compile_metrics(anf_decoder)),
                    **_prefixed("lookup_full", compile_metrics(lookup_full)),
                    **validate_anf_interface(amplitude, phase_bits, magnitude_bits, gamma),
                }
            )
            for metric in ("compiled_cx", "compiled_depth", "compiled_size"):
                lookup_decoder_value = int(profile[f"lookup_decoder_{metric}"])
                anf_decoder_value = int(profile[f"anf_decoder_{metric}"])
                lookup_full_value = int(profile[f"lookup_full_{metric}"])
                anf_full_value = int(profile[f"anf_full_{metric}"])
                profile[f"decoder_{metric}_reduction"] = 1.0 - anf_decoder_value / max(
                    lookup_decoder_value, 1
                )
                profile[f"full_{metric}_reduction"] = 1.0 - anf_full_value / max(
                    lookup_full_value, 1
                )
        rows.append(profile)
    return rows


def _sensitivity_summary() -> dict[str, object]:
    minima = {"cx": 1.0, "depth": 1.0, "size": 1.0}
    for phase_bits, magnitude_bits in sorted(LOOKUP_PRECISIONS):
        lookup = build_decoder(phase_bits, magnitude_bits, method="lookup")
        anf = build_decoder(phase_bits, magnitude_bits, method="anf")
        for level in range(4):
            lookup_metrics = compile_metrics(lookup, optimization_level=level)
            anf_metrics = compile_metrics(anf, optimization_level=level)
            for short, key in (
                ("cx", "compiled_cx"),
                ("depth", "compiled_depth"),
                ("size", "compiled_size"),
            ):
                reduction = 1.0 - anf_metrics[key] / max(lookup_metrics[key], 1)
                minima[short] = min(minima[short], reduction)
    return {
        "optimization_levels": [0, 1, 2, 3],
        "minimum_cx_reduction": minima["cx"],
        "minimum_depth_reduction": minima["depth"],
        "minimum_size_reduction": minima["size"],
    }


def _implementation_digest() -> str:
    return implementation_digest(
        "experiments/runtime.py",
        "encoding.py",
        "interface.py",
        "qru.py",
        "readout_geometry.py",
        "experiments/resources.py",
    )


def resource_fingerprint(
    precisions: Sequence[tuple[int, int]] = DEFAULT_PRECISIONS,
    *,
    gamma: float = DEFAULT_GAMMA,
) -> str:
    return fingerprint(
        {
            "protocol_version": PROTOCOL_VERSION,
            "precisions": list(precisions),
            "gamma": gamma,
            "basis_gates": BASIS_GATES,
            "transpiler_seed": TRANSPILER_SEED,
            "implementation_digest": _implementation_digest(),
        }
    )


def run(
    *,
    recompute: bool = False,
    precisions: Sequence[tuple[int, int]] = DEFAULT_PRECISIONS,
    gamma: float = DEFAULT_GAMMA,
) -> dict[str, object]:
    """Generate the single resource profile shared by all coherent experiments."""
    current = resource_fingerprint(precisions, gamma=gamma)
    if not recompute and RESOURCE_RESULTS.current("fingerprint", current):
        return read_json(INTERFACE_SUMMARY_JSON)

    amplitude, x_value = reference_amplitude()
    rows = build_resource_profile(precisions, gamma=gamma)
    validated = [row for row in rows if row["state_fidelity"] != ""]
    recommended = next(
        row for row in rows if int(row["phase_bits"]) == 4 and int(row["magnitude_bits"]) == 3
    )
    qaoa = build_qae_interface(amplitude, 4, 3, gamma, method="anf", target_count=2)
    summary = {
        "protocol_version": PROTOCOL_VERSION,
        "fingerprint": current,
        "implementation_digest": _implementation_digest(),
        "fixed_input_x": x_value,
        "fixed_input_probability": float(abs(amplitude[1, 0]) ** 2),
        "recommended": recommended,
        "qaoa_edge": {
            **compile_metrics(qaoa),
            **validate_anf_interface(amplitude, 4, 3, gamma, target_count=2),
        },
        "minimum_state_fidelity": min(float(row["state_fidelity"]) for row in validated),
        "minimum_signed_zero_probability": min(
            float(row["signed_zero_probability"]) for row in validated
        ),
        "transpiler_sensitivity": _sensitivity_summary(),
    }
    write_csv(INTERFACE_RESOURCES_CSV, rows)
    write_json(INTERFACE_SUMMARY_JSON, summary)
    return summary


def load_profile() -> list[dict[str, object]]:
    if not INTERFACE_RESOURCES_CSV.is_file():
        run()
    integer_fields = {
        "phase_bits",
        "magnitude_bits",
        "output_bits",
        "anf_terms",
        "anf_nonconstant_terms",
        "anf_max_degree",
        "lookup_word_toggles",
        "grover_queries",
    }
    rows: list[dict[str, object]] = []
    for raw in read_csv(INTERFACE_RESOURCES_CSV):
        row: dict[str, object] = {}
        for key, value in raw.items():
            if value == "":
                row[key] = ""
            elif key in integer_fields or key.endswith(("_qubits", "_depth", "_size", "_cx")):
                row[key] = int(float(value))
            else:
                row[key] = float(value)
        rows.append(row)
    return rows
