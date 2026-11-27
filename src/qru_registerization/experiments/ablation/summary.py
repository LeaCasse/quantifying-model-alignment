from __future__ import annotations

from dataclasses import asdict

import numpy as np

from ...training import bootstrap_mean_interval
from .config import PROTOCOL_VERSION, AblationConfig, implementation_fingerprint


def _mean_interval(
    rows: list[dict[str, object]],
    key: str,
    *,
    seed: int,
) -> dict[str, float]:
    values = np.asarray([float(row[key]) for row in rows], dtype=float)
    if np.allclose(values, values[0], rtol=0.0, atol=1e-14):
        mean = low = high = float(values[0])
    else:
        mean, low, high = bootstrap_mean_interval(values, seed=seed)
    return {"mean": mean, "low": low, "high": high}


def _query_scaling_slope(
    rows: list[dict[str, object]],
    method: str,
    key: str,
) -> float:
    selected = [row for row in rows if str(row["method"]) == method]
    phase_bits = sorted({int(row["phase_bits"]) for row in selected})
    calls = np.asarray(
        [
            np.mean(
                [
                    float(row["state_preparation_oracle_calls"])
                    for row in selected
                    if int(row["phase_bits"]) == bits
                ]
            )
            for bits in phase_bits
        ],
        dtype=float,
    )
    values = np.asarray(
        [
            np.mean([float(row[key]) for row in selected if int(row["phase_bits"]) == bits])
            for bits in phase_bits
        ],
        dtype=float,
    )
    tail = slice(max(0, len(phase_bits) - 4), None)
    return float(np.polyfit(np.log(calls[tail]), np.log(values[tail]), 1)[0])


def summarize(
    config: AblationConfig,
    feature_rows: list[dict[str, object]],
    geometry_rows: list[dict[str, object]],
    interface_rows: list[dict[str, object]],
    experiment_fingerprint: str,
) -> dict[str, object]:
    single = [row for row in feature_rows if int(row["uploads"]) == 1]
    full = [row for row in feature_rows if int(row["uploads"]) == config.depth]
    single_rmse = np.asarray([float(row["test_rmse"]) for row in single])
    full_rmse = np.asarray([float(row["test_rmse"]) for row in full])
    single_downstream = np.asarray([float(row["direct_downstream_infidelity"]) for row in single])
    full_downstream = np.asarray([float(row["direct_downstream_infidelity"]) for row in full])

    maximum_gauge = max(config.gauge_amplitudes)
    state_lookup = {
        (
            int(row["task"]),
            str(row["gauge_profile"]),
            float(row["gauge_amplitude"]),
        ): row
        for row in geometry_rows
        if row["method"] == "state_quotient"
    }
    quaternion_lookup = {
        (
            int(row["task"]),
            str(row["gauge_profile"]),
            float(row["gauge_amplitude"]),
        ): row
        for row in geometry_rows
        if row["method"] == "quaternion_quotient"
    }
    quotient_discrepancy = max(
        abs(
            float(state_lookup[key]["downstream_infidelity"])
            - float(quaternion_lookup[key]["downstream_infidelity"])
        )
        for key in state_lookup
    )
    raw_by_profile = {
        profile: [
            row
            for row in geometry_rows
            if row["method"] == "raw_quaternion_lift"
            and str(row["gauge_profile"]) == profile
            and float(row["gauge_amplitude"]) == maximum_gauge
        ]
        for profile in config.gauge_profiles
    }
    state_max = [
        row
        for row in geometry_rows
        if row["method"] == "state_quotient" and float(row["gauge_amplitude"]) == maximum_gauge
    ]
    quaternion_max = [
        row
        for row in geometry_rows
        if row["method"] == "quaternion_quotient" and float(row["gauge_amplitude"]) == maximum_gauge
    ]

    largest_bits = max(config.interface_phase_bits)
    interface_methods = (
        "coherent_qae_tophat",
        "coherent_qae_sine",
        "measured_sampling",
    )
    last_rows = {
        method: [
            row
            for row in interface_rows
            if row["method"] == method and int(row["phase_bits"]) == largest_bits
        ]
        for method in interface_methods
    }

    def interface_mean(method: str, key: str, bits: int = largest_bits) -> float:
        selected = [
            row
            for row in interface_rows
            if row["method"] == method and int(row["phase_bits"]) == bits
        ]
        return float(np.mean([float(row[key]) for row in selected]))

    tapered = last_rows["coherent_qae_sine"][0]
    sampled = last_rows["measured_sampling"][0]
    tapered_radius = interface_mean("coherent_qae_sine", "mean_success_radius")
    sampled_radius = interface_mean("measured_sampling", "mean_success_radius")
    tapered_infidelity = interface_mean("coherent_qae_sine", "mean_reduced_downstream_infidelity")
    sampled_infidelity = interface_mean("measured_sampling", "mean_reduced_downstream_infidelity")
    standard_infidelity = interface_mean(
        "coherent_qae_tophat", "mean_reduced_downstream_infidelity"
    )
    crossover = [
        bits
        for bits in config.interface_phase_bits
        if interface_mean("coherent_qae_sine", "mean_reduced_downstream_infidelity", bits)
        < interface_mean("measured_sampling", "mean_reduced_downstream_infidelity", bits)
    ]

    return {
        "protocol_version": PROTOCOL_VERSION,
        "fingerprint": experiment_fingerprint,
        "implementation_digest": implementation_fingerprint(),
        "configuration": asdict(config),
        "feature_block": {
            "single_upload_test_rmse": _mean_interval(single, "test_rmse", seed=701),
            "full_reupload_test_rmse": _mean_interval(full, "test_rmse", seed=702),
            "mean_rmse_reduction_fraction": float(1.0 - np.mean(full_rmse) / np.mean(single_rmse)),
            "mean_downstream_infidelity_reduction_fraction": float(
                1.0 - np.mean(full_downstream) / np.mean(single_downstream)
            ),
            "single_upload_high_frequency_fidelity_mean": float(
                np.mean([float(row["high_frequency_coefficient_fidelity"]) for row in single])
            ),
            "full_reupload_high_frequency_fidelity_mean": float(
                np.mean([float(row["high_frequency_coefficient_fidelity"]) for row in full])
            ),
            "single_upload_functional_rank_mean": float(
                np.mean([float(row["functional_jacobian_rank"]) for row in single])
            ),
            "full_reupload_functional_rank_mean": float(
                np.mean([float(row["functional_jacobian_rank"]) for row in full])
            ),
            "single_upload_effective_dimension_mean": float(
                np.mean([float(row["functional_effective_dimension"]) for row in single])
            ),
            "full_reupload_effective_dimension_mean": float(
                np.mean([float(row["functional_effective_dimension"]) for row in full])
            ),
            "observed_bandwidth_by_upload": {
                str(uploads): sorted(
                    {
                        int(row["observed_fourier_bandwidth"])
                        for row in feature_rows
                        if int(row["uploads"]) == uploads
                    }
                )
                for uploads in range(1, config.depth + 1)
            },
            "full_reupload_wins": int(np.sum(full_rmse < single_rmse)),
            "n_tasks": config.n_tasks,
        },
        "geometry_block": {
            "maximum_gauge_amplitude": maximum_gauge,
            "state_quaternion_quotient_max_infidelity_discrepancy": (quotient_discrepancy),
            "state_quaternion_distance_max_error": max(
                float(row["state_quaternion_distance_max_error"]) for row in geometry_rows
            ),
            "quaternion_bloch_reconstruction_max_error": max(
                float(row["quaternion_bloch_reconstruction_max_error"]) for row in geometry_rows
            ),
            "raw_lift_downstream_infidelity": {
                profile: _mean_interval(rows, "downstream_infidelity", seed=703 + index)
                for index, (profile, rows) in enumerate(raw_by_profile.items())
            },
            "state_quotient_downstream_infidelity": _mean_interval(
                state_max, "downstream_infidelity", seed=710
            ),
            "quaternion_quotient_downstream_infidelity": _mean_interval(
                quaternion_max, "downstream_infidelity", seed=711
            ),
        },
        "coherent_block": {
            "largest_phase_bits": largest_bits,
            "state_preparation_oracle_calls": int(tapered["state_preparation_oracle_calls"]),
            "n_tasks": config.n_tasks,
            "mean_success_radius": {
                method: interface_mean(method, "mean_success_radius")
                for method in interface_methods
            },
            "success_radius_interval": {
                method: _mean_interval(last_rows[method], "mean_success_radius", seed=720 + index)
                for index, method in enumerate(interface_methods)
            },
            "mean_reduced_downstream_infidelity": {
                method: interface_mean(method, "mean_reduced_downstream_infidelity")
                for method in interface_methods
            },
            "reduced_infidelity_interval": {
                method: _mean_interval(
                    last_rows[method],
                    "mean_reduced_downstream_infidelity",
                    seed=730 + index,
                )
                for index, method in enumerate(interface_methods)
            },
            "sine_to_sampling_success_radius_ratio": float(tapered_radius / sampled_radius),
            "sine_to_sampling_infidelity_ratio": float(tapered_infidelity / sampled_infidelity),
            "sine_to_tophat_infidelity_ratio": float(tapered_infidelity / standard_infidelity),
            "sine_success_radius_wins": int(
                sum(
                    float(tapered_row["mean_success_radius"])
                    < float(sampled_row["mean_success_radius"])
                    for tapered_row, sampled_row in zip(
                        sorted(
                            last_rows["coherent_qae_sine"],
                            key=lambda row: int(row["task"]),
                        ),
                        sorted(
                            last_rows["measured_sampling"],
                            key=lambda row: int(row["task"]),
                        ),
                        strict=True,
                    )
                )
            ),
            "sine_infidelity_wins": int(
                sum(
                    float(tapered_row["mean_reduced_downstream_infidelity"])
                    < float(sampled_row["mean_reduced_downstream_infidelity"])
                    for tapered_row, sampled_row in zip(
                        sorted(
                            last_rows["coherent_qae_sine"],
                            key=lambda row: int(row["task"]),
                        ),
                        sorted(
                            last_rows["measured_sampling"],
                            key=lambda row: int(row["task"]),
                        ),
                        strict=True,
                    )
                )
            ),
            "infidelity_crossover_phase_bits": min(crossover) if crossover else None,
            "query_scaling_slope": {
                method: _query_scaling_slope(interface_rows, method, "mean_success_radius")
                for method in (
                    "coherent_qae_tophat",
                    "coherent_qae_sine",
                    "measured_sampling",
                )
            },
            "readout_channel_choi_negativity": {
                "coherent": float(tapered["readout_channel_choi_negativity"]),
                "measured": float(sampled["readout_channel_choi_negativity"]),
            },
            "readout_channel_choi_purity": {
                "coherent": float(tapered["readout_channel_choi_purity"]),
                "measured": float(sampled["readout_channel_choi_purity"]),
            },
            "sine_taper_work_qubits": int(tapered["taper_work_qubits"]),
            "sine_taper_preparation_compiled_cx": int(tapered["taper_prep_compiled_cx"]),
            "sine_taper_preparation_compiled_depth": int(tapered["taper_prep_compiled_depth"]),
        },
    }
