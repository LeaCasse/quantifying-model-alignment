from __future__ import annotations

import numpy as np

from qru_registerization.experiments.ablation import (
    AblationConfig,
    interface_rows,
    target_values,
)


def test_independent_targets_have_requested_range_and_bandwidth() -> None:
    xs = np.linspace(-np.pi, np.pi, 1024, endpoint=False)
    target = target_values(xs, seed=31007, bandwidth=4, peak=0.85)
    assert np.max(np.abs(target)) <= 0.85001
    spectrum = np.abs(np.fft.rfft(target) / len(target))
    assert np.max(spectrum[5:]) < 1e-12
    assert np.min(spectrum[1:5]) > 1e-3


def test_coherent_ablation_preserves_channel_entanglement() -> None:
    config = AblationConfig(
        n_tasks=1,
        n_per_split=9,
        interface_phase_bits=(3,),
    )
    rows = interface_rows(config)
    coherent = [row for row in rows if str(row["method"]).startswith("coherent_qae_")]
    measured = next(row for row in rows if row["method"] == "measured_sampling")
    assert {row["method"] for row in coherent} == {
        "coherent_qae_tophat",
        "coherent_qae_sine",
    }
    assert all(
        row["state_preparation_oracle_calls"] == measured["state_preparation_oracle_calls"]
        for row in coherent
    )
    assert all(
        np.isclose(row["readout_channel_choi_negativity"], 0.5, atol=1e-14) for row in coherent
    )
    assert np.isclose(measured["readout_channel_choi_negativity"], 0.0, atol=1e-14)
    assert all(row["mid_circuit_measurement"] is False for row in coherent)
    assert measured["mid_circuit_measurement"] is True
