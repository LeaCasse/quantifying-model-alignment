from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _assert_finite_json(value) -> None:
    if isinstance(value, dict):
        for item in value.values():
            _assert_finite_json(item)
    elif isinstance(value, list):
        for item in value:
            _assert_finite_json(item)
    elif isinstance(value, float):
        assert np.isfinite(value)


def test_run_all_from_clean_output_tree(tmp_path: Path):
    if os.environ.get("RUN_FULL_PIPELINE_TEST") != "1":
        pytest.skip("Full subprocess pipeline smoke test is opt-in; CI runs scripts directly before pytest.")
    output_path = ROOT / "outputs"
    output_path.mkdir(exist_ok=True)
    stale = output_path / "stale_file.txt"
    stale.write_text("stale", encoding="utf-8")

    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["MPLCONFIGDIR"] = str(tmp_path / "mplconfig")
    env["DD_TRACE_ENABLED"] = "false"
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_all.py"), "--clean"],
        cwd=ROOT,
        env=env,
        check=True,
        timeout=120,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert "Audit complete" in completed.stdout

    assert not stale.exists()

    expected = [
        output_path / "figures" / "grover_advantage_scenarios.pdf",
        output_path / "figures" / "grover_phase_diagram.pdf",
        output_path / "figures" / "grover_amortization_threshold.pdf",
        output_path / "figures" / "grover_fragility_profile.pdf",
        output_path / "figures" / "hhl_output_size_lower_bound_vs_state_proxy.pdf",
        output_path / "figures" / "hhl_task_specific_raa.pdf",
        output_path / "figures" / "hhl_fragility_profile.pdf",
        output_path / "figures" / "recommendation_native_vs_aligned.pdf",
        output_path / "figures" / "recommendation_survival_factor.pdf",
        output_path / "figures" / "recommendation_fragility_profile.pdf",
        output_path / "figures" / "recommendation_build_sensitivity.pdf",
        output_path / "figures" / "global_fragility_heatmap.pdf",
        output_path / "tables" / "audit_matrix.csv",
        output_path / "tables" / "audit_matrix.tex",
        output_path / "tables" / "fragility_matrix.csv",
        output_path / "reports" / "audit_matrix.json",
        output_path / "manifests" / "run_manifest.json",
        output_path / "figures" / "survival_audit_plot.pdf",
        output_path / "figures" / "alignment_fragility_atlas.pdf",
        output_path / "figures" / "grover_finite_vs_asymptotic.pdf",
        output_path / "tables" / "survival_audit_summary.csv",
        output_path / "tables" / "evidence_interval_audit.csv",
        output_path / "tables" / "grover_finite_asymptotic_sweep.csv",
        ROOT / "figures" / "survival_audit_plot.png",
        ROOT / "figures" / "alignment_fragility_atlas.png",
        ROOT / "figures" / "grover_finite_vs_asymptotic.png",
    ]
    for path in expected:
        assert path.is_file(), path
        assert path.stat().st_size > 0

    for path in output_path.rglob("*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        _assert_finite_json(payload)
