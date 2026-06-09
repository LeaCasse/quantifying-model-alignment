from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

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
    output_path = ROOT / "outputs"
    if output_path.exists():
        for child in sorted(output_path.rglob("*"), reverse=True):
            if child.is_file() or child.is_symlink():
                child.unlink()
            elif child.is_dir():
                child.rmdir()
        output_path.rmdir()

    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["MPLCONFIGDIR"] = str(tmp_path / "mplconfig")
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_all.py")],
        cwd=ROOT,
        env=env,
        check=True,
        timeout=120,
    )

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
    ]
    for path in expected:
        assert path.is_file()
        assert path.stat().st_size > 0

    for path in output_path.rglob("*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        _assert_finite_json(payload)
