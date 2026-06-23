from __future__ import annotations

import json
import shutil
from pathlib import Path

from qmaudit.config_schema import build_config_causality_signature, discover_config_files

ROOT = Path(__file__).resolve().parents[1]


def _copy_configs(tmp_path: Path) -> Path:
    target = tmp_path / "configs"
    shutil.copytree(ROOT / "configs", target)
    return target


def _mutate(config_root: Path, relative_path: str, mutator) -> None:
    path = config_root / relative_path
    payload = json.loads(path.read_text(encoding="utf-8"))
    mutator(payload)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_expected_config_files_are_discovered():
    paths = {str(path.relative_to(ROOT)) for path in discover_config_files(ROOT)}
    assert "configs/grover/black_box_shared.json" in paths
    assert "configs/hhl.json" in paths
    assert "configs/recommendation.json" in paths


def test_grover_numeric_config_changes_causality_signature(tmp_path: Path):
    config_root = _copy_configs(tmp_path)
    before = build_config_causality_signature(config_root)["signature_hash"]
    _mutate(
        config_root,
        "grover/black_box_shared.json",
        lambda payload: payload["quantum"].__setitem__("query_coefficient", 1.5),
    )
    after = build_config_causality_signature(config_root)["signature_hash"]
    assert before != after


def test_hhl_numeric_config_changes_causality_signature(tmp_path: Path):
    config_root = _copy_configs(tmp_path)
    before = build_config_causality_signature(config_root)["signature_hash"]
    _mutate(config_root, "hhl.json", lambda payload: payload.__setitem__("output_precision", 0.04))
    after = build_config_causality_signature(config_root)["signature_hash"]
    assert before != after


def test_recommendation_numeric_config_changes_causality_signature(tmp_path: Path):
    config_root = _copy_configs(tmp_path)
    before = build_config_causality_signature(config_root)["signature_hash"]
    _mutate(
        config_root,
        "recommendation.json",
        lambda payload: payload["sample_query_classical"].__setitem__("rank_power", 7.0),
    )
    after = build_config_causality_signature(config_root)["signature_hash"]
    assert before != after
