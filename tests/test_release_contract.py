from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from qmaudit.configuration import ConfigRegistry
from qmaudit.figures.common import EVIDENCE_STYLES
from qmaudit.manuscript import generate_scientific_macros
from qmaudit.project import ProjectPaths
from qmaudit.projections import verify_projection_roundtrip, write_scientific_views
from qmaudit.summary import build_scientific_summary, write_scientific_summary

ROOT = Path(__file__).resolve().parents[1]


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _copy_source(target: Path) -> Path:
    ignore = shutil.ignore_patterns(
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        "*.pyc",
        "*.aux",
        "*.bbl",
        "*.blg",
        "*.fdb_latexmk",
        "*.fls",
        "*.log",
        "*.out",
    )
    shutil.copytree(ROOT, target, ignore=ignore)
    shutil.rmtree(target / "outputs", ignore_errors=True)
    for relative in ("figures", "tables", "generated"):
        shutil.rmtree(target / "paper" / relative, ignore_errors=True)
    (target / "paper" / "main.pdf").unlink(missing_ok=True)
    return target


def _build_scientific_core(root: Path) -> None:
    project = ProjectPaths.from_root(root)
    project.prepare()
    configs = ConfigRegistry(root)
    summary = build_scientific_summary(project, configs)
    write_scientific_summary(project, summary)
    write_scientific_views(project, summary)
    verify_projection_roundtrip(project, summary)
    generate_scientific_macros(project, configs)


def test_unknown_configuration_key_fails_before_evaluation(tmp_path: Path):
    root = _copy_source(tmp_path / "repo")
    path = root / "configs" / "hhl.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["decorative_parameter"] = 1
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Additional properties"):
        ConfigRegistry(root)


def test_cross_field_configuration_constraints_fail_before_evaluation(tmp_path: Path):
    root = _copy_source(tmp_path / "invalid-grid")
    path = root / "configs" / "hhl.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["N_max_exp"] = payload["N_min_exp"]
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="N_max_exp must exceed N_min_exp"):
        ConfigRegistry(root)


def test_recommendation_schema_rejects_subunit_conditioning_or_norm_ratio(tmp_path: Path):
    for key in ("kappa_coefficient", "norm_ratio_coefficient"):
        root = _copy_source(tmp_path / key)
        path = root / "configs" / "recommendation.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload[key] = 0.5
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="less than the minimum"):
            ConfigRegistry(root)


def test_duplicate_claim_mapping_fails_before_evaluation(tmp_path: Path):
    root = _copy_source(tmp_path / "duplicate-claim")
    path = root / "configs" / "manuscript_claims.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["claims"].append(dict(payload["claims"][0]))
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate claim_id"):
        ConfigRegistry(root)


def test_release_configuration_is_closed_and_qru_integrated():
    report = json.loads(
        (ROOT / "outputs" / "reports" / "config_consumption.json").read_text(encoding="utf-8")
    )
    inventory = json.loads(
        (ROOT / "outputs" / "release" / "generated_inventory.json").read_text(encoding="utf-8")
    )
    assert report["all_release_fields_consumed"] is True
    assert all(row["status"] == "consumed" for row in report["fields"])
    assert set(inventory["qru_artifacts"]) == {
        "paper/figures/qru_alignment_evidence.pdf",
        "paper/figures/qru_coherent_signed_interface.pdf",
    }
    assert inventory["legacy_generated_paths"] == []
    assert inventory["status"] == "ok"


def test_evidence_marker_semantics_are_distinct_and_traced():
    marker_ids = {
        evidence: style["marker_id"]
        for evidence, style in EVIDENCE_STYLES.items()
        if evidence
        in {
            "exact",
            "stylized_estimate",
            "empirical_estimate",
            "upper_bound",
            "lower_bound",
            "undefined",
        }
    }
    assert len(set(marker_ids.values())) == len(marker_ids)
    payload = json.loads(
        (ROOT / "outputs" / "release" / "figure_semantics.json").read_text(encoding="utf-8")
    )
    for row in payload["trace"]:
        if row["semantic_role"] == "aligned_evidence":
            assert row["marker_id"] == payload["evidence_styles"][row["evidence_type"]]["marker_id"]
    evidence_rows = [row for row in payload["trace"] if row["semantic_role"] == "aligned_evidence"]
    undefined = [row for row in evidence_rows if row["evidence_type"] == "undefined"]
    assert undefined and all(row["x"] == "" for row in undefined)
    penalties = [
        row for row in payload["trace"] if row["semantic_role"] == "conditional_penalty_interval"
    ]
    assert penalties and all(
        {"rho_min", "rho_max", "rho_canonical_path"} <= set(row) for row in penalties
    )


@pytest.mark.parametrize(
    ("family", "relative_config", "mutate", "expected_changed"),
    [
        (
            "baselines",
            "configs/baselines.json",
            lambda data: data["baselines"][-1].__setitem__(
                "assumptions",
                ["Mutated explicit-access reference assumption for causality testing."],
            ),
            (
                "outputs/registry/baseline_registry.json",
                "outputs/release/scientific_summary.json",
            ),
        ),
        (
            "grover",
            "configs/grover/asymmetric_oracle_build.json",
            lambda data: data["quantum"].__setitem__("build_exponent", 1.2),
            (
                "outputs/cases/grover/summary.csv",
                "outputs/audit/claims.csv",
                "outputs/release/scientific_values.json",
                "paper/generated/scientific_values.tex",
            ),
        ),
        (
            "hhl",
            "configs/hhl.json",
            lambda data: data.__setitem__("output_precision", 0.04),
            (
                "outputs/cases/hhl/curves.csv",
                "outputs/audit/claims.csv",
                "outputs/release/scientific_values.json",
                "paper/generated/scientific_values.tex",
            ),
        ),
        (
            "qru",
            "configs/qru.json",
            lambda data: data["precision_grid"].__setitem__("representative_error", 0.006),
            (
                "outputs/cases/qru/summary.csv",
                "outputs/audit/claims.csv",
                "outputs/release/scientific_values.json",
                "paper/generated/scientific_values.tex",
            ),
        ),
        (
            "recommendation",
            "configs/recommendation.json",
            lambda data: data["sample_query_classical"].__setitem__("rank_power", 7.0),
            (
                "outputs/cases/recommendation/curves.csv",
                "outputs/audit/claims.csv",
                "outputs/release/scientific_values.json",
                "paper/generated/scientific_values.tex",
            ),
        ),
    ],
)
def test_family_mutation_reaches_declared_publication_artifacts(
    tmp_path: Path,
    family: str,
    relative_config: str,
    mutate,
    expected_changed: tuple[str, ...],
):
    baseline = {relative: _sha(ROOT / relative) for relative in expected_changed}
    root = _copy_source(tmp_path / family)
    config_path = root / relative_config
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    mutate(payload)
    config_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _build_scientific_core(root)
    for relative in expected_changed:
        assert _sha(root / relative) != baseline[relative], relative
