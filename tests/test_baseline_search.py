from __future__ import annotations

import csv
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from qmaudit.baselines import BaselineQuery, build_baseline_registry
from qmaudit.configuration import ConfigRegistry
from qmaudit.project import ProjectPaths
from qmaudit.semantic_guards import SemanticInvariantError, validate_scientific_summary
from qmaudit.studies.recommendation import _parameter_scope
from qmaudit.summary import build_scientific_summary

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def summary_object():
    project = ProjectPaths.from_root(ROOT)
    return build_scientific_summary(project, ConfigRegistry(ROOT))


def _summary() -> dict:
    return json.loads((ROOT / "outputs" / "release" / "scientific_summary.json").read_text())


def _replace_claim(summary, replacement):
    return replace(
        summary,
        claims=tuple(
            replacement if claim.claim_id == replacement.claim_id else claim
            for claim in summary.claims
        ),
    )


def test_versioned_registry_queries_are_deterministic_and_typed():
    registry = build_baseline_registry(ConfigRegistry(ROOT))
    assert len(registry.registry_hash) == 64
    assert len(registry.specs) == 10
    query = BaselineQuery(case_family="Recommendation", task="recommendation_sample")
    assert [item.baseline_id for item in registry.query(query)] == [
        "recommendation_explicit_scan",
        "recommendation_sample_query",
    ]
    qru_query = BaselineQuery(case_family="QRU", task="signed_downstream_control")
    assert [item.baseline_id for item in registry.query(qru_query)] == ["qru_measure_reprepare"]


def test_hhl_native_state_absence_is_registry_relative_not_absolute():
    claim = _summary()["claims"]["hhl:state_output"]
    search = claim["baseline_search"]
    assert search["coverage_status"] == "registry_relative_empty"
    assert search["retrieved_candidate_ids"]
    assert not search["admitted_candidate_ids"]
    assert set(search["rejected_candidate_ids"]) == set(search["retrieved_candidate_ids"])
    assert "not an impossibility claim" in search["completeness_basis"]


def test_hhl_output_claims_are_derived_without_replacing_native_state_claim():
    summary = _summary()["claims"]
    for claim_id in ("hhl:solution_sample", "hhl:observable", "hhl:k_entry", "hhl:full_vector"):
        claim = summary[claim_id]
        assert claim["lineage"]["source_claim_id"] == "hhl:state_output"
        assert claim["lineage"]["preserves_original_claim"] is False
        repairs = claim["baseline_search"]["repair_plans"]
        assert repairs
        assert all(item["executed"] for item in repairs)
        assert all(item["utility_preserving"] for item in repairs)


def test_recommendation_search_records_rejected_explicit_and_admitted_sq_baselines():
    for claim_id, claim in _summary()["claims"].items():
        if not claim_id.startswith("recommendation:"):
            continue
        outcomes = {item["candidate_id"]: item for item in claim["baseline_search"]["outcomes"]}
        assert set(outcomes) == {
            "recommendation_explicit_scan",
            "recommendation_sample_query",
        }
        assert outcomes["recommendation_explicit_scan"]["admitted"] is False
        assert set(outcomes["recommendation_explicit_scan"]["rejection_dimensions"]) == {
            "access",
            "input",
            "oracle",
        }
        assert outcomes["recommendation_sample_query"]["admitted"] is True


def test_baseline_search_and_lineage_csvs_are_direct_claim_views():
    summary = _summary()["claims"]
    with (ROOT / "outputs" / "audit" / "baseline_search.csv").open(newline="") as handle:
        search_rows = list(csv.DictReader(handle))
    with (ROOT / "outputs" / "audit" / "claim_lineage.csv").open(newline="") as handle:
        lineage_rows = {row["claim_id"]: row for row in csv.DictReader(handle)}
    expected_outcomes = sum(len(claim["baseline_search"]["outcomes"]) for claim in summary.values())
    assert len(search_rows) == expected_outcomes
    assert set(lineage_rows) == set(summary)
    for claim_id, claim in summary.items():
        assert lineage_rows[claim_id]["derivation_type"] == claim["lineage"]["derivation_type"]


def test_baseline_coverage_and_cross_claim_repair_routes_are_direct_views():
    summary = _summary()["claims"]
    with (ROOT / "outputs" / "audit" / "baseline_coverage.csv").open(newline="") as handle:
        coverage = {row["claim_id"]: row for row in csv.DictReader(handle)}
    assert set(coverage) == set(summary)
    state = coverage["hhl:state_output"]
    assert state["coverage_status"] == "registry_relative_empty"
    assert int(state["admitted_count"]) == 0
    assert int(state["derived_repair_route_count"]) == 8

    with (ROOT / "outputs" / "audit" / "repair_routes.csv").open(newline="") as handle:
        routes = list(csv.DictReader(handle))
    hhl_routes = [row for row in routes if row["source_claim_id"] == "hhl:state_output"]
    assert hhl_routes
    assert {row["derived_claim_id"] for row in hhl_routes} == {
        "hhl:solution_sample",
        "hhl:observable",
        "hhl:k_entry",
        "hhl:full_vector",
    }
    assert all(row["executed"] == "True" for row in hhl_routes)
    assert all(row["derived_candidate_admitted"] == "True" for row in hhl_routes)


def test_recommendation_dependency_projection_locks_all_declared_parameters():
    with (ROOT / "outputs" / "audit" / "recommendation_dependency_scope.csv").open(
        newline=""
    ) as handle:
        rows = {row["parameter"]: row for row in csv.DictReader(handle)}
    assert set(rows) == {"D", "r", "epsilon", "kappa", "nu"}
    assert rows["D"]["dependency_status"] == "dimension_variable"
    assert all(
        rows[name]["dependency_status"] == "fixed" for name in ("r", "epsilon", "kappa", "nu")
    )
    assert float(rows["r"]["ratio_power_gap"]) == 4.0
    assert float(rows["epsilon"]["ratio_power_gap"]) == -3.0
    assert float(rows["kappa"]["ratio_power_gap"]) == 0.0
    assert float(rows["nu"]["ratio_power_gap"]) == 0.0


def test_parametric_scope_distinguishes_fixed_cancelled_and_active_dependencies():
    config = json.loads((ROOT / "configs" / "recommendation.json").read_text())
    cancelled = deepcopy(config)
    cancelled["kappa_exponent"] = 0.25
    cancelled_scope = _parameter_scope(cancelled)
    assert cancelled_scope["dimension_only_claim_valid"] is True
    assert "kappa" in cancelled_scope["cancelled_varying"]

    active = deepcopy(cancelled)
    active["sample_query_classical"]["kappa_power"] = 2.0
    active_scope = _parameter_scope(active)
    assert active_scope["dimension_only_claim_valid"] is False
    assert active_scope["uncancelled_varying"] == ["kappa"]
    assert active_scope["effective_dimension_exponent"] == pytest.approx(0.5)


def test_semantic_guard_rejects_absolute_empty_baseline_overclaim(summary_object):
    claim = summary_object.by_id()["hhl:state_output"]
    search = replace(
        claim.baseline_search,
        coverage_status="declared_registry_subset",
        completeness_basis="No classical baseline exists.",
    )
    bad_claim = replace(claim, baseline_search=search)
    with pytest.raises(SemanticInvariantError, match="not registry-qualified"):
        validate_scientific_summary(_replace_claim(summary_object, bad_claim))


def test_search_contract_rejects_unrecorded_recommendation_baseline(summary_object):
    claim = summary_object.by_id()["recommendation:matched_sample_query"]
    with pytest.raises(ValueError, match="exactly one search outcome"):
        replace(
            claim.baseline_search,
            outcomes=tuple(
                item
                for item in claim.baseline_search.outcomes
                if item.candidate_id != "recommendation_explicit_scan"
            ),
        )
