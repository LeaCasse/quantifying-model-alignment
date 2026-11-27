from __future__ import annotations

import json
from pathlib import Path

from qmaudit.canonical import content_hash, file_hash
from qmaudit.dashboard.validation import validate_dashboard_payload
from qmaudit.project import ProjectPaths

ROOT = Path(__file__).resolve().parents[1]
DASHBOARD = ROOT / "outputs" / "dashboard"


def _payload() -> dict:
    return json.loads((DASHBOARD / "dashboard-data.json").read_text(encoding="utf-8"))


def test_dashboard_is_offline_and_manifested() -> None:
    manifest = json.loads((DASHBOARD / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["offline"] is True
    assert manifest["network_dependencies"] == []
    assert manifest["semantic_authority"] == "outputs/release/scientific_summary.json"
    for name in ("index.html", "app.css", "app.js", "dashboard-data.js", "dashboard-data.json"):
        path = DASHBOARD / name
        assert path.is_file()
        assert manifest["files"][name] == file_hash(path)
    run_manifest = json.loads(
        (ROOT / "outputs" / "manifests" / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert run_manifest["dashboard"] == manifest


def test_dashboard_projection_is_canonical_and_complete() -> None:
    payload = _payload()
    raw = dict(payload)
    expected = raw.pop("dashboard_hash")
    assert content_hash(raw) == expected
    validate_dashboard_payload(ProjectPaths.from_root(ROOT), payload)
    assert payload["release"]["claim_count"] == 14
    assert payload["release"]["candidate_certificate_count"] == 43
    assert len(payload["claims"]) == 14
    assert sum(len(claim["candidates"]) for claim in payload["claims"]) == 43
    assert (
        sum(
            1
            for claim in payload["claims"]
            for candidate in claim["candidates"]
            if candidate["admitted"]
        )
        == 17
    )
    assert sum(len(claim["sensitivity"]["coalitions"]) for claim in payload["claims"]) == 352
    assert len(payload["dimension_activity"]) == 14 * 7


def test_dashboard_preserves_non_numeric_and_resource_guards() -> None:
    claims = {claim["id"]: claim for claim in _payload()["claims"]}
    full_vector = claims["hhl:full_vector"]
    proof = full_vector["proof"]["global"]
    assert proof["tau"] == "indeterminate"
    assert proof["L"] is None and proof["U"] is None and proof["p"] is None

    theorem = claims["recommendation:theorem_class_access"]
    assert theorem["representative"]["aligned_ratio"] is None
    assert theorem["proof"]["global"]["tau"] in {"undefined", "indeterminate"}

    recommendation = claims["recommendation:matched_sample_query"]
    assert recommendation["resources"]["idealized_qram"] is True
    assert recommendation["resources"]["end_to_end_allowed"] is False
    assert recommendation["resources"]["hardware_scalar_certified"] is False

    qru = claims["qru:coherent_interface_repair"]
    conclusions = " ".join(qru["conclusions"]).lower()
    assert "channel-level coherence" in conclusions
    assert "no global or asymptotic quantum-advantage claim" in conclusions


def test_dashboard_coalitions_are_validated_cost_diagnostics() -> None:
    payload = _payload()
    computed = [
        claim for claim in payload["claims"] if claim["sensitivity"]["status"] == "computed"
    ]
    assert len(computed) == 13
    for claim in computed:
        sensitivity = claim["sensitivity"]
        assert sensitivity["diagnostic_only"] is True
        factor_ids = {factor["id"] for factor in sensitivity["factors"]}
        assert sensitivity["coalitions"]
        for coalition in sensitivity["coalitions"]:
            assert set(coalition["factor_ids"]) <= factor_ids
            if not coalition["valid"]:
                assert coalition["advantage_ratio"] is None
                assert coalition["failure_reason"]
        all_factors = next(
            coalition
            for coalition in sensitivity["coalitions"]
            if set(coalition["factor_ids"]) == factor_ids
        )
        assert all_factors["valid"] is True
        aligned = claim["representative"]["aligned_ratio"]
        if aligned is not None:
            assert all_factors["advantage_ratio"] is not None
            assert abs(all_factors["advantage_ratio"] - aligned) <= 1e-9 * max(1.0, abs(aligned))


def test_dashboard_frontend_has_no_network_dependencies_and_is_accessible_by_structure() -> None:
    index = (DASHBOARD / "index.html").read_text(encoding="utf-8")
    css = (DASHBOARD / "app.css").read_text(encoding="utf-8")
    javascript = (DASHBOARD / "app.js").read_text(encoding="utf-8")
    combined = index + css + javascript
    assert "https://" not in combined
    assert "http://" not in combined.replace("http://www.w3.org/2000/svg", "")
    assert '<a class="skip-link" href="#main">' in index
    assert "<noscript>" in index
    assert "focus-visible" in css
    assert "aria-label" in javascript
    assert "No status is recomputed in the browser" in index
    assert "Cost diagnostic only" in javascript


def test_dashboard_javascript_wrapper_matches_json() -> None:
    payload = (DASHBOARD / "dashboard-data.json").read_text(encoding="utf-8")
    wrapper = (DASHBOARD / "dashboard-data.js").read_text(encoding="utf-8")
    assert wrapper.startswith("window.QMAUDIT_DASHBOARD_DATA=")
    compact = json.dumps(
        json.loads(payload),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    assert wrapper == f"window.QMAUDIT_DASHBOARD_DATA={compact};\n"
