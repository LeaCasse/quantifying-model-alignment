from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _claims() -> dict:
    return json.loads((ROOT / "outputs/release/scientific_summary.json").read_text())["claims"]


def test_canonical_conditional_path_is_exactly_telescopic():
    for claim in _claims().values():
        diagnostic = claim["diagnostics"]["conditional_sensitivity"]
        if diagnostic["status"] != "computed":
            continue
        check = diagnostic["efficiency_check"]
        assert check["passed"] is True
        assert abs(check["residual"]) <= check["tolerance"]
        assert diagnostic["cooperative_attribution_gate"]["enabled"] is False


def test_only_semantically_executable_coalitions_are_used():
    claims = _claims()
    grover = claims["grover:amortized_oracle_build"]["diagnostics"]["conditional_sensitivity"]
    assert grover["valid_coalition_count"] == 32
    assert grover["invalid_coalition_count"] == 32
    assert grover["complete_power_set"] is False
    qru = claims["qru:coherent_interface_repair"]["diagnostics"]["conditional_sensitivity"]
    assert qru["valid_coalition_count"] == 4
    assert qru["invalid_coalition_count"] == 0
    assert qru["complete_power_set"] is True


def test_extrema_and_order_context_spread_are_consistent():
    for claim in _claims().values():
        diagnostic = claim["diagnostics"]["conditional_sensitivity"]
        if diagnostic["status"] != "computed":
            continue
        for row in diagnostic["conditional_extrema"]:
            assert row["rho_min"] <= row["rho_max"]
            assert row["order_context_spread"] == pytest.approx(row["rho_max"] - row["rho_min"])
            assert len(row["rho_min_series"]) == len(claim["numeric_series"]["problem_sizes"])
            assert len(row["rho_max_series"]) == len(claim["numeric_series"]["problem_sizes"])
            assert len(row["order_context_spread_series"]) == len(
                claim["numeric_series"]["problem_sizes"]
            )
            assert row["maximum_order_context_spread_over_grid"] == pytest.approx(
                max(row["order_context_spread_series"])
            )
        assert (
            diagnostic["additive_singleton"]["interpretation"] == "secondary_one_factor_diagnostic"
        )


def test_current_multiplicative_repairs_are_order_robust_on_valid_contexts():
    nonzero_spreads = []
    for claim in _claims().values():
        diagnostic = claim["diagnostics"]["conditional_sensitivity"]
        if diagnostic["status"] != "computed":
            continue
        nonzero_spreads.extend(
            row["maximum_order_context_spread_over_grid"]
            for row in diagnostic["conditional_extrema"]
            if abs(row["maximum_order_context_spread_over_grid"]) > 1e-12
        )
    assert nonzero_spreads == []
