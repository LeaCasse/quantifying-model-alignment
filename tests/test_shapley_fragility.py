from qmaudit.shapley import compute_shapley_exact, additive_shapley_from_isolated_fragilities


def test_exact_shapley_efficiency_for_additive_game():
    dims = ("output", "access", "preprocessing")
    weights = {"output": 2.0, "access": 3.0, "preprocessing": -1.0}
    result = compute_shapley_exact(dims, lambda S: sum(weights[d] for d in S))
    assert result.values == weights
    assert abs(result.efficiency_error) < 1e-12


def test_exact_shapley_symmetry():
    dims = ("a", "b")
    result = compute_shapley_exact(dims, lambda S: len(S) ** 2)
    assert abs(result.values["a"] - result.values["b"]) < 1e-12
    assert abs(result.efficiency_error) < 1e-12


def test_exact_shapley_dummy_dimension():
    dims = ("active", "dummy")
    result = compute_shapley_exact(dims, lambda S: 5.0 if "active" in S else 0.0)
    assert result.values["dummy"] == 0.0
    assert abs(result.values["active"] - 5.0) < 1e-12


def test_additive_singleton_diagnostic_excludes_missing_dimensions():
    result = additive_shapley_from_isolated_fragilities({"output": 1.5, "access": None})
    assert result.values == {"output": 1.5}
    assert result.total == 1.5
