from __future__ import annotations

import numpy as np

from qru_registerization.qru import (
    evaluate_trajectory,
    qru_bloch_and_jacobian,
    random_qru_params,
)
from qru_registerization.training import (
    interlaced_grid,
    paired_bootstrap_mean_difference,
    state_infidelity,
    state_loss,
)


def test_exact_bloch_jacobian_matches_finite_differences() -> None:
    params = random_qru_params(depth=3, seed=8, scale=0.45)
    xs = np.array([-0.8, -0.1, 0.7])
    bloch, jacobian = qru_bloch_and_jacobian(params, xs)
    assert np.allclose(bloch, evaluate_trajectory(params, xs).bloch, atol=1e-12)

    step = 1e-6
    for layer in range(params.shape[0]):
        for parameter in range(params.shape[1]):
            plus = params.copy()
            minus = params.copy()
            plus[layer, parameter] += step
            minus[layer, parameter] -= step
            finite_difference = (
                evaluate_trajectory(plus, xs).bloch - evaluate_trajectory(minus, xs).bloch
            ) / (2.0 * step)
            assert np.allclose(
                jacobian[:, :, layer, parameter],
                finite_difference,
                atol=4e-9,
                rtol=4e-9,
            )


def test_bloch_state_loss_equals_four_times_pure_state_infidelity() -> None:
    xs = np.linspace(-1.0, 1.0, 19)
    first = evaluate_trajectory(random_qru_params(depth=3, seed=2, scale=0.5), xs)
    second = evaluate_trajectory(random_qru_params(depth=4, seed=5, scale=0.5), xs)
    direct_infidelity = np.mean(
        1.0 - np.abs(np.sum(np.conj(first.states) * second.states, axis=1)) ** 2
    )
    assert np.isclose(state_loss(first.bloch, second.bloch), 4.0 * direct_infidelity)
    assert np.isclose(state_infidelity(first.bloch, second.bloch), direct_infidelity)


def test_interlaced_grid_is_disjoint_uniform_and_domain_covering() -> None:
    grid = interlaced_grid(17)
    for values in (grid.train, grid.validation, grid.test):
        assert len(values) == 17
        assert np.all(np.diff(values) > 0.0)
        assert np.allclose(np.diff(values), np.diff(values)[0])
    combined = np.concatenate([grid.train, grid.validation, grid.test])
    assert len(np.unique(combined)) == len(combined)
    assert combined.min() > -np.pi
    assert combined.max() < np.pi


def test_paired_bca_bootstrap_is_deterministic() -> None:
    first = np.array([0.6, 0.8, 0.7, 0.9, 0.75, 0.85])
    second = first - np.array([0.1, 0.2, 0.05, 0.15, 0.08, 0.12])
    result_a = paired_bootstrap_mean_difference(first, second, n_resamples=2000, seed=31)
    result_b = paired_bootstrap_mean_difference(first, second, n_resamples=2000, seed=31)
    assert result_a == result_b
    assert result_a[1] > 0.0
    assert result_a[1] <= result_a[0] <= result_a[2]


def test_state_fit_selection_never_contains_test_metrics() -> None:
    from qru_registerization.training import fit_state_teacher

    grid = interlaced_grid(9)
    teacher_params = random_qru_params(depth=2, seed=21, scale=0.35)
    teacher_train = evaluate_trajectory(teacher_params, grid.train).bloch
    teacher_validation = evaluate_trajectory(teacher_params, grid.validation).bloch
    best, candidates = fit_state_teacher(
        train_x=grid.train,
        validation_x=grid.validation,
        teacher_train=teacher_train,
        teacher_validation=teacher_validation,
        candidate_depths=(2,),
        restarts=1,
        seed=4,
        max_nfev=30,
    )
    assert candidates
    assert best.validation_loss == min(candidate.validation_loss for candidate in candidates)
    assert not hasattr(best, "test_loss")
    assert not hasattr(best, "test_infidelity")


def test_committed_trained_protocol_is_strict_holdout() -> None:
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    summary = json.loads((root / "results" / "geometric" / "benchmark_summary.json").read_text())
    representative = json.loads(
        (root / "results" / "geometric" / "representative.json").read_text()
    )
    assert summary["protocol_version"] >= 2
    assert summary["candidate_fit_count"] == 48
    for candidate in representative["candidate_fits"]:
        assert "test_loss" not in candidate
        assert "test_infidelity" not in candidate


def test_validation_task_protocol_smoke() -> None:
    from qru_registerization.validation import ValidationConfig, train_task

    config = ValidationConfig(
        n_tasks=1,
        teacher_depth=2,
        candidate_depths=(2,),
        restarts=1,
        n_per_split=7,
        max_nfev=20,
    )
    record = train_task(0, config)
    assert record["selected_depth"] == 2
    assert record["gauge_state_equivalence_error"] < 1e-12
    assert 0.0 <= record["quotient_test_efficiency"] <= 1.0 + 1e-12
    assert "test_loss" not in record["candidate_fits"][0]
