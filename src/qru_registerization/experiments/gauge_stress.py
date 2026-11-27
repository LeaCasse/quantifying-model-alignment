from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..qru import bloch_vector, random_qru_params, ry, rz
from ..readout_geometry import (
    analyze_readout_case,
    axis_angle,
    gauge_steering_profile,
    lift_velocity,
    projective_speed_density,
    right_fibre_lift,
    select_quotient_axis,
    select_raw_lift_axis_from_unitaries,
    tangent_energy,
)
from .runtime import (
    GAUGE_RESULTS,
    GAUGE_STRESS_CSV,
    GAUGE_STRESS_JSON,
    fingerprint,
    implementation_digest,
    read_csv,
    read_json,
    write_csv,
    write_json,
)

PROTOCOL_VERSION = 1


@dataclass(frozen=True)
class TrajectoryCase:
    depth: int
    seed: int
    xs: np.ndarray
    unitaries: np.ndarray
    states: np.ndarray
    bloch: np.ndarray
    quotient_axis: np.ndarray
    physical_weights: np.ndarray
    optimal_energy: float
    gauge_profile: np.ndarray


def _trajectory_case(
    seed: int,
    xs: np.ndarray,
    *,
    depth: int,
    scale: float,
) -> TrajectoryCase | None:
    params = random_qru_params(depth=depth, seed=seed, scale=scale)
    try:
        readout = analyze_readout_case(
            params,
            xs,
            energy_tol=1e-10,
            eigengap_tol=0.05,
        )
    except RuntimeError:
        return None
    optimum = tangent_energy(
        readout.trajectory.bloch,
        readout.axis,
        weights=readout.weights,
        xs=xs,
    )
    if optimum <= 1e-10:
        return None
    profile, _, _ = gauge_steering_profile(
        xs,
        readout.trajectory.bloch,
        readout.axis,
    )
    return TrajectoryCase(
        depth=depth,
        seed=seed,
        xs=xs,
        unitaries=readout.trajectory.unitaries,
        states=readout.trajectory.states,
        bloch=readout.trajectory.bloch,
        quotient_axis=readout.axis,
        physical_weights=readout.weights,
        optimal_energy=optimum,
        gauge_profile=profile,
    )


def _lift_metrics(case: TrajectoryCase, alpha: float) -> dict[str, float]:
    phases = alpha * case.gauge_profile
    lifted = right_fibre_lift(case.unitaries, phases)
    lifted_states = lifted[:, :, 0]
    expected = case.states * np.exp(-0.5j * phases)[:, None]
    raw = select_raw_lift_axis_from_unitaries(
        case.bloch,
        lifted,
        case.xs,
        eigengap_tol=-1.0,
    )
    quotient = select_quotient_axis(
        case.bloch,
        lifted_states,
        case.xs,
        eigengap_tol=-1.0,
    )
    if raw.axis is None or quotient.axis is None:
        raise RuntimeError("axis selection failed in gauge stress")

    def efficiency(axis: np.ndarray) -> float:
        return float(
            tangent_energy(
                case.bloch,
                axis,
                weights=case.physical_weights,
                xs=case.xs,
            )
            / case.optimal_energy
        )

    return {
        "alpha": float(alpha),
        "raw_efficiency": efficiency(raw.axis),
        "quotient_efficiency": efficiency(quotient.axis),
        "raw_axis_angle_deg": float(np.degrees(axis_angle(raw.axis, case.quotient_axis))),
        "quotient_axis_angle_deg": float(np.degrees(axis_angle(quotient.axis, case.quotient_axis))),
        "raw_eigengap": float(raw.eigengap),
        "state_equivalence_error": float(np.max(np.linalg.norm(lifted_states - expected, axis=1))),
    }


def _analytic_control(
    *,
    n_x: int = 1001,
    theta: float = 0.9,
    gauge_amplitude: float = 0.85,
    gauge_width: float = 0.50,
) -> dict[str, float]:
    xs = np.linspace(-np.pi, np.pi, n_x)
    horizontal_lift = np.asarray(
        [rz(float(x)) @ ry(theta) @ rz(float(-np.cos(theta) * x)) for x in xs]
    )
    phases = gauge_amplitude * np.tanh(xs / gauge_width)
    lifted = right_fibre_lift(horizontal_lift, phases)
    states = lifted[:, :, 0]
    bloch = np.asarray([bloch_vector(state) for state in states])
    decomposition = lift_velocity(lifted, xs)
    projective = projective_speed_density(states, xs)
    interior = slice(4, -4)
    geometry_error = float(
        np.max(np.abs(decomposition.horizontal_density[interior] - projective[interior]))
    )
    z_range = float(np.ptp(bloch[:, 2]))
    if geometry_error >= 5e-5 or z_range >= 1e-12:
        raise AssertionError("analytic gauge control failed")
    return {
        "horizontal_projective_max_error": geometry_error,
        "constant_z_range": z_range,
        "physical_speed_density": float(np.sin(theta) ** 2),
    }


def _distribution_summary(
    efficiencies: np.ndarray,
    angles: np.ndarray,
) -> dict[str, float]:
    eff_q10, eff_median, eff_q90 = np.quantile(efficiencies, [0.10, 0.50, 0.90])
    angle_q10, angle_median, angle_q90 = np.quantile(angles, [0.10, 0.50, 0.90])
    return {
        "raw_efficiency_q10": float(eff_q10),
        "raw_efficiency_median": float(eff_median),
        "raw_efficiency_q90": float(eff_q90),
        "raw_angle_q10_deg": float(angle_q10),
        "raw_angle_median_deg": float(angle_median),
        "raw_angle_q90_deg": float(angle_q90),
    }


def _implementation_digest() -> str:
    return implementation_digest(
        "experiments/runtime.py",
        "qru.py",
        "quaternion_geometry.py",
        "readout_geometry.py",
        "experiments/gauge_stress.py",
    )


def run(
    *,
    recompute: bool = False,
    depths: tuple[int, ...] = (2, 3, 5, 8),
    n_per_depth: int = 24,
    n_x: int = 401,
    scale: float = 0.9,
) -> dict[str, object]:
    implementation = _implementation_digest()
    current = fingerprint(
        {
            "protocol_version": PROTOCOL_VERSION,
            "depths": depths,
            "n_per_depth": n_per_depth,
            "n_x": n_x,
            "scale": scale,
            "implementation_digest": implementation,
        }
    )
    if not recompute and GAUGE_RESULTS.current("fingerprint", current):
        return {
            "metadata": read_json(GAUGE_STRESS_JSON),
            "summary": read_csv(GAUGE_STRESS_CSV),
        }

    xs = np.linspace(-np.pi, np.pi, n_x)
    alphas = np.linspace(0.0, 3.0, 13)
    cases: list[TrajectoryCase] = []
    seed_limits: dict[int, int] = {}
    for depth in depths:
        seed = 0
        while sum(case.depth == depth for case in cases) < n_per_depth:
            if seed >= 20 * n_per_depth:
                raise RuntimeError(f"depth {depth}: insufficient identifiable paths")
            candidate = _trajectory_case(seed, xs, depth=depth, scale=scale)
            if candidate is not None:
                cases.append(candidate)
            seed += 1
        seed_limits[depth] = seed - 1

    metrics = {
        (case.depth, case.seed): [_lift_metrics(case, float(alpha)) for alpha in alphas]
        for case in cases
    }
    summary = []
    for index, alpha in enumerate(alphas):
        rows = [metrics[(case.depth, case.seed)][index] for case in cases]
        summary.append(
            {
                "alpha": float(alpha),
                "n": len(rows),
                **_distribution_summary(
                    np.asarray([row["raw_efficiency"] for row in rows]),
                    np.asarray([row["raw_axis_angle_deg"] for row in rows]),
                ),
                "max_quotient_axis_angle_deg": float(
                    max(row["quotient_axis_angle_deg"] for row in rows)
                ),
            }
        )

    flat_metrics = [row for rows in metrics.values() for row in rows]
    max_state_error = max(row["state_equivalence_error"] for row in flat_metrics)
    max_quotient_angle = max(row["quotient_axis_angle_deg"] for row in flat_metrics)
    if max_state_error >= 1e-11 or max_quotient_angle >= 1e-6:
        raise AssertionError("gauge invariance failed")

    metadata = {
        "protocol_version": PROTOCOL_VERSION,
        "fingerprint": current,
        "implementation_digest": implementation,
        "depths": list(depths),
        "n_per_depth": n_per_depth,
        "n_trajectories": len(cases),
        "n_x": n_x,
        "parameter_scale": scale,
        "gauge_amplitudes": [float(alpha) for alpha in alphas],
        "accepted_seed_limits": seed_limits,
        "invariants": {
            "max_state_equivalence_error": max_state_error,
            "max_quotient_axis_drift_degrees": max_quotient_angle,
            **_analytic_control(),
        },
    }
    write_csv(GAUGE_STRESS_CSV, summary)
    write_json(GAUGE_STRESS_JSON, metadata)
    return {"metadata": metadata, "summary": summary}
