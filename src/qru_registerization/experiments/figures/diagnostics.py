from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ...training import bootstrap_mean_interval
from ..runtime import (
    BENCHMARK_METRICS_CSV,
    INTERFACE_RESOURCES_CSV,
    REGISTER_TASKS_CSV,
    REGULARIZATION_GRID_CSV,
    REGULARIZATION_SELECTED_CSV,
    read_csv,
)
from .style import (
    GRID,
    NAVY,
    TEAL,
    TEAL_LIGHT,
    TIME_CMAP,
    apply_style,
    plt,
    save_figure,
)


def _plot_alignment(axis, rows: list[dict[str, object]]) -> None:
    methods = ("quotient", "raw_lift", "raw_lift_gauged")
    labels = ("quotient", "raw lift", "raw + gauge")
    colors = (NAVY, TEAL, TEAL_LIGHT)
    edges = (NAVY, TEAL, TEAL)
    rng = np.random.default_rng(31)
    positions = np.arange(len(methods))[::-1]
    for index, (position, method, color, edge) in enumerate(
        zip(positions, methods, colors, edges, strict=True)
    ):
        values = np.asarray(
            [float(row[f"{method}_test_efficiency"]) for row in rows],
            dtype=float,
        )
        finite = values[np.isfinite(values)]
        axis.scatter(
            finite,
            position + rng.uniform(-0.105, 0.105, size=len(finite)),
            facecolor=color,
            edgecolor=edge,
            s=15,
            linewidths=0.3,
            alpha=0.42 if method != "raw_lift_gauged" else 0.65,
            zorder=2,
        )
        mean, lower, upper = bootstrap_mean_interval(finite, seed=900 + index)
        axis.errorbar(
            mean,
            position,
            xerr=[[mean - lower], [upper - mean]],
            fmt="o",
            color=edge,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.7,
            markersize=6.0,
            capsize=2.5,
            linewidth=1.5,
            zorder=4,
        )
    axis.axvline(1.0, color=GRID, linewidth=0.8, zorder=0)
    axis.set_yticks(positions, labels)
    axis.set(
        xlabel=r"held-out alignment $\eta$",
        xlim=(0.30, 1.025),
        ylim=(-0.55, len(methods) - 0.45),
    )
    axis.set_title("(a) Readout", loc="left", color=NAVY, fontweight="bold")
    axis.grid(axis="x")
    axis.tick_params(axis="y", length=0)


def _regularization_curve(rows: list[dict[str, object]]):
    curve = []
    for index, gauge_lambda in enumerate(sorted({float(row["gauge_lambda"]) for row in rows})):
        selected = [row for row in rows if float(row["gauge_lambda"]) == gauge_lambda]
        infidelity = np.asarray([float(row["test_infidelity_delta"]) for row in selected])
        retained = np.asarray([float(row["test_vertical_retained"]) for row in selected])
        if gauge_lambda == 0.0:
            x_mean = x_low = x_high = 0.0
            y_mean = y_low = y_high = 1.0
        else:
            x_mean, x_low, x_high = bootstrap_mean_interval(infidelity, seed=9300 + index)
            y_mean, y_low, y_high = bootstrap_mean_interval(retained, seed=9400 + index)
        curve.append((gauge_lambda, x_mean, x_low, x_high, y_mean, y_low, y_high))
    return curve


def _plot_regularization(
    axis,
    candidate_rows: list[dict[str, object]],
    selected_rows: list[dict[str, object]],
) -> None:
    curve = _regularization_curve(candidate_rows)
    selected_x = np.asarray([float(row["test_infidelity_delta"]) for row in selected_rows])
    selected_y = np.asarray([float(row["test_vertical_retained"]) for row in selected_rows])
    sx, sx_low, sx_high = bootstrap_mean_interval(selected_x, seed=9501)
    sy, sy_low, sy_high = bootstrap_mean_interval(selected_y, seed=9502)
    colors = TIME_CMAP(np.linspace(0.12, 0.98, len(curve)))

    axis.plot(
        [item[1] for item in curve],
        [item[4] for item in curve],
        color=NAVY,
        linewidth=1.2,
        zorder=2,
        label=r"fixed $\lambda$",
    )
    for entry, color in zip(curve, colors, strict=True):
        _, x_mean, x_low, x_high, y_mean, y_low, y_high = entry
        axis.errorbar(
            x_mean,
            y_mean,
            xerr=[[x_mean - x_low], [x_high - x_mean]],
            yerr=[[y_mean - y_low], [y_high - y_mean]],
            fmt="o",
            color=color,
            markeredgecolor="white",
            markeredgewidth=0.6,
            markersize=5.2,
            capsize=1.8,
            linewidth=0.9,
            zorder=4,
        )
    axis.scatter(
        selected_x,
        selected_y,
        s=11,
        facecolor=TEAL_LIGHT,
        edgecolor=TEAL,
        linewidth=0.3,
        alpha=0.38,
        zorder=1,
    )
    axis.errorbar(
        sx,
        sy,
        xerr=[[sx - sx_low], [sx_high - sx]],
        yerr=[[sy - sy_low], [sy_high - sy]],
        fmt="D",
        color=TEAL,
        markerfacecolor=TEAL,
        markeredgecolor="white",
        markeredgewidth=0.7,
        markersize=6.0,
        capsize=2.2,
        linewidth=1.3,
        label="selected",
        zorder=5,
    )
    axis.axhline(1.0, color=GRID, linewidth=0.75, zorder=0)
    axis.axvline(0.0, color=GRID, linewidth=0.75, zorder=0)
    axis.set_xscale("symlog", linthresh=2e-5, linscale=1.0, base=10)
    axis.set(
        xlabel=r"test infidelity change",
        ylabel=r"vertical action retained",
        xlim=(-2.5e-5, 1.0e-2),
        ylim=(-0.04, 1.10),
    )
    axis.set_title("(b) Regularization", loc="left", color=NAVY, fontweight="bold")
    axis.grid(axis="y")
    axis.legend(loc="upper right", handlelength=1.3)


def _as_float(row: dict[str, object], key: str) -> float:
    return float(row[key])


def _as_int(row: dict[str, object], key: str) -> int:
    return int(float(row[key]))


def _group_rows(
    rows: Sequence[dict[str, object]],
    axis_type: str,
    regularization: str,
    phase_bits: int,
) -> list[dict[str, object]]:
    return [
        row
        for row in rows
        if str(row["axis_type"]) == axis_type
        and str(row["regularization"]) == regularization
        and _as_int(row, "phase_bits") == phase_bits
    ]


def _plot_axis_precision(
    axis,
    task_rows: Sequence[dict[str, object]],
    resource_rows: Sequence[dict[str, object]],
) -> None:
    resources = sorted(resource_rows, key=lambda row: _as_int(row, "phase_bits"))
    precisions = [_as_int(row, "phase_bits") for row in resources]
    for axis_type, color, marker, linestyle, label in (
        ("quotient", NAVY, "o", "-", "quotient"),
        ("fixed_z", TEAL, "D", "--", r"fixed $Z$"),
    ):
        medians: list[float] = []
        q25: list[float] = []
        q75: list[float] = []
        for phase_bits in precisions:
            group = _group_rows(task_rows, axis_type, "control", phase_bits)
            values = np.asarray(
                [_as_float(row, "expected_teacher_abs_error") for row in group],
                dtype=float,
            )
            medians.append(float(np.median(values)))
            q25.append(float(np.quantile(values, 0.25)))
            q75.append(float(np.quantile(values, 0.75)))
        axis.plot(
            precisions,
            medians,
            color=color,
            marker=marker,
            linestyle=linestyle,
            linewidth=1.8,
            markersize=5.2,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.65,
            label=label,
            zorder=4,
        )
        axis.vlines(
            precisions,
            q25,
            q75,
            color=color,
            alpha=0.55,
            linewidth=1.05,
            zorder=2,
        )
    axis.set(
        xlabel=r"phase bits $m_\phi$",
        ylabel=r"median teacher error",
        xticks=precisions,
        ylim=(0.0, None),
    )
    axis.grid(True, which="major")
    axis.set_title("(c) Axis--precision", loc="left", color=NAVY, fontweight="bold")
    axis.legend(loc="upper right", handlelength=2.0)


def plot_geometry_register_validation(
    benchmark_rows: Sequence[dict[str, object]],
    candidate_rows: Sequence[dict[str, object]],
    selected_rows: Sequence[dict[str, object]],
    task_rows: Sequence[dict[str, object]],
    resource_rows: Sequence[dict[str, object]],
) -> Path:
    """Plot the nonredundant geometry, regularization, and register diagnostics."""
    apply_style()
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(12.0, 3.05),
        gridspec_kw={"width_ratios": (0.96, 1.10, 1.02)},
    )
    _plot_alignment(axes[0], list(benchmark_rows))
    _plot_regularization(axes[1], list(candidate_rows), list(selected_rows))
    _plot_axis_precision(axes[2], task_rows, resource_rows)
    figure.subplots_adjust(
        wspace=0.38,
        bottom=0.22,
        top=0.90,
        left=0.058,
        right=0.985,
    )
    output = save_figure(figure, "geometry_register_validation")
    plt.close(figure)
    return output


def render_geometry_validation() -> Path:
    """Render the geometry/register diagnostic from committed tables."""
    return plot_geometry_register_validation(
        read_csv(BENCHMARK_METRICS_CSV),
        read_csv(REGULARIZATION_GRID_CSV),
        read_csv(REGULARIZATION_SELECTED_CSV),
        read_csv(REGISTER_TASKS_CSV),
        read_csv(INTERFACE_RESOURCES_CSV),
    )
