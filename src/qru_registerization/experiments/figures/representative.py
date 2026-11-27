from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from ...qru import evaluate_trajectory
from ...readout_geometry import (
    canonical_axis,
    quotient_weights,
    tangent_covariance,
)
from ...training import interlaced_grid
from ..runtime import REPRESENTATIVE_JSON, read_json
from .style import (
    GRID,
    MUTED,
    NAVY,
    TEAL,
    TIME_CMAP,
    apply_style,
    plt,
    save_figure,
)


def _colored_path(axis, x: np.ndarray, y: np.ndarray, parameter: np.ndarray) -> None:
    points = np.column_stack((x, y))
    segments = np.stack((points[:-1], points[1:]), axis=1)
    collection = LineCollection(
        segments,
        cmap=TIME_CMAP,
        norm=plt.Normalize(float(parameter[0]), float(parameter[-1])),
        linewidth=2.2,
        capstyle="round",
        zorder=3,
    )
    collection.set_array(0.5 * (parameter[:-1] + parameter[1:]))
    axis.add_collection(collection)


def _cumulative_energy(
    bloch: np.ndarray,
    xs: np.ndarray,
    axis: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    dx = np.diff(xs)
    tangents = np.diff(bloch, axis=0) / dx[:, None]
    quadrature = weights * dx
    denominator = float(np.sum(quadrature))
    terms = quadrature * (tangents @ axis) ** 2
    return np.concatenate(([0.0], np.cumsum(terms) / denominator))


def _principal_frame(params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    train_x = interlaced_grid().train
    train = evaluate_trajectory(params, train_x)
    weights = quotient_weights(train.states, train_x)
    covariance = tangent_covariance(train.bloch, weights=weights, xs=train_x)
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    v1 = canonical_axis(vectors[:, order[0]])
    v2 = canonical_axis(vectors[:, order[1]])
    return v1, v2


def plot_representative_readout_geometry() -> Path:
    """Render the representative geometry underlying the principal readout."""
    apply_style()
    record = read_json(REPRESENTATIVE_JSON)
    params = np.asarray(record["student_params"], dtype=float)
    stored_axis = canonical_axis(np.asarray(record["quotient_axis"], dtype=float))
    v1, v2 = _principal_frame(params)
    if float(v1 @ stored_axis) < 0.0:
        v1 = -v1
    # Preserve the validation-selected line exactly in the displayed readout.
    v1 = stored_axis

    xs = np.linspace(-np.pi, np.pi, 321)
    trajectory = evaluate_trajectory(params, xs)
    bloch = trajectory.bloch
    weights = quotient_weights(trajectory.states, xs)
    z_axis = np.array([0.0, 0.0, 1.0])

    selected = bloch @ v1
    fixed_z = bloch[:, 2]
    selected_energy = _cumulative_energy(bloch, xs, v1, weights)
    z_energy = _cumulative_energy(bloch, xs, z_axis, weights)

    figure = plt.figure(figsize=(10.8, 4.05))
    grid = figure.add_gridspec(
        2,
        3,
        width_ratios=(1.35, 1.0, 1.0),
        height_ratios=(1.0, 0.55),
        wspace=0.33,
        hspace=0.18,
    )
    readout_axis = figure.add_subplot(grid[0, 0])
    energy_axis = figure.add_subplot(grid[1, 0], sharex=readout_axis)
    bloch_axis = figure.add_subplot(grid[:, 1])
    tangent_axis = figure.add_subplot(grid[:, 2])

    readout_axis.plot(xs, selected, color=NAVY, linewidth=2.0)
    readout_axis.plot(xs, fixed_z, color=MUTED, linewidth=1.5, linestyle="--")
    readout_axis.axhline(0.0, color=GRID, linewidth=0.7)
    readout_axis.set(
        ylabel="signed coordinate",
        xlim=(-np.pi, np.pi),
        ylim=(-1.05, 1.05),
    )
    readout_axis.tick_params(labelbottom=False)
    readout_axis.set_title("(a) Readout", loc="left", color=NAVY, fontweight="bold")
    readout_axis.grid(axis="y")
    readout_axis.legend(
        handles=(
            Line2D(
                [],
                [],
                color=NAVY,
                linewidth=2.0,
                label=r"selected $s_{\mathbf{v}_\star}$",
            ),
            Line2D(
                [],
                [],
                color=MUTED,
                linewidth=1.5,
                linestyle="--",
                label=r"fixed $Z$",
            ),
        ),
        loc="upper center",
        ncol=2,
        handlelength=2.5,
        columnspacing=1.2,
    )

    energy_axis.plot(xs, selected_energy, color=NAVY, linewidth=1.8)
    energy_axis.plot(xs, z_energy, color=MUTED, linewidth=1.4, linestyle="--")
    energy_axis.set(
        xlabel=r"input $x$",
        ylabel=r"$E_{\mathbf{v}}(x)$",
        xlim=(-np.pi, np.pi),
        xticks=(-np.pi, 0.0, np.pi),
        xticklabels=(r"$-\pi$", r"$0$", r"$\pi$"),
        ylim=(0.0, 1.08 * max(float(selected_energy[-1]), float(z_energy[-1]))),
    )
    energy_axis.grid(axis="y")

    theta = np.linspace(0.0, 2.0 * np.pi, 400)
    circle_x, circle_y = np.cos(theta), np.sin(theta)
    for axis in (bloch_axis, tangent_axis):
        axis.plot(circle_x, circle_y, color=MUTED, linewidth=0.8, alpha=0.75)
        axis.axhline(0.0, color=GRID, linewidth=0.7, zorder=0)
        axis.axvline(0.0, color=GRID, linewidth=0.7, zorder=0)
        axis.set_aspect("equal", adjustable="box")
        axis.set(xlim=(-1.05, 1.05), ylim=(-1.05, 1.05))

    _colored_path(bloch_axis, bloch[:, 0], bloch[:, 1], xs)
    xy_projection = v1[:2]
    xy_norm = float(np.linalg.norm(xy_projection))
    if xy_norm > 1e-12:
        arrow = 0.58 * xy_projection / xy_norm
        bloch_axis.annotate(
            "",
            xy=(arrow[0], arrow[1]),
            xytext=(0.0, 0.0),
            arrowprops={"arrowstyle": "-|>", "color": TEAL, "lw": 1.8},
        )
        bloch_axis.text(
            1.08 * arrow[0],
            1.08 * arrow[1],
            r"$\mathbf{v}_\star$",
            color=TEAL,
            ha="center",
            va="center",
            fontweight="bold",
        )
    bloch_axis.set(
        xlabel=r"$r_x(x)$",
        ylabel=r"$r_y(x)$",
    )
    bloch_axis.set_title("(b) Bloch projection", loc="left", color=NAVY, fontweight="bold")

    tangent_x = bloch @ v1
    tangent_y = bloch @ v2
    _colored_path(tangent_axis, tangent_x, tangent_y, xs)
    tangent_axis.set(
        xlabel=r"$\mathbf{v}_\star^T\mathbf{r}(x)$",
        ylabel=r"$\mathbf{v}_2^T\mathbf{r}(x)$",
    )
    tangent_axis.set_title("(c) Principal plane", loc="left", color=NAVY, fontweight="bold")

    colorbar_axis = figure.add_axes((0.475, 0.055, 0.44, 0.035))
    scalar = plt.cm.ScalarMappable(
        norm=plt.Normalize(-np.pi, np.pi),
        cmap=TIME_CMAP,
    )
    colorbar = figure.colorbar(scalar, cax=colorbar_axis, orientation="horizontal")
    colorbar.set_ticks((-np.pi, 0.0, np.pi), labels=(r"$-\pi$", r"$0$", r"$\pi$"))
    colorbar.set_label(r"input $x$", labelpad=1.0)
    colorbar.outline.set_linewidth(0.6)

    figure.subplots_adjust(left=0.065, right=0.985, top=0.94, bottom=0.17)
    return save_figure(figure, "representative_readout_geometry")
