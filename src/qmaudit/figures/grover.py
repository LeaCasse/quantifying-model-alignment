from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from ..io import read_csv
from ..project import ProjectPaths
from .common import QMA_ACCENT, QMA_INK, QMA_LIGHT, QMA_MUTED, QMA_NA, apply_qma_style, save_pdf


def _regime_index(gamma_gap: np.ndarray, *, equal_gap: float, grover_gap: float) -> np.ndarray:
    index = np.zeros_like(gamma_gap, dtype=int)
    index[(gamma_gap >= equal_gap) & (gamma_gap < grover_gap)] = 1
    index[gamma_gap >= grover_gap] = 2
    return index


def _plot_phase(axis: plt.Axes, phase_rows: list[dict[str, str]]) -> None:
    boundaries = {
        row["record_id"]: float(row["gamma_difference"])
        for row in phase_rows
        if row["record_type"] == "boundary"
    }
    scenarios = {
        row["record_id"]: {
            "gamma_q": float(row["gamma_q"]),
            "gamma_c": float(row["gamma_c"]),
        }
        for row in phase_rows
        if row["record_type"] == "scenario"
    }
    equal_gap = boundaries["equal_exponents"]
    grover_gap = boundaries["grover_quadratic_preserved"]
    gamma_q = np.linspace(0.25, 1.55, 261)
    gamma_c = np.linspace(0.25, 1.55, 261)
    q_grid, c_grid = np.meshgrid(gamma_q, gamma_c)
    gap = c_grid - q_grid
    cmap = ListedColormap([QMA_NA, QMA_LIGHT, "#E9EEF2"])
    axis.contourf(
        q_grid,
        c_grid,
        _regime_index(gap, equal_gap=equal_gap, grover_gap=grover_gap),
        levels=[-0.5, 0.5, 1.5, 2.5],
        cmap=cmap,
    )

    diagonal = np.linspace(0.25, 1.55, 400)
    axis.plot(diagonal, diagonal, color=QMA_INK, linewidth=1.25)
    grover_line = diagonal + grover_gap
    valid = grover_line <= 1.55
    axis.plot(diagonal[valid], grover_line[valid], color=QMA_INK, linewidth=1.05, linestyle="--")

    axis.text(1.19, 0.52, r"$\Gamma<0$", ha="center", va="center", fontsize=8.0)
    axis.text(0.91, 1.12, r"$0<\Gamma<1/2$", ha="center", va="center", fontsize=7.7)
    axis.text(0.41, 1.42, r"$\Gamma>1/2$", ha="center", va="center", fontsize=7.5)
    axis.text(1.31, 1.34, r"$\Gamma=0$", ha="center", va="center", fontsize=7.0, rotation=39)
    axis.text(0.43, 0.91, r"$\Gamma=1/2$", ha="center", va="center", fontsize=7.0, rotation=39)

    black = scenarios["black_box_shared"]
    shared = scenarios["shared_predicate_e2e"]
    build = scenarios["asymmetric_oracle_build"]
    black_xy = (black["gamma_q"], black["gamma_c"])
    shared_xy = (shared["gamma_q"], shared["gamma_c"])
    build_xy = (build["gamma_q"], build["gamma_c"])

    axis.annotate(
        "",
        xy=shared_xy,
        xytext=black_xy,
        arrowprops={"arrowstyle": "->", "color": QMA_INK, "linewidth": 1.05},
    )
    axis.text(0.655, 1.095, r"$\Delta\Gamma=0$", fontsize=6.8, ha="center", va="center")
    axis.annotate(
        "",
        xy=build_xy,
        xytext=black_xy,
        arrowprops={"arrowstyle": "->", "color": QMA_ACCENT, "linewidth": 1.2},
    )
    axis.text(
        0.91,
        1.015,
        r"$\Delta\Gamma=-3/4$",
        color=QMA_ACCENT,
        fontsize=6.8,
        ha="center",
        va="bottom",
    )

    axis.scatter(
        *black_xy, s=48, marker="o", facecolor="white", edgecolor=QMA_INK, linewidth=1.2, zorder=5
    )
    axis.scatter(
        *shared_xy, s=48, marker="s", facecolor="white", edgecolor=QMA_INK, linewidth=1.2, zorder=5
    )
    axis.scatter(
        *build_xy,
        s=54,
        marker="D",
        facecolor=QMA_ACCENT,
        edgecolor="white",
        linewidth=0.7,
        zorder=5,
    )
    axis.annotate(
        "black box",
        black_xy,
        xytext=(-5, 12),
        textcoords="offset points",
        ha="center",
        fontsize=6.8,
    )
    axis.annotate(
        "shared $E$", shared_xy, xytext=(7, 4), textcoords="offset points", ha="left", fontsize=6.8
    )
    axis.annotate(
        "Q build",
        build_xy,
        xytext=(7, -7),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=6.8,
        color=QMA_ACCENT,
    )

    axis.set(
        xlim=(0.25, 1.55),
        ylim=(0.25, 1.55),
        xlabel=r"Quantum exponent $\gamma_Q$",
        ylabel=r"Classical exponent $\gamma_C$",
    )
    axis.set_aspect("equal", adjustable="box")
    axis.grid(False)


def _plot_finite(
    axis: plt.Axes,
    curves: dict[str, tuple[np.ndarray, np.ndarray]],
    examples: dict[str, dict[str, float]],
    crossover_n: float,
    reference_n: float,
) -> None:
    black_n, black_ratio = curves["black_box_shared"]
    shared_n, shared_ratio = curves["shared_predicate_e2e"]
    one_n, one_ratio = curves["asymmetric_oracle_build"]
    amortized_n, amortized_ratio = curves["amortized_oracle_build"]
    if not np.allclose(black_n, shared_n) or not np.allclose(
        black_ratio, shared_ratio, rtol=1e-12, atol=1e-12
    ):
        raise RuntimeError("Black-box and shared-predicate ratios must overlap exactly.")

    axis.plot(black_n, black_ratio, color=QMA_INK, linewidth=1.9, label="shared evaluation")
    axis.plot(
        amortized_n, amortized_ratio, color=QMA_ACCENT, linewidth=1.9, label=r"build, $K=256$"
    )
    axis.plot(
        one_n, one_ratio, color=QMA_ACCENT, linewidth=1.65, linestyle="--", label=r"build, $K=1$"
    )
    axis.axhline(1.0, color=QMA_INK, linewidth=0.95, linestyle=":")
    axis.axvline(reference_n, color=QMA_MUTED, linewidth=0.85, linestyle="--")
    axis.axvline(crossover_n, color=QMA_ACCENT, linewidth=0.95, linestyle=":")

    black_reference_ratio = float(np.sqrt(reference_n))
    # Two markers at one numerical point preserve the distinct baseline scopes.
    axis.scatter([reference_n], [black_reference_ratio], s=34, marker="D", color=QMA_INK, zorder=5)
    axis.scatter(
        [reference_n],
        [black_reference_ratio],
        s=66,
        marker="o",
        facecolor="none",
        edgecolor=QMA_ACCENT,
        linewidth=1.1,
        zorder=6,
    )
    axis.annotate(
        r"$1024$",
        (reference_n, black_reference_ratio),
        xytext=(7, 5),
        textcoords="offset points",
        fontsize=7.0,
    )

    for example_id, offset in (
        ("compiled_predicate_one_shot", (7, -13)),
        ("compiled_predicate_amortized", (7, 6)),
    ):
        row = examples[example_id]
        axis.scatter([row["N"]], [row["classical_over_quantum"]], s=26, color=QMA_ACCENT, zorder=5)
        axis.annotate(
            f"${row['classical_over_quantum']:.3g}$",
            (row["N"], row["classical_over_quantum"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.0,
            color=QMA_ACCENT,
        )

    axis.scatter(
        [crossover_n],
        [1.0],
        s=30,
        facecolor="white",
        edgecolor=QMA_ACCENT,
        linewidth=1.1,
        zorder=6,
    )
    axis.annotate(
        rf"$N_\times\simeq2^{{{np.log2(crossover_n):.0f}}}$",
        (crossover_n, 1.0),
        xytext=(-5, 13),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=7.0,
        color=QMA_ACCENT,
    )

    axis.set_xscale("log", base=2)
    axis.set_yscale("log")
    axis.set_xlim(float(black_n[0]), float(black_n[-1]))
    axis.set_ylim(3e-4, 3e6)
    exponents = (4, 12, 20, 28, 36, 40)
    axis.set_xticks(
        [2.0**exponent for exponent in exponents],
        [rf"$2^{{{exponent}}}$" for exponent in exponents],
    )
    axis.set_xlabel(r"Problem size $N$")
    axis.set_ylabel(r"Ratio $C_C/C_Q$")
    axis.grid(True, which="major", color=QMA_MUTED, alpha=0.42, linewidth=0.6)
    axis.legend(fontsize=7.0, frameon=False, loc="upper left", handlelength=2.1)


def render_grover_figure(project: ProjectPaths, destination: Path | None = None) -> None:
    case_dir = project.case("grover")
    summaries = {
        row["scenario_id"]: {
            "crossover": float(row["largest_finite_crossover_N"])
            if row["largest_finite_crossover_N"]
            else np.nan,
        }
        for row in read_csv(case_dir / "summary.csv")
    }
    phase_rows = read_csv(case_dir / "phase_diagram.csv")
    grouped: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row in read_csv(case_dir / "finite_sweep.csv"):
        grouped[row["scenario_id"]].append((float(row["N"]), float(row["aligned_advantage"])))
    curves = {
        scenario: (
            np.array([item[0] for item in sorted(points)]),
            np.array([item[1] for item in sorted(points)]),
        )
        for scenario, points in grouped.items()
    }
    examples = {
        row["example_id"]: {
            "N": float(row["N"]),
            "classical_over_quantum": float(row["classical_over_quantum"]),
        }
        for row in read_csv(case_dir / "numeric_examples.csv")
    }
    crossover_n = summaries["amortized_oracle_build"]["crossover"]
    reference_n = examples["compiled_predicate_one_shot"]["N"]

    apply_qma_style()
    figure, (phase_axis, finite_axis) = plt.subplots(
        1,
        2,
        figsize=(11.8, 4.35),
        gridspec_kw={"width_ratios": [1.0, 1.30]},
    )
    _plot_phase(phase_axis, phase_rows)
    _plot_finite(finite_axis, curves, examples, crossover_n, reference_n)
    phase_axis.text(
        0.02,
        0.98,
        "(a)",
        transform=phase_axis.transAxes,
        ha="left",
        va="top",
        fontsize=9.0,
        fontweight="bold",
    )
    finite_axis.text(
        0.98,
        0.98,
        "(b)",
        transform=finite_axis.transAxes,
        ha="right",
        va="top",
        fontsize=9.0,
        fontweight="bold",
    )
    figure.tight_layout(w_pad=1.4)
    save_pdf(figure, destination or project.figures / "grover_finite_vs_asymptotic.pdf")
    plt.close(figure)
