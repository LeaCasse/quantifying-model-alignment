from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ...training import bootstrap_mean_interval
from ..runtime import (
    ABLATION_COHERENCE_CSV,
    ABLATION_FEATURES_CSV,
    ABLATION_GEOMETRY_CSV,
    read_csv,
)
from .style import NAVY, TEAL, apply_style, plt, save_figure


def _mean_ci_by_group(
    rows: Sequence[dict[str, object]],
    group_key: str,
    value_key: str,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    groups = sorted({float(row[group_key]) for row in rows})
    means: list[float] = []
    lows: list[float] = []
    highs: list[float] = []
    for index, group in enumerate(groups):
        values = np.asarray(
            [float(row[value_key]) for row in rows if float(row[group_key]) == group],
            dtype=float,
        )
        if np.allclose(values, values[0], rtol=0.0, atol=1e-14):
            mean = low = high = float(values[0])
        else:
            mean, low, high = bootstrap_mean_interval(values, seed=seed + index)
        means.append(mean)
        lows.append(low)
        highs.append(high)
    return (
        np.asarray(groups),
        np.asarray(means),
        np.asarray(lows),
        np.asarray(highs),
    )


def plot_ablation(
    feature_rows: Sequence[dict[str, object]],
    geometry_rows: Sequence[dict[str, object]],
    interface_rows: Sequence[dict[str, object]],
) -> Path:
    """Plot one matched diagnostic for each proposed pipeline block."""
    apply_style()
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(12.0, 3.05),
        gridspec_kw={"width_ratios": (1.0, 1.02, 1.05)},
    )

    # (a) Re-uploading: fixed trainable blocks, variable data injections.
    uploads, rmse, rmse_low, rmse_high = _mean_ci_by_group(
        feature_rows,
        "uploads",
        "test_rmse",
        seed=12000,
    )
    _, dimension, dimension_low, dimension_high = _mean_ci_by_group(
        feature_rows,
        "uploads",
        "functional_effective_dimension",
        seed=12100,
    )
    axes[0].errorbar(
        uploads,
        rmse,
        yerr=[rmse - rmse_low, rmse_high - rmse],
        color=NAVY,
        marker="o",
        markerfacecolor=NAVY,
        markeredgecolor="white",
        markeredgewidth=0.6,
        linewidth=1.8,
        capsize=2.0,
        label="test RMSE",
    )
    axes[0].set_yscale("log")
    axes[0].set(
        xlabel="data uploads",
        ylabel="test RMSE",
        xticks=uploads,
        xlim=(0.78, float(max(uploads)) + 0.22),
    )
    axes[0].grid(axis="y")
    dimension_axis = axes[0].twinx()
    dimension_axis.errorbar(
        uploads,
        dimension,
        yerr=[dimension - dimension_low, dimension_high - dimension],
        color=TEAL,
        marker="D",
        markerfacecolor=TEAL,
        markeredgecolor="white",
        markeredgewidth=0.6,
        linewidth=1.5,
        linestyle="--",
        capsize=2.0,
        label=r"$d_{\mathrm{eff}}$",
    )
    dimension_axis.set_ylabel(r"effective dimension $d_{\mathrm{eff}}$", color=TEAL)
    dimension_axis.tick_params(axis="y", colors=TEAL)
    dimension_axis.spines["right"].set_color(TEAL)
    dimension_axis.set_ylim(0.0, float(np.max(dimension_high)) + 0.45)
    axes[0].set_title("(a) Re-uploading", loc="left", color=NAVY, fontweight="bold")
    handles_a, labels_a = axes[0].get_legend_handles_labels()
    handles_b, labels_b = dimension_axis.get_legend_handles_labels()
    axes[0].legend(
        handles_a + handles_b,
        labels_a + labels_b,
        loc="upper right",
        handlelength=1.7,
    )

    # (b) Geometry: quotient invariance versus lift-sensitive weighting.
    geometry_specs = (
        ("state_quotient", "adversarial", NAVY, "-", "o", "quotient"),
        (
            "raw_quaternion_lift",
            "smooth_random",
            TEAL,
            "--",
            "D",
            "raw lift: random",
        ),
        (
            "raw_quaternion_lift",
            "adversarial",
            TEAL,
            ":",
            "^",
            "raw lift: adversarial",
        ),
    )
    for method_index, (method, profile, color, linestyle, marker, label) in enumerate(
        geometry_specs
    ):
        selected = [
            row
            for row in geometry_rows
            if str(row["method"]) == method and str(row["gauge_profile"]) == profile
        ]
        amplitude, mean, low, high = _mean_ci_by_group(
            selected,
            "gauge_amplitude",
            "downstream_infidelity",
            seed=12200 + 20 * method_index,
        )
        plot_values = np.maximum(mean, 1e-16)
        lower_values = np.maximum(low, 1e-16)
        upper_values = np.maximum(high, 1e-16)
        axes[1].errorbar(
            amplitude,
            plot_values,
            yerr=[plot_values - lower_values, upper_values - plot_values],
            color=color,
            linestyle=linestyle,
            marker=marker,
            markerfacecolor=("white" if profile == "adversarial" else color),
            markeredgecolor=color,
            markeredgewidth=0.9,
            markersize=4.2,
            linewidth=1.65,
            capsize=1.6,
            label=label,
        )
    axes[1].set_yscale("log")
    axes[1].set(
        xlabel=r"gauge amplitude $\alpha$",
        ylabel="control infidelity",
        xlim=(
            min(float(row["gauge_amplitude"]) for row in geometry_rows),
            max(float(row["gauge_amplitude"]) for row in geometry_rows),
        ),
        ylim=(1e-16, 1.0),
    )
    axes[1].grid(axis="y")
    axes[1].set_title("(b) Gauge quotient", loc="left", color=NAVY, fontweight="bold")
    axes[1].legend(loc="lower right", handlelength=1.8)

    # (c) Coherence: equal-query tapered QAE and measure--reprepare.
    interface_specs = (
        ("coherent_qae_tophat", NAVY, "o", ":", "top-hat"),
        ("coherent_qae_sine", NAVY, "s", "-", "sine taper"),
        ("measured_sampling", TEAL, "D", "--", "measured"),
    )
    for method_index, (method, color, marker, linestyle, label) in enumerate(interface_specs):
        selected = [row for row in interface_rows if str(row["method"]) == method]
        calls, radius, radius_low, radius_high = _mean_ci_by_group(
            selected,
            "state_preparation_oracle_calls",
            "mean_success_radius",
            seed=12400 + 20 * method_index,
        )
        axes[2].errorbar(
            calls,
            radius,
            yerr=[radius - radius_low, radius_high - radius],
            color=color,
            marker=marker,
            markerfacecolor=("white" if method == "coherent_qae_tophat" else color),
            markeredgecolor=color,
            markeredgewidth=0.8,
            linewidth=1.75,
            linestyle=linestyle,
            capsize=1.8,
            label=label,
        )
    axes[2].set_xscale("log", base=2)
    axes[2].set_yscale("log")
    all_calls = sorted(
        {int(float(row["state_preparation_oracle_calls"])) for row in interface_rows}
    )
    axes[2].set(
        xlabel=r"state-preparation calls $Q$",
        ylabel=r"$80\%$ error radius",
        xticks=all_calls,
    )
    axes[2].set_xticklabels([str(value) for value in all_calls])
    axes[2].grid(which="both", axis="both")
    axes[2].set_title("(c) Coherent estimation", loc="left", color=NAVY, fontweight="bold")
    axes[2].legend(loc="upper right", handlelength=1.8)

    figure.subplots_adjust(
        wspace=0.40,
        bottom=0.22,
        top=0.90,
        left=0.058,
        right=0.965,
    )
    output = save_figure(figure, "pipeline_value_ablation")
    plt.close(figure)
    return output


def render_ablation() -> Path:
    """Render the matched ablation from committed task-level tables."""
    return plot_ablation(
        read_csv(ABLATION_FEATURES_CSV),
        read_csv(ABLATION_GEOMETRY_CSV),
        read_csv(ABLATION_COHERENCE_CSV),
    )
