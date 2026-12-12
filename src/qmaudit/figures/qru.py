from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..io import read_csv
from ..project import ProjectPaths
from .common import (
    QMA_ACCENT,
    QMA_INK,
    QMA_MUTED,
    apply_qma_style,
    save_pdf,
)


def render_qru_interface_figure(project: ProjectPaths, destination: Path | None = None) -> None:
    """Regenerate the exact coherent-interface circuit from the integrated QRU package."""
    from qru_registerization.experiments.figures.circuit import (
        plot_coherent_signed_interface,
    )

    source = plot_coherent_signed_interface()
    target = destination or project.figures / "qru_coherent_signed_interface.pdf"
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() != target.resolve():
        source.replace(target)


def _numeric_rows(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for row in read_csv(path):
        converted: dict[str, object] = {}
        for key, value in row.items():
            try:
                converted[key] = float(value)
            except (TypeError, ValueError):
                converted[key] = value
        rows.append(converted)
    return rows


def _style_axis(axis: plt.Axes) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(True, alpha=0.28, linewidth=0.55)


def _feature_panel(axis: plt.Axes, rows: list[dict[str, object]]) -> None:
    uploads = np.asarray([float(row["uploads"]) for row in rows])
    rmse = np.asarray([float(row["test_rmse_mean"]) for row in rows])
    fidelity = np.asarray([float(row["high_frequency_fidelity_mean"]) for row in rows])
    axis.plot(uploads, rmse, marker="o", linewidth=1.7, label="test RMSE")
    axis.set_yscale("log")
    axis.set_xlabel("Re-upload depth")
    axis.set_ylabel("Test RMSE")
    axis.set_xticks(uploads)
    _style_axis(axis)
    twin = axis.twinx()
    twin.plot(uploads, fidelity, marker="D", linestyle="--", linewidth=1.3, color=QMA_ACCENT)
    twin.set_ylim(-0.04, 1.04)
    twin.set_ylabel("High-frequency fidelity", color=QMA_ACCENT)
    twin.tick_params(axis="y", colors=QMA_ACCENT)
    twin.spines["top"].set_visible(False)
    axis.set_title("(a) Repeated encoding", loc="left", fontsize=10, fontweight="bold", pad=6)
    axis.text(
        0.045,
        0.58,
        "Fixed number of\ntrainable parameters",
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=8,
    )


def _geometry_panel(axis: plt.Axes, rows: list[dict[str, object]]) -> None:
    grouped: dict[tuple[str, float], list[float]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["method"]), float(row["gauge_amplitude"]))].append(
            float(row["axis_drift_deg"])
        )
    quotient_methods = ("state_quotient", "quaternion_quotient")
    amplitudes = sorted({amp for candidate, amp in grouped if candidate in quotient_methods})
    quotient_medians = [
        float(
            np.median([*grouped[("state_quotient", amp)], *grouped[("quaternion_quotient", amp)]])
        )
        for amp in amplitudes
    ]
    axis.plot(
        amplitudes,
        quotient_medians,
        marker="D",
        linewidth=1.55,
        label="state = quaternion quotient",
    )
    raw_amplitudes = sorted(
        {amp for candidate, amp in grouped if candidate == "raw_quaternion_lift"}
    )
    raw_medians = [np.median(grouped[("raw_quaternion_lift", amp)]) for amp in raw_amplitudes]
    axis.plot(
        raw_amplitudes,
        raw_medians,
        marker="s",
        linewidth=1.45,
        label="raw quaternion lift",
    )
    axis.set_xlabel("Injected gauge amplitude")
    axis.set_ylabel("Median axis drift (deg)")
    axis.set_yscale("symlog", linthresh=0.05)
    axis.legend(frameon=False, fontsize=7.6, loc="center left")
    _style_axis(axis)
    axis.set_title("(b) Readout stability", loc="left", fontsize=10, fontweight="bold", pad=6)
    axis.text(
        0.98,
        0.08,
        "quotient coordinates remove\nphysically irrelevant phase",
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.2,
        color=QMA_ACCENT,
    )


def _register_panel(axis: plt.Axes, rows: list[dict[str, object]]) -> None:
    grouped: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        bits = int(float(row["phase_bits"]))
        for key in ("state_axis_rmse", "register_internal_abs_error", "coherent_infidelity"):
            grouped[bits][key].append(float(row[key]))
    bits = np.asarray(sorted(grouped), dtype=float)
    for key, label, marker in (
        ("state_axis_rmse", "axis estimation", "o"),
        ("register_internal_abs_error", "register discretisation", "s"),
        ("coherent_infidelity", "combined downstream", "D"),
    ):
        values = [float(np.mean(grouped[int(item)][key])) for item in bits]
        axis.plot(bits, values, marker=marker, linewidth=1.4, label=label)
    axis.set_yscale("log")
    axis.set_xlabel("Phase-estimation bits")
    axis.set_ylabel("Mean error")
    axis.set_xticks(bits)
    axis.legend(frameon=False, fontsize=7.6, loc="lower left")
    _style_axis(axis)
    axis.set_title("(c) Sources of error", loc="left", fontsize=10, fontweight="bold", pad=6)
    axis.text(
        0.98,
        0.74,
        "Axis error persists\nas register error falls",
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.2,
    )


def _precision_panel(
    axis: plt.Axes,
    rows: list[dict[str, object]],
    methods: list[dict[str, object]],
) -> None:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in methods:
        grouped[str(row["method"])].append(row)
    labels = {
        "coherent_qae_sine": "coherent QAE (sine)",
        "coherent_qae_tophat": "coherent control",
        "measured_sampling": "measure + estimate",
    }
    markers = {"coherent_qae_sine": "o", "coherent_qae_tophat": "s", "measured_sampling": "D"}
    for method in ("coherent_qae_sine", "coherent_qae_tophat", "measured_sampling"):
        values = sorted(
            grouped[method], key=lambda item: float(item["state_preparation_oracle_calls"])
        )
        axis.scatter(
            [float(item["state_preparation_oracle_calls"]) for item in values],
            [float(item["mean_reduced_downstream_infidelity"]) for item in values],
            marker=markers[method],
            s=25,
            label=labels[method],
        )
    target_row = min(rows, key=lambda item: abs(float(item["target_error"]) - 0.005))
    errors = np.asarray([float(row["target_error"]) for row in rows])
    coherent_calls = np.asarray([float(row["coherent_calls"]) for row in rows])
    measured_calls = np.asarray([float(row["measured_reprepare_calls"]) for row in rows])
    axis.plot(coherent_calls, errors, linewidth=1.4, color=QMA_INK)
    axis.plot(measured_calls, errors, linewidth=1.4, linestyle="--", color=QMA_ACCENT)
    axis.axhline(float(target_row["target_error"]), color=QMA_MUTED, linewidth=0.9, linestyle=":")
    axis.annotate(
        rf"$\epsilon={float(target_row['target_error']):.3f}$: "
        rf"{float(target_row['coherent_calls']):.0f} vs {float(target_row['measured_reprepare_calls']):.0f} calls",
        xy=(float(target_row["coherent_calls"]), float(target_row["target_error"])),
        xytext=(0.98, 0.89),
        textcoords="axes fraction",
        ha="right",
        va="top",
        fontsize=7.2,
        arrowprops={"arrowstyle": "->", "linewidth": 0.7, "color": QMA_INK},
    )
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("State-preparation calls")
    axis.set_ylabel("Reduced downstream infidelity")
    axis.legend(frameon=False, fontsize=7.6, loc="lower left")
    _style_axis(axis)
    axis.set_title("(d) Cost at fixed error", loc="left", fontsize=10, fontweight="bold", pad=6)


def render_qru_evidence_figure(project: ProjectPaths, destination: Path | None = None) -> None:
    """Merge capacity, geometry, finite-register, and coherence evidence into one figure."""
    prefix = project.case("qru")
    features = _numeric_rows(prefix / "features.csv")
    geometry = _numeric_rows(prefix / "geometry.csv")
    register = _numeric_rows(prefix / "register.csv")
    precision = _numeric_rows(prefix / "precision_cost.csv")
    methods = _numeric_rows(prefix / "coherence_methods.csv")

    apply_qma_style()
    figure, axes = plt.subplots(2, 2, figsize=(10.8, 7.2))
    _feature_panel(axes[0, 0], features)
    _geometry_panel(axes[0, 1], geometry)
    _register_panel(axes[1, 0], register)
    _precision_panel(axes[1, 1], precision, methods)
    figure.subplots_adjust(left=0.075, right=0.93, bottom=0.09, top=0.96, hspace=0.46, wspace=0.38)
    save_pdf(figure, destination or project.figures / "qru_alignment_evidence.pdf")
    plt.close(figure)
