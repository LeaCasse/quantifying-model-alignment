from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.patches import FancyBboxPatch

from ...encoding import encode_signed
from .style import (
    GRID,
    INK,
    MUTED,
    NAVY,
    NAVY_PALE,
    TEAL,
    TEAL_PALE,
    apply_style,
    plt,
    save_figure,
)


def _rounded_box(
    axis,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    edge: str,
    face: str,
    title: str,
    formula: str = "",
    title_size: float = 8.7,
    formula_size: float = 9.2,
) -> None:
    axis.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.012,rounding_size=0.018",
            linewidth=1.15,
            edgecolor=edge,
            facecolor=face,
            zorder=2,
        )
    )
    axis.text(
        x + width / 2,
        y + 0.64 * height,
        title,
        ha="center",
        va="center",
        color=INK,
        fontsize=title_size,
        fontweight="semibold",
        zorder=3,
    )
    if formula:
        axis.text(
            x + width / 2,
            y + 0.34 * height,
            formula,
            ha="center",
            va="center",
            color=INK,
            fontsize=formula_size,
            zorder=3,
        )


def _anf_coefficients(values: list[int]) -> np.ndarray:
    coefficients = np.asarray(values, dtype=np.uint8).copy()
    width = int(np.log2(coefficients.size))
    for bit in range(width):
        stride = 1 << bit
        for mask in range(coefficients.size):
            if mask & stride:
                coefficients[mask] ^= coefficients[mask ^ stride]
    return coefficients.astype(int)


def _decoder_terms(phase_bits: int = 4, magnitude_bits: int = 3) -> tuple[tuple[int, ...], ...]:
    tables = [[] for _ in range(magnitude_bits + 1)]
    for index in range(2**phase_bits):
        signed_value = float(-np.cos(2.0 * np.pi * index / (2**phase_bits)))
        sign, word = encode_signed(signed_value, magnitude_bits)
        for table, bit in zip(tables, (sign, *word), strict=True):
            table.append(int(bit))
    return tuple(
        tuple(mask for mask, coefficient in enumerate(_anf_coefficients(table)) if coefficient)
        for table in tables
    )


def _wire(axis, y: float, *, x0: float = 0.075, x1: float = 0.985, color: str = INK) -> None:
    axis.plot([x0, x1], [y, y], color=color, linewidth=0.95, solid_capstyle="round", zorder=1)


def _target(axis, x: float, y: float, color: str) -> None:
    axis.scatter([x], [y], s=39, facecolor="white", edgecolor=color, linewidth=1.0, zorder=5)
    axis.plot([x - 0.006, x + 0.006], [y, y], color=color, linewidth=0.9, zorder=6)
    axis.plot([x, x], [y - 0.010, y + 0.010], color=color, linewidth=0.9, zorder=6)


def _control(axis, x: float, y: float, color: str) -> None:
    axis.scatter([x], [y], s=13, facecolor=color, edgecolor=color, linewidth=0.5, zorder=5)


def plot_coherent_signed_interface() -> Path:
    """Render the circuit-level coherent interface and exact ANF decoder."""
    apply_style()
    figure = plt.figure(figsize=(12.8, 6.25))
    top = figure.add_axes([0.025, 0.59, 0.95, 0.37])
    bottom = figure.add_axes([0.025, 0.055, 0.95, 0.48])
    for axis in (top, bottom):
        axis.set_axis_off()
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, 1.0)

    # Panel (a): coherent transport.
    top.text(
        0.0,
        0.98,
        r"(a) Coherent signed interface",
        color=NAVY,
        fontsize=12.2,
        fontweight="bold",
        va="top",
    )
    y_phase, y_system, y_signed, y_target = 0.80, 0.61, 0.42, 0.23
    labels = (
        (y_phase, r"$|0\rangle_{\phi}^{\otimes m_\phi}$"),
        (y_system, r"$|0\rangle_q$"),
        (y_signed, r"$|0\rangle_s^{\otimes(m_s+1)}$"),
        (y_target, r"$|\chi\rangle_{ij}$"),
    )
    for y, label in labels:
        top.text(0.047, y, label, ha="right", va="center", color=INK, fontsize=10.2)
        _wire(top, y)

    _rounded_box(
        top,
        0.095,
        0.545,
        0.085,
        0.13,
        edge=TEAL,
        face=TEAL_PALE,
        title="QRU",
        formula=r"$U_\theta(x)$",
    )
    _rounded_box(
        top,
        0.205,
        0.545,
        0.095,
        0.13,
        edge=TEAL,
        face=TEAL_PALE,
        title="readout",
        formula=r"$X B_{\mathbf{v}_\star}$",
    )
    top.plot([0.095, 0.300], [0.700, 0.700], color=TEAL, linewidth=0.9)
    top.plot([0.095, 0.095], [0.685, 0.700], color=TEAL, linewidth=0.9)
    top.plot([0.300, 0.300], [0.685, 0.700], color=TEAL, linewidth=0.9)
    top.text(
        0.198,
        0.715,
        r"$A_{\mathbf{v}_\star}(x)$",
        ha="center",
        va="bottom",
        color=TEAL,
        fontsize=9.0,
    )

    _rounded_box(
        top,
        0.345,
        0.515,
        0.145,
        0.36,
        edge=NAVY,
        face=NAVY_PALE,
        title="sine-tapered QAE",
        formula=r"$|w^{\sin}\rangle,\;Q^{2^j},\;F_N^\dagger$",
        title_size=8.7,
        formula_size=8.6,
    )
    top.text(
        0.3975,
        0.49,
        "one clean taper ancilla, restored",
        ha="center",
        va="top",
        color=MUTED,
        fontsize=6.8,
    )

    _rounded_box(
        top,
        0.495,
        0.385,
        0.100,
        0.49,
        edge=NAVY,
        face=NAVY_PALE,
        title="decoder",
        formula=r"$D_f$",
    )
    _rounded_box(
        top,
        0.625,
        0.18,
        0.165,
        0.31,
        edge=TEAL,
        face=TEAL_PALE,
        title="signed control",
        formula=r"$e^{-i\gamma\widehat{s}Z_iZ_j}$",
        formula_size=10.2,
    )
    _rounded_box(
        top,
        0.815,
        0.385,
        0.095,
        0.49,
        edge=NAVY,
        face=NAVY_PALE,
        title="decoder uncompute",
        formula=r"$D_f$",
    )

    top.text(
        0.928,
        0.705,
        r"$\phi,q$ retained",
        ha="left",
        va="center",
        color=NAVY,
        fontsize=7.8,
    )
    top.text(
        0.928,
        y_signed - 0.038,
        r"$|0\rangle_s$ restored",
        ha="left",
        va="center",
        color=NAVY,
        fontsize=7.8,
    )
    top.plot([0.31, 0.91], [0.085, 0.085], color=NAVY, linewidth=0.9)
    top.plot([0.31, 0.31], [0.085, 0.115], color=NAVY, linewidth=0.9)
    top.plot([0.91, 0.91], [0.085, 0.115], color=NAVY, linewidth=0.9)
    top.text(
        0.61,
        0.045,
        "no intermediate measurement",
        ha="center",
        va="center",
        color=NAVY,
        fontsize=8.8,
        fontweight="semibold",
    )

    # Panel (b): exact decoder generated from the repository encoding map.
    bottom.text(
        0.0,
        0.99,
        r"(b) Exact ANF decoder, $(m_\phi,m_s)=(4,3)$",
        color=NAVY,
        fontsize=11.5,
        fontweight="bold",
        va="top",
    )
    bottom.text(
        0.995,
        0.99,
        r"$f_j(y)=\bigoplus_{M\in\mathcal{A}_j}\prod_{k\in M}y_k$",
        color=INK,
        fontsize=10.0,
        ha="right",
        va="top",
    )

    phase_y = [0.76, 0.66, 0.56, 0.46]
    target_y = [0.31, 0.21, 0.11, 0.01]
    phase_labels = [r"$y_0$", r"$y_1$", r"$y_2$", r"$y_3$"]
    target_labels = [r"$\sigma$", r"$r_1$", r"$r_2$", r"$r_3$"]
    bottom.axhspan(0.40, 0.82, color=NAVY_PALE, alpha=0.55, zorder=0)
    bottom.axhspan(-0.03, 0.38, color=TEAL_PALE, alpha=0.45, zorder=0)
    bottom.plot([0.0, 1.0], [0.395, 0.395], color=GRID, linewidth=1.0)
    for y, label in zip(phase_y, phase_labels, strict=True):
        bottom.text(0.034, y, label, ha="right", va="center", color=INK, fontsize=9.7)
        _wire(bottom, y, x0=0.045, x1=0.99)
    for y, label in zip(target_y, target_labels, strict=True):
        bottom.text(0.034, y, label, ha="right", va="center", color=INK, fontsize=9.7)
        _wire(bottom, y, x0=0.045, x1=0.99)

    terms = _decoder_terms()
    colors = (NAVY, TEAL, "#3F78A8", MUTED)
    group_bounds = ((0.06, 0.31), (0.34, 0.52), (0.55, 0.79), (0.82, 0.985))
    group_names = (r"$\sigma$", r"$r_1$", r"$r_2$", r"$r_3$")
    for group_index, (masks, color, bounds, name) in enumerate(
        zip(terms, colors, group_bounds, group_names, strict=True)
    ):
        x0, x1 = bounds
        xs = np.linspace(x0 + 0.012, x1 - 0.012, len(masks))
        target = target_y[group_index]
        for x, mask in zip(xs, masks, strict=True):
            controls = [bit for bit in range(4) if mask & (1 << bit)]
            if controls:
                selected = [phase_y[bit] for bit in controls]
                bottom.plot(
                    [x, x],
                    [min([*selected, target]), max([*selected, target])],
                    color=color,
                    linewidth=0.85,
                    zorder=3,
                )
                for control_y in selected:
                    _control(bottom, x, control_y, color)
            _target(bottom, x, target, color)
        if group_index:
            bottom.plot(
                [x0 - 0.015, x0 - 0.015],
                [-0.025, 0.83],
                color=GRID,
                linewidth=0.8,
                linestyle="--",
            )
        bottom.plot(
            [x0 + 0.006, x1 - 0.006],
            [-0.045, -0.045],
            color=color,
            linewidth=1.0,
            clip_on=False,
        )
        bottom.plot(
            [x0 + 0.006, x0 + 0.006],
            [-0.045, -0.025],
            color=color,
            linewidth=1.0,
            clip_on=False,
        )
        bottom.plot(
            [x1 - 0.006, x1 - 0.006],
            [-0.045, -0.025],
            color=color,
            linewidth=1.0,
            clip_on=False,
        )
        bottom.text(
            (x0 + x1) / 2,
            -0.085,
            f"{name}  ({len(masks)} terms)",
            ha="center",
            va="top",
            color=color,
            fontsize=8.2,
            clip_on=False,
        )

    output = save_figure(figure, "coherent_signed_interface")
    plt.close(figure)
    return output
