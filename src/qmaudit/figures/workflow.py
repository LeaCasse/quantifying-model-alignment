from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from ..project import ProjectPaths
from .common import QMA_ACCENT, QMA_INK, QMA_LIGHT, QMA_MUTED, QMA_NA, apply_qma_style, save_pdf


def _box(
    axis,
    x,
    y,
    width,
    height,
    text,
    *,
    face=QMA_LIGHT,
    edge=QMA_ACCENT,
    fontsize=8.5,
    weight="normal",
):
    axis.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.012,rounding_size=0.018",
            facecolor=face,
            edgecolor=edge,
            linewidth=1.1,
        )
    )
    axis.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=weight,
    )


def _arrow(axis, start, end, *, color=QMA_INK, style="-"):
    axis.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=10,
            linewidth=1.05,
            linestyle=style,
            color=color,
            shrinkA=2,
            shrinkB=2,
        )
    )


def render_workflow_figure(project: ProjectPaths, destination: Path | None = None) -> None:
    """Render a compact operational and mathematical map of the study."""
    apply_qma_style()
    figure, axis = plt.subplots(figsize=(11.4, 4.65))
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")

    xs = (0.025, 0.222, 0.419, 0.616, 0.813)
    widths = (0.145, 0.145, 0.145, 0.145, 0.16)
    titles = ("Claim", "Discover", "Certify", "Repair", "Conclude")
    texts = (
        r"$(\mathcal{M}_Q,\Pi,C)$" + "\n" + "task and scope",
        r"$\mathcal{R}_C\to\{\mathcal{M}_C^i\}$" + "\n" + "broad family search",
        r"$\mathrm{Cert}_i$" + "\n" + "admit or reject",
        r"$\mathcal{M}^{(0)}\rightarrow\widetilde{\mathcal{M}}$"
        + "\n"
        + "cost and error transport",
        r"$(L_\Pi,U_\Pi,p,\tau)$" + "\n" + r"$\widehat{\mathrm{RAA}}_\Pi$ and scope",
    )
    for i, (x, width, title, text) in enumerate(zip(xs, widths, titles, texts, strict=True)):
        axis.text(
            x + width / 2,
            0.915,
            f"{i + 1}  {title}",
            ha="center",
            va="center",
            fontsize=10.3,
            fontweight="bold",
        )
        _box(axis, x, 0.65, width, 0.20, text, fontsize=8.3)
        if i < 4:
            _arrow(axis, (x + width, 0.75), (xs[i + 1], 0.75), color=QMA_ACCENT)

    axis.plot([0.02, 0.98], [0.57, 0.57], color=QMA_MUTED, linewidth=0.9, linestyle=(0, (2, 3)))
    axis.text(0.02, 0.535, "What changes the comparison?", fontsize=9.8, fontweight="bold")

    case_boxes = (
        (
            0.04,
            0.31,
            0.27,
            0.15,
            "Construction / oracle\nGrover: build and amortisation",
            QMA_NA,
            QMA_MUTED,
        ),
        (
            0.365,
            0.31,
            0.27,
            0.15,
            "Output / utility\nHHL outputs and QRU control",
            QMA_LIGHT,
            QMA_ACCENT,
        ),
        (
            0.69,
            0.31,
            0.27,
            0.15,
            "Access / resources\nRecommendation: shared access",
            QMA_NA,
            QMA_MUTED,
        ),
    )
    for x, y, width, height, text, face, edge in case_boxes:
        _box(axis, x, y, width, height, text, face=face, edge=edge, fontsize=8.5)

    axis.text(
        0.365,
        0.235,
        "Example of a coherent output",
        fontsize=7.5,
        fontweight="bold",
        color=QMA_ACCENT,
    )
    _box(
        axis,
        0.365,
        0.09,
        0.145,
        0.105,
        "score needed\ninside a circuit",
        face=QMA_NA,
        edge=QMA_MUTED,
        fontsize=7.7,
    )
    _arrow(axis, (0.51, 0.142), (0.54, 0.142), color=QMA_ACCENT)
    _box(
        axis,
        0.54,
        0.09,
        0.18,
        0.105,
        "signed coherent register\n+ uncomputation",
        face=QMA_LIGHT,
        edge=QMA_ACCENT,
        fontsize=7.7,
    )
    _arrow(axis, (0.72, 0.142), (0.75, 0.142), color=QMA_ACCENT)
    _box(
        axis,
        0.75,
        0.09,
        0.18,
        0.105,
        "coherent control\nof a later gate",
        face=QMA_LIGHT,
        edge=QMA_ACCENT,
        fontsize=7.7,
    )

    figure.subplots_adjust(left=0.012, right=0.988, top=0.985, bottom=0.025)
    save_pdf(figure, destination or project.figures / "audit_and_interface_repair.pdf")
    plt.close(figure)
