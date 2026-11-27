from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from ..runtime import DIAGNOSTIC_FIGURES

NAVY = "#16324F"
TEAL = "#0A7D78"
TEAL_LIGHT = "#BFDAD8"
MUTED = "#7D8A97"
NAVY_PALE = "#E9EEF3"
TEAL_PALE = "#E7F1F0"
GRID = "#DDE6ED"
INK = "#17212B"
TIME_CMAP = LinearSegmentedColormap.from_list("qru_time", [TEAL_LIGHT, TEAL, NAVY])


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.2,
            "axes.labelsize": 8.7,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "axes.linewidth": 0.8,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.labelsize": 7.7,
            "ytick.labelsize": 7.7,
            "legend.fontsize": 7.3,
            "legend.frameon": False,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "grid.alpha": 0.82,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.pad_inches": 0.025,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_figure(figure, stem: str) -> Path:
    DIAGNOSTIC_FIGURES.mkdir(parents=True, exist_ok=True)
    output = DIAGNOSTIC_FIGURES / f"{stem}.pdf"
    figure.savefig(
        output,
        bbox_inches="tight",
        pad_inches=0.025,
        metadata={
            "Creator": "auditable-coherent-quantum-interfaces",
            "Producer": "auditable-coherent-quantum-interfaces",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    return output
