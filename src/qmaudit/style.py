from __future__ import annotations

QMA_INK = "#1F2933"
QMA_ACCENT = "#0F8B8D"
QMA_LIGHT = "#EAF7F7"
QMA_MUTED = "#D7DEE3"
QMA_NA = "#EEF2F4"


def apply_qma_style() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif",
        "axes.edgecolor": QMA_INK,
        "axes.labelcolor": QMA_INK,
        "xtick.color": QMA_INK,
        "ytick.color": QMA_INK,
        "text.color": QMA_INK,
        "axes.titlecolor": QMA_INK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
    })
