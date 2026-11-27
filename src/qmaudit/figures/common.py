from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

QMA_INK = "#16324F"
QMA_ACCENT = "#008E84"
QMA_LIGHT = "#E5F5F4"
QMA_MUTED = "#D7DEE3"
QMA_NA = "#EEF2F4"


def apply_qma_style() -> None:
    plt.rcParams.update(
        {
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
        }
    )


def save_pdf(fig: plt.Figure, path: Path) -> None:
    """Atomically write a deterministic vector PDF without volatile timestamps."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("w+b") as handle:
            fig.savefig(
                handle,
                format="pdf",
                metadata={
                    "Creator": "qmaudit",
                    "Producer": "qmaudit",
                    "CreationDate": None,
                    "ModDate": None,
                },
            )
            handle.flush()
            handle.seek(0)
            if not handle.read(8).startswith(b"%PDF-"):
                raise RuntimeError(f"Figure writer did not produce a PDF: {temporary}")
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                raise RuntimeError(f"Figure writer produced an empty PDF: {temporary}")
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


EVIDENCE_STYLES: dict[str, dict[str, object]] = {
    "exact": {
        "marker_id": "exact_filled_diamond",
        "marker": "D",
        "s": 40,
        "facecolor": QMA_INK,
        "edgecolor": QMA_INK,
        "linewidth": 0.6,
    },
    "stylized_estimate": {
        "marker_id": "proxy_open_diamond",
        "marker": "D",
        "s": 42,
        "facecolor": "white",
        "edgecolor": QMA_ACCENT,
        "linewidth": 1.2,
    },
    "empirical_estimate": {
        "marker_id": "empirical_open_triangle",
        "marker": "^",
        "s": 48,
        "facecolor": "white",
        "edgecolor": QMA_ACCENT,
        "linewidth": 1.2,
    },
    "upper_bound": {
        "marker_id": "upper_bound_left_triangle",
        "marker": "<",
        "s": 52,
        "facecolor": QMA_ACCENT,
        "edgecolor": QMA_INK,
        "linewidth": 0.5,
    },
    "lower_bound": {
        "marker_id": "lower_bound_right_triangle",
        "marker": ">",
        "s": 52,
        "facecolor": QMA_ACCENT,
        "edgecolor": QMA_INK,
        "linewidth": 0.5,
    },
    "undefined": {
        "marker_id": "undefined_no_numeric_marker",
        "marker": None,
    },
    "indeterminate": {
        "marker_id": "indeterminate_no_numeric_marker",
        "marker": None,
    },
}

NATIVE_REFERENCE_STYLE: dict[str, object] = {
    "marker_id": "native_open_circle",
    "marker": "o",
    "s": 37,
    "facecolor": "white",
    "edgecolor": QMA_INK,
    "linewidth": 0.9,
}
