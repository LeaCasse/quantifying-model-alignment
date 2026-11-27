from __future__ import annotations

from pathlib import Path

from .ablation import plot_ablation, render_ablation
from .circuit import plot_coherent_signed_interface
from .diagnostics import plot_geometry_register_validation, render_geometry_validation
from .overview import plot_registerization_overview
from .representative import plot_representative_readout_geometry
from .style import DIAGNOSTIC_FIGURES

__all__ = [
    "plot_ablation",
    "plot_coherent_signed_interface",
    "plot_geometry_register_validation",
    "plot_registerization_overview",
    "plot_representative_readout_geometry",
    "prune_figures",
    "render_ablation",
    "render_all",
    "render_geometry_validation",
]


DIAGNOSTIC_FIGURE_NAMES = {
    "registerization_overview.pdf",
    "geometry_register_validation.pdf",
    "pipeline_value_ablation.pdf",
    "coherent_signed_interface.pdf",
    "representative_readout_geometry.pdf",
}


def prune_figures() -> None:
    """Remove stale generated PDFs outside the diagnostic figure set."""
    if not DIAGNOSTIC_FIGURES.is_dir():
        return
    for path in DIAGNOSTIC_FIGURES.glob("*.pdf"):
        if path.name not in DIAGNOSTIC_FIGURE_NAMES:
            path.unlink()


def render_all() -> tuple[Path, Path, Path, Path, Path]:
    """Render the five diagnostic figures."""
    prune_figures()
    return (
        plot_registerization_overview(),
        plot_coherent_signed_interface(),
        plot_representative_readout_geometry(),
        render_geometry_validation(),
        render_ablation(),
    )
