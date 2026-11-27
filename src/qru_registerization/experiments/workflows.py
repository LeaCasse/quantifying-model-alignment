from __future__ import annotations

from pathlib import Path


def run_geometry(*, recompute: bool = False, workers: int = 1) -> dict[str, object]:
    """Run the gauge stress, teacher/student benchmark, and regularization."""
    from .benchmark import run as run_benchmark
    from .gauge_stress import run as run_gauge_stress
    from .regularization import run as run_regularization

    gauge = run_gauge_stress(recompute=recompute)
    benchmark = run_benchmark(recompute=recompute, workers=workers)
    regularization = run_regularization(recompute=recompute, workers=workers)
    return {
        "gauge_stress": gauge,
        "benchmark": benchmark,
        "regularization": regularization,
    }


def run_resources(*, recompute: bool = False) -> dict[str, object]:
    """Build or reuse the coherent-interface resource profile."""
    from .resources import run

    return run(recompute=recompute)


def _run_register(*, recompute: bool, workers: int) -> dict[str, object]:
    from .register import run

    return run(recompute=recompute, refit_benchmark=False, workers=workers)


def _register_stack(*, recompute: bool, workers: int) -> dict[str, object]:
    return {
        "geometry": run_geometry(recompute=recompute, workers=workers),
        "resources": run_resources(recompute=recompute),
        "register": _run_register(recompute=recompute, workers=workers),
    }


def run_register(*, recompute: bool = False, workers: int = 1) -> dict[str, object]:
    """Run the finite-register experiment and all of its dependencies."""
    results = _register_stack(recompute=recompute, workers=workers)

    from .figures import (
        plot_coherent_signed_interface,
        plot_registerization_overview,
        plot_representative_readout_geometry,
        prune_figures,
        render_geometry_validation,
    )

    prune_figures()
    plot_registerization_overview()
    plot_coherent_signed_interface()
    plot_representative_readout_geometry()
    render_geometry_validation()
    return results


def run_ablation(*, recompute: bool = False, workers: int = 1) -> dict[str, object]:
    """Run the matched re-uploading, quotient, and coherence ablation."""
    from .ablation import run
    from .figures import prune_figures, render_ablation

    prune_figures()
    summary = run(recompute=recompute, workers=workers)
    render_ablation()
    return summary


def run_figures() -> dict[str, Path]:
    """Render diagnostic QRU figures from committed result tables."""
    from .figures import render_all

    overview, circuit, representative, validation, ablation = render_all()
    return {
        "overview": overview,
        "circuit": circuit,
        "representative": representative,
        "validation": validation,
        "ablation": ablation,
    }


def run_all(*, recompute: bool = False, workers: int = 1) -> dict[str, object]:
    """Run each numerical dependency once and render all diagnostic figures."""
    results = _register_stack(recompute=recompute, workers=workers)

    from .ablation import run as run_ablation_experiment

    results["ablation"] = run_ablation_experiment(recompute=recompute, workers=workers)
    results["figures"] = run_figures()
    return results


WORKFLOW_NAMES = ("all", "geometry", "resources", "register", "ablation", "figures")


def run_workflow(
    name: str,
    *,
    recompute: bool = False,
    workers: int = 1,
) -> object:
    """Run one named QRU experiment workflow through the canonical dispatcher."""
    if name not in WORKFLOW_NAMES:
        raise ValueError(f"Unknown QRU workflow: {name}")
    if workers <= 0:
        raise ValueError("workers must be positive")
    if name == "figures":
        if recompute:
            raise ValueError("recompute does not apply to the figures workflow")
        return run_figures()
    if name == "resources":
        return run_resources(recompute=recompute)
    runners = {
        "all": run_all,
        "geometry": run_geometry,
        "register": run_register,
        "ablation": run_ablation,
    }
    return runners[name](recompute=recompute, workers=workers)
