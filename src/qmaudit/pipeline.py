from __future__ import annotations

from pathlib import Path

from .causality import build_causality_signatures, write_consumption_report
from .configuration import ConfigRegistry
from .dashboard import build_dashboard
from .figures import (
    render_cross_case_figure,
    render_dimension_activity_matrix,
    render_grover_figure,
    render_qru_evidence_figure,
    render_qru_interface_figure,
    render_workflow_figure,
)
from .figures.publication import render_publication_figures
from .manifest import build_run_manifest, write_run_manifest
from .manuscript import generate_claim_provenance, generate_scientific_macros
from .project import ProjectPaths
from .projections import verify_projection_roundtrip, write_scientific_views
from .summary import (
    build_scientific_summary,
    load_scientific_summary,
    write_scientific_summary,
)
from .symbols import generate_symbol_table
from .verification import (
    audit_generated_inventory,
    build_publication_map,
    generate_citation_audit,
    generate_figure_trace,
)


def build_project(root: str | Path) -> ProjectPaths:
    """Regenerate validated scientific and publication-support artifacts."""
    project = ProjectPaths.from_root(root)
    project.prepare()
    configs = ConfigRegistry(project.root)
    release_cfg = configs.get("release.json", consumer="build_project")
    if release_cfg["include_qru_case"] is not True:
        raise RuntimeError("QRU must be enabled in the research release.")
    source_date_epoch = int(release_cfg["source_date_epoch"])

    built_summary = build_scientific_summary(project, configs)
    write_scientific_summary(project, built_summary)
    scientific_summary = load_scientific_summary(project)
    write_scientific_views(project, scientific_summary)
    verify_projection_roundtrip(project, scientific_summary)
    dashboard_manifest = build_dashboard(
        project,
        scientific_summary,
        release_id=release_cfg["release_id"],
        source_date_epoch=source_date_epoch,
    )
    generate_symbol_table(project)

    render_workflow_figure(project)
    render_qru_interface_figure(project)
    render_qru_evidence_figure(project)
    render_grover_figure(project)
    render_cross_case_figure(project)
    render_dimension_activity_matrix(project)
    render_publication_figures(project)

    generate_scientific_macros(project, configs)
    claim_provenance = generate_claim_provenance(project, configs)
    figure_semantics = generate_figure_trace(project)
    citation_audit = generate_citation_audit(project)
    publication_map = build_publication_map(project)
    inventory_audit = audit_generated_inventory(project)

    causality_signatures = build_causality_signatures(project, configs)
    consumption = write_consumption_report(project, configs)
    configs.assert_release_closed()

    generated = sorted(
        [
            path
            for path in project.outputs.rglob("*")
            if path.is_file() and path.parent != project.manifests
        ]
        + project.paper_artifacts()
    )
    release_metadata = configs.raw("configs/release.json")
    manifest = build_run_manifest(
        project.root,
        configs.paths(),
        sorted(project.schemas.glob("*.json")),
        generated,
        paper_artifacts=project.paper_artifacts(),
        source_assets=(
            tuple(sorted((project.root / "experiments/contract_checks/results").glob("*")))
            + tuple(sorted((project.root / "experiments/contract_checks/robertson").glob("*")))
            + tuple(sorted((project.root / "experiments/aligned_evidence/reference").glob("*.csv")))
            + tuple(sorted((project.root / "results").rglob("*.csv")))
            + tuple(sorted((project.root / "results").rglob("*.json")))
            + tuple(
                sorted((project.root / "experiments" / "matched_pricing" / "results").glob("*"))
            )
        ),
        source_files=(
            project.root / "references.bib",
            project.root / "README.md",
            project.root / ".gitignore",
            project.root / "symbols.yml",
            project.root / "pyproject.toml",
            project.root / ".github" / "workflows" / "test.yml",
            *sorted((project.root / "experiments" / "coherent_score_oracle").glob("*.py")),
            project.root / "experiments" / "coherent_score_oracle" / "config.json",
            *sorted((project.root / "experiments" / "coherent_score_oracle" / "results").glob("*")),
            *sorted((project.root / "experiments" / "aligned_evidence").glob("*.py")),
            *sorted((project.root / "experiments" / "aligned_evidence" / "results").glob("*.csv")),
            *sorted((project.root / "experiments" / "matched_pricing").glob("*.py")),
            project.root / "experiments" / "matched_pricing" / "contract.json",
            project.root
            / "experiments"
            / "aligned_evidence"
            / "results"
            / "workload_crossover.json",
            *sorted((project.root / "experiments/contract_checks").glob("*.py")),
            project.root / "scripts" / "run_all.py",
            *sorted((project.root / "src" / "qmaudit").rglob("*.py")),
            *sorted((project.root / "src" / "qru_registerization").rglob("*.py")),
            *sorted(
                path
                for path in (project.root / "src" / "qmaudit" / "dashboard").rglob("*")
                if path.is_file() and path.suffix in {".html", ".css", ".js"}
            ),
            *sorted((project.root / "tests").rglob("*.py")),
        ),
        release_metadata=release_metadata,
        config_consumption=consumption,
        causality_signatures=causality_signatures,
        claim_provenance=claim_provenance,
        publication_map=publication_map,
        citation_audit=citation_audit,
        inventory_audit=inventory_audit,
        figure_semantics=figure_semantics,
        dashboard=dashboard_manifest,
    )
    write_run_manifest(project.manifests / "run_manifest.json", manifest)
    return project


def release_project(root: str | Path) -> ProjectPaths:
    """Rebuild the research results and their audit records."""
    return build_project(root)
