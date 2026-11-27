from __future__ import annotations

import json

from .baselines import build_baseline_registry
from .conditional_sensitivity import attach_conditional_sensitivity
from .configuration import ConfigRegistry
from .cost_registry import build_default_cost_registry
from .enums import ResourceType
from .io import write_json
from .project import ProjectPaths
from .resource_accounting import attach_resource_accounting
from .resources import ScalarizationPolicy, build_resource_model_registry
from .scientific import ScientificSummary, hash_sources
from .semantic_guards import validate_scientific_summary
from .serialization import scientific_summary_from_dict
from .studies import (
    build_grover_study,
    build_hhl_study,
    build_qru_study,
    build_recommendation_study,
)
from .summary_schema import validate_scientific_summary_document

SCIENTIFIC_SCHEMA_VERSION = "2.2.0"


def build_scientific_summary(
    project: ProjectPaths,
    configs: ConfigRegistry,
) -> ScientificSummary:
    """Build the canonical claims and all derived case-view payloads in memory."""
    registry = build_default_cost_registry()
    baseline_registry = build_baseline_registry(configs)
    resource_registry = build_resource_model_registry(configs)
    resource_registry.validate_cost_models(registry.registered_ids)
    scalarization = ScalarizationPolicy.single_resource(
        ResourceType.ABSTRACT_COST,
        policy_id="declared_normalized_cost_unit",
    )
    studies = (
        build_grover_study(project, configs, registry, baseline_registry, scalarization),
        build_hhl_study(project, configs, registry, baseline_registry, scalarization),
        build_recommendation_study(project, configs, registry, baseline_registry, scalarization),
        build_qru_study(project, configs, registry, baseline_registry, scalarization),
    )
    claims = tuple(
        attach_resource_accounting(
            attach_conditional_sensitivity(claim, registry), resource_registry
        )
        for claim in sorted(
            (claim for study in studies for claim in study.claims),
            key=lambda claim: claim.claim_id,
        )
    )
    views = {relative: rows for study in studies for relative, rows in study.views.items()}
    summary = ScientificSummary(
        schema_version=SCIENTIFIC_SCHEMA_VERSION,
        claims=claims,
        repository_hashes=hash_sources(
            project.root,
            (
                "pyproject.toml",
                "configs/grover.json",
                "configs/hhl.json",
                "configs/recommendation.json",
                "configs/qru.json",
                "configs/baselines.json",
                "configs/resource_models.json",
            ),
        ),
        generated_from=(
            "validated configurations",
            "executed AlignmentResult traces",
            "CostRegistry evaluations",
            "proof propagation rules",
        ),
        view_payloads=views,
        metadata={
            "semantic_authority": "scientific_summary.json",
            "views_are_non_semantic_projections": True,
            "resource_policy": scalarization.to_dict(),
            "baseline_registry": baseline_registry.to_dict(),
            "resource_model_registry": resource_registry.to_dict(),
        },
    )
    validate_scientific_summary(summary)
    return summary


def write_scientific_summary(project: ProjectPaths, summary: ScientificSummary) -> None:
    """Persist and independently validate the canonical scientific document."""
    payload = summary.to_dict()
    validate_scientific_summary_document(project, payload)
    write_json(project.release / "scientific_summary.json", payload)


def load_scientific_summary(project: ProjectPaths) -> ScientificSummary:
    """Reload the canonical JSON before any publication projection is generated."""
    payload = json.loads((project.release / "scientific_summary.json").read_text(encoding="utf-8"))
    validate_scientific_summary_document(project, payload)
    summary = scientific_summary_from_dict(payload)
    validate_scientific_summary(summary)
    return summary
