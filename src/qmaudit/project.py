from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

PAPER_FIGURES = (
    "audit_and_interface_repair.pdf",
    "qru_coherent_signed_interface.pdf",
    "qru_alignment_evidence.pdf",
    "grover_finite_vs_asymptotic.pdf",
    "cross_case_audit.pdf",
    "publication_evidence.pdf",
    "publication_grover.pdf",
    "publication_channel.pdf",
    "publication_pricing.pdf",
    "publication_matched_pricing.pdf",
)
PAPER_TABLES = (
    "core_symbol_table.tex",
    "baseline_search_summary.tex",
    "output_interface_audit.tex",
    "claim_evidence_ledger.tex",
)
PAPER_MACROS = ("scientific_values.tex",)
CASE_NAMES = ("grover", "hhl", "recommendation", "qru")


@dataclass(frozen=True)
class ProjectPaths:
    """Canonical repository paths shared by every build stage."""

    root: Path
    configs: Path
    schemas: Path
    outputs: Path
    cases: Path
    audit: Path
    registry: Path
    reports: Path
    manifests: Path
    release: Path
    dashboard: Path
    paper: Path
    figures: Path
    tables: Path
    generated: Path

    @classmethod
    def from_root(cls, root: str | Path) -> ProjectPaths:
        root = Path(root).resolve()
        outputs = root / "outputs"
        paper = root / "paper"
        return cls(
            root=root,
            configs=root / "configs",
            schemas=root / "schemas" / "v1",
            outputs=outputs,
            cases=outputs / "cases",
            audit=outputs / "audit",
            registry=outputs / "registry",
            reports=outputs / "reports",
            manifests=outputs / "manifests",
            release=outputs / "release",
            dashboard=outputs / "dashboard",
            paper=paper,
            figures=paper / "figures",
            tables=paper / "tables",
            generated=paper / "generated",
        )

    def case(self, name: str) -> Path:
        if name not in CASE_NAMES:
            raise ValueError(f"Unknown case output directory: {name}")
        return self.cases / name

    def prepare(self) -> None:
        """Reset every reproducible artifact before a build."""
        generated_paths = (
            self.outputs,
            self.figures,
            self.tables,
            self.generated,
            self.root / "figures",
            self.root / "tables",
            self.root / "generated",
        )
        for path in generated_paths:
            shutil.rmtree(path, ignore_errors=True)
        for path in (
            *(self.case(name) for name in CASE_NAMES),
            self.audit,
            self.registry,
            self.reports,
            self.manifests,
            self.release,
            self.dashboard,
            self.figures,
            self.tables,
            self.generated,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def paper_artifacts(self) -> list[Path]:
        return [
            *(self.figures / name for name in PAPER_FIGURES),
            *(self.tables / name for name in PAPER_TABLES),
            *(self.generated / name for name in PAPER_MACROS),
        ]
