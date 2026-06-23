from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from qmaudit.consolidation import build_global_audit
from qmaudit.config_schema import export_config_causality_report
from qmaudit.io import ensure_output_tree
from qmaudit.manifest import build_run_manifest, write_run_manifest

ROOT = Path(__file__).resolve().parents[1]
PAPER_FIGURES = (
    "survival_audit_plot.png",
    "alignment_fragility_atlas.png",
    "grover_finite_vs_asymptotic.png",
)

PAPER_TABLES = (
    "hhl_output_task_audit.tex",
    "case_study_audit_summary.tex",
    "symbol_table.tex",
)


def run(script: str) -> None:
    subprocess.run([sys.executable, str(ROOT / "scripts" / script)], check=True, cwd=ROOT)


def clean_outputs() -> None:
    output_root = ROOT / "outputs"
    if output_root.exists():
        shutil.rmtree(output_root)


def sync_paper_figures(paths: dict[str, Path]) -> list[Path]:
    figure_root = ROOT / "figures"
    figure_root.mkdir(exist_ok=True)
    for old in figure_root.iterdir():
        if old.is_file():
            old.unlink()

    copied: list[Path] = []
    for name in PAPER_FIGURES:
        source = paths["figures"] / name
        if not source.is_file():
            raise FileNotFoundError(f"Generated paper figure missing: {source}")
        target = figure_root / name
        shutil.copy2(source, target)
        copied.append(target)
    return copied


def sync_paper_tables(paths: dict[str, Path]) -> list[Path]:
    table_root = ROOT / "tables"
    table_root.mkdir(exist_ok=True)
    for old in table_root.iterdir():
        if old.is_file():
            old.unlink()

    copied: list[Path] = []
    for name in PAPER_TABLES:
        source = paths["tables"] / name
        if not source.is_file():
            raise FileNotFoundError(f"Generated paper table missing: {source}")
        target = table_root / name
        shutil.copy2(source, target)
        copied.append(target)
    return copied


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run all qmaudit case studies and regenerate outputs.")
    parser.add_argument("--clean", action="store_true", help="Remove outputs/ before regenerating artifacts.")
    parser.add_argument(
        "--no-sync-paper-figures",
        action="store_true",
        help="Do not copy selected generated figures into figures/.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.clean:
        clean_outputs()
    paths = ensure_output_tree(ROOT)
    run("run_grover_audit.py")
    run("run_hhl_audit.py")
    run("run_recommendation_audit.py")
    build_global_audit(ROOT / "outputs")
    run("run_shapley_fragility.py")
    run("generate_symbol_table.py")
    export_config_causality_report(ROOT / "outputs", ROOT / "configs")
    paper_figures = [] if args.no_sync_paper_figures else sync_paper_figures(paths)
    paper_tables = [] if args.no_sync_paper_figures else sync_paper_tables(paths)

    generated = [
        path
        for path in (ROOT / "outputs").rglob("*")
        if path.is_file() and path.parent.name != "manifests"
    ]
    generated.extend(paper_figures)
    generated.extend(paper_tables)
    config_paths = sorted((ROOT / "configs").rglob("*.json"))
    manifest = build_run_manifest(ROOT, config_paths, generated)
    write_run_manifest(paths["manifests"] / "run_manifest.json", manifest)
    print("Audit complete. Outputs written to outputs/. Selected paper figures copied to figures/.")


if __name__ == "__main__":
    main()
