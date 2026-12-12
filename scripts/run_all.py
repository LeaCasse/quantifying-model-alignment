"""Rebuild the paper from the recorded data, or repeat the experiments offline."""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
STAGES = (
    "simon",
    "parity_budget",
    "relabel",
    "decoder",
    "hardware",
    "verify_route",
    "audit_cases",
    "public_replay",
    "dense_budget",
    "window",
    "fault_tolerant",
)


def run(root, *args):
    env = dict(
        os.environ,
        MPLBACKEND="Agg",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        QISKIT_PARALLEL="FALSE",
        PYTHONPATH=os.pathsep.join(map(str, (root, ROOT / "src"))),
    )
    print("Running", args[-1], flush=True)
    subprocess.run(
        [sys.executable, *args], cwd=root, env=env, check=True, stdout=subprocess.DEVNULL
    )


def article(root, dest):
    """Match the short paper's numbering. Store the query bounds as exact fractions."""
    dest.mkdir(exist_ok=True, parents=True)
    for i, name in enumerate(("evidence", "grover", "matched_pricing"), 1):
        figure = root / "paper/figures" / f"publication_{name}.pdf"
        shutil.copyfile(figure, dest / f"figure_{i}.pdf")
    checks = root / "experiments/contract_checks/results"
    simon = json.loads((checks / "simon.json").read_text())
    k = simon["bounds"]["ideal_shots"]
    lower = simon["bounds"]["classical_floor"]
    upper = simon["cpu"]["affine"]["calls"]
    with (dest / "table_1.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["labels", "classical_min", "classical_max", "ideal_queries", "ratio_min", "ratio_max"]
        )
        writer.writerow(["arbitrary", lower, "", k, f"{lower}/{k}", ""])
        writer.writerow(["affine", "", upper, k, "", f"{upper}/{k}"])
    print("Article:", dest)


def replay(work, dest):
    from qmaudit.figures.publication import render_publication_figures
    from qmaudit.project import ProjectPaths

    # Start with inputs only. The circuit files and routing must belong to the same run.
    exp = work / "experiments"
    shutil.copytree(ROOT / "configs", work / "configs")
    shutil.copytree(
        ROOT / "experiments", exp, ignore=shutil.ignore_patterns("results", "__pycache__", "*.pyc")
    )
    for name in ("aligned_evidence.run", "aligned_evidence.price_enclosure"):
        run(work, "-m", "experiments." + name)
    run(work, "experiments/coherent_score_oracle/run.py")
    run(work, "-m", "experiments.matched_pricing.run")
    (exp / "contract_checks/results").mkdir()
    for stage in STAGES:
        run(work, f"experiments/contract_checks/{stage}.py")
    render_publication_figures(ProjectPaths.from_root(work))
    for results in sorted(exp.glob("*/results")):
        shutil.copytree(results, dest / results.parent.name)
    article(work, dest / "article")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Repeat the four experiments in runs/.")
    if parser.parse_args().full:
        dest = ROOT / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        with TemporaryDirectory() as work:
            replay(Path(work), dest)
    else:
        run(ROOT, "-m", "qmaudit", "release")
        article(ROOT, ROOT / "paper/article")


if __name__ == "__main__":
    main()
