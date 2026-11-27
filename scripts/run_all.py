"""Regenerate the tables and figures used in the research notebook and paper."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    env = dict(
        os.environ,
        MPLBACKEND="Agg",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        QISKIT_PARALLEL="FALSE",
    )
    commands = (
        ("-m", "experiments.aligned_evidence.run"),
        ("-m", "experiments.aligned_evidence.price_enclosure"),
        ("experiments/coherent_score_oracle/run.py",),
        ("-m", "experiments.matched_pricing.run"),
        ("-m", "qmaudit", "release"),
    )
    for command in commands:
        subprocess.run([sys.executable, *command], cwd=root, env=env, check=True)


if __name__ == "__main__":
    main()
