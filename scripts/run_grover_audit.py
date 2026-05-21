from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from qmaudit.costs import grover_advantage
from qmaudit.reporting import write_csv, write_json

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    config = json.loads((ROOT / "configs/grover.json").read_text())
    N = np.logspace(config["N_min_exp"], config["N_max_exp"], num=200, base=2)
    rows = []

    plt.figure(figsize=(6, 4))
    for alpha in config["oracle_exponents"]:
        advantage = grover_advantage(N, alpha)
        label = f"alpha={alpha:g}"
        plt.loglog(N, advantage, label=label)
        rows.append({
            "case": "Grover",
            "oracle_exponent": alpha,
            "asymptotic_advantage": f"N^{0.5 - alpha:g}",
            "status": "robust" if alpha < 0.5 else ("constant" if alpha == 0.5 else "collapsed"),
        })

    plt.axhline(1.0, linestyle="--", linewidth=1)
    plt.xlabel("N")
    plt.ylabel("classical cost / quantum cost")
    plt.legend()
    plt.tight_layout()
    plt.savefig(ROOT / "outputs/figures/grover_oracle_cost.pdf")
    plt.close()

    write_csv(ROOT / "outputs/tables/grover_audit.csv", rows)
    write_json(ROOT / "outputs/reports/grover_audit.json", {"rows": rows})


if __name__ == "__main__":
    main()
