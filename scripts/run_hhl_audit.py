from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from qmaudit.costs import hhl_costs, hhl_output_penalty
from qmaudit.reporting import write_csv, write_json

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    config = json.loads((ROOT / "configs/hhl.json").read_text())
    N = np.logspace(config["N_min_exp"], config["N_max_exp"], num=200, base=2)
    kappa = config["kappa"]
    epsilon = config["epsilon"]

    q_state, c_dense = hhl_costs(N, kappa=kappa, epsilon=epsilon, full_readout=False)
    q_full, _ = hhl_costs(N, kappa=kappa, epsilon=epsilon, full_readout=True)
    penalty = hhl_output_penalty(N, kappa=kappa, epsilon=epsilon)

    plt.figure(figsize=(6, 4))
    plt.loglog(N, c_dense / q_state, label="state/observable output")
    plt.loglog(N, c_dense / q_full, label="full classical readout")
    plt.xlabel("N")
    plt.ylabel("classical cost / quantum cost")
    plt.legend()
    plt.tight_layout()
    plt.savefig(ROOT / "outputs/figures/hhl_output_models.pdf")
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.loglog(N, penalty)
    plt.xlabel("N")
    plt.ylabel("output-alignment penalty")
    plt.tight_layout()
    plt.savefig(ROOT / "outputs/figures/hhl_output_penalty.pdf")
    plt.close()

    rows = [
        {
            "case": "HHL",
            "output_model": "state_or_observable",
            "dominant_penalty": "input/output conditionality",
            "status": "conditional",
        },
        {
            "case": "HHL",
            "output_model": "full_classical_vector",
            "dominant_penalty": "output",
            "status": "fragile_for_full_readout",
        },
    ]
    write_csv(ROOT / "outputs/tables/hhl_audit.csv", rows)
    write_json(ROOT / "outputs/reports/hhl_audit.json", {"rows": rows})


if __name__ == "__main__":
    main()
