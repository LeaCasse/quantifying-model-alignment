"""Reproduce the P6 evidence, workload, and external resource experiments."""

from __future__ import annotations

import csv
import json
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from qmaudit.audit import aggregate_aligned_ratios, weakest_ratio_evidence
from qmaudit.costs import GroverCostParameters, grover_workload_cost
from qmaudit.enums import BaselineSetScope, RatioEvidence

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stress_test():
    """Evaluate every combination of three synthetic candidates and evidence tags."""
    lattice = (0.2, 0.6, 0.9, 1.0, 1.1, 1.4, 2.0)
    true_ratios = np.array(list(product(lattice, repeat=3))).T
    truth = np.min(true_ratios, axis=0)
    factors = {
        RatioEvidence.EXACT: lambda r: r,
        RatioEvidence.LOWER_BOUND: lambda r: 0.8 * r,
        RatioEvidence.UPPER_BOUND: lambda r: 1.25 * r,
        RatioEvidence.STYLIZED_ESTIMATE: lambda r: 2 / r,
    }
    rows = []
    for method in ("precedence minimum", "endpoint propagation"):
        counts = dict.fromkeys(
            (
                "evaluations",
                "invalid_lower",
                "invalid_upper",
                "false_quantum",
                "false_classical",
                "valid_quantum",
                "valid_classical",
            ),
            0,
        )
        for tags in product(factors, repeat=3):
            reported = [factors[tag](r) for tag, r in zip(tags, true_ratios, strict=True)]
            if method == "precedence minimum":
                point = np.min(reported, axis=0)
                evidence = weakest_ratio_evidence(tags)
                lower = (
                    point if evidence in (RatioEvidence.EXACT, RatioEvidence.LOWER_BOUND) else None
                )
                upper = (
                    point if evidence in (RatioEvidence.EXACT, RatioEvidence.UPPER_BOUND) else None
                )
            else:
                result = aggregate_aligned_ratios(
                    list(zip(reported, tags, strict=True)),
                    baseline_scope=BaselineSetScope.COMPLETE_UNDER_DECLARED_MODEL,
                )
                lower, upper = result.global_lower, result.upper
            counts["evaluations"] += truth.size
            if lower is not None:
                counts["invalid_lower"] += int(np.count_nonzero(lower > truth))
                counts["false_quantum"] += int(np.count_nonzero((lower > 1) & (truth <= 1)))
                counts["valid_quantum"] += int(np.count_nonzero((lower > 1) & (truth > 1)))
            if upper is not None:
                counts["invalid_upper"] += int(np.count_nonzero(upper < truth))
                counts["false_classical"] += int(np.count_nonzero((upper < 1) & (truth >= 1)))
                counts["valid_classical"] += int(np.count_nonzero((upper < 1) & (truth < 1)))
        rows.append({"method": method, **counts})
    before, after = rows
    assert before["invalid_lower"] > 0 and before["false_quantum"] > 0
    assert all(
        after[key] == 0
        for key in ("invalid_lower", "invalid_upper", "false_quantum", "false_classical")
    )
    assert after["valid_classical"] > before["valid_classical"]
    return rows


def trace_counts(requests, distinct, epochs):
    """Replay cache-key requests with a fresh data version in each epoch."""
    if not 1 <= epochs <= distinct <= requests:
        raise ValueError("Expected 1 <= epochs <= distinct <= requests.")
    quotient, remainder = divmod(distinct, epochs)
    keys = [
        (epoch, predicate)
        for epoch in range(epochs)
        for predicate in range(quotient + (epoch < remainder))
    ]
    # Add hits within the final epoch while keeping all versions contiguous.
    keys.extend([keys[-1]] * (requests - distinct))
    built, cached = set(), set()
    for key in keys:
        built.add(key[0])
        cached.add(key)
    return len(keys), len(cached), len(built)


def workload_row(sizes, quantum, classical, *, requests, distinct, epochs):
    requests, solves, builds = trace_counts(requests, distinct, epochs)
    quantum_cost = float(grover_workload_cost(sizes, quantum, solves=solves, builds=builds)[0])
    classical_cost = float(grover_workload_cost(sizes, classical, solves=solves, builds=builds)[0])
    return {
        "requests": requests,
        "distinct": solves,
        "epochs": builds,
        "classical_cost": classical_cost,
        "quantum_cost": quantum_cost,
        "classical_over_quantum": classical_cost / quantum_cost,
        "quantum_cache_cost_margin_per_request": (classical_cost - quantum_cost) / requests,
    }


def workload_experiment(out):
    config = json.loads((ROOT / "configs/grover/amortized_oracle_build.json").read_text())
    quantum = GroverCostParameters(**config["quantum"])
    classical = GroverCostParameters(**config["classical"])
    sizes = np.array([2**20])
    requests = quantum.repetitions
    pairs = [(1, 1), (32, 1), (33, 1), (128, 1), (128, 3), (128, 4), (128, 8), (256, 1)]

    def make_row(distinct, epochs):
        return workload_row(
            sizes, quantum, classical, requests=requests, distinct=distinct, epochs=epochs
        )

    rows = [make_row(d, e) for d, e in pairs]
    replay = [make_row(d, e) for e in range(1, 9) for d in range(e, requests + 1)]

    # Recover the affine cost slopes with the same accounting functions as the replay.
    one = make_row(1, 1)
    two = make_row(2, 1)
    slope_difference = (two["classical_cost"] - one["classical_cost"]) - (
        two["quantum_cost"] - one["quantum_cost"]
    )
    crossover = 1 + (one["quantum_cost"] - one["classical_cost"]) / slope_difference
    for row in replay:
        assert (row["classical_over_quantum"] > 1) == (row["distinct"] > row["epochs"] * crossover)
    assert rows[1]["classical_over_quantum"] < 1 < rows[2]["classical_over_quantum"]
    assert rows[5]["classical_over_quantum"] < 1 < rows[4]["classical_over_quantum"]

    fig, ax = plt.subplots(figsize=(8.4, 3.9), layout="constrained")
    for epochs, color in zip(
        (1, 3, 4, 8), ("#075985", "#0f766e", "#a16207", "#9f1239"), strict=True
    ):
        series = [row for row in replay if row["epochs"] == epochs]
        ax.plot(
            [r["distinct"] for r in series],
            [r["classical_over_quantum"] for r in series],
            color=color,
            label=f"{epochs} data epoch(s)",
        )
    ax.axhline(1, color="#334155", ls="--", lw=1.1, label="Cost parity")
    ax.axvline(128, color="#94a3b8", ls=":", lw=1)
    ax.set(
        xlabel="Distinct valid cache keys (256 requests)",
        ylabel="Scan cost / Grover cost",
        yscale="log",
        xlim=(0, 256),
    )
    ax.legend(ncol=2, frameon=False, fontsize=9)
    ax.grid(alpha=0.18)
    fig.savefig(out / "grover_workload.png", dpi=155)
    plt.close(fig)
    write_csv(out / "workload_grid.csv", replay)
    return rows, crossover


def resource_experiment(out):
    estimates = read_csv(HERE / "reference" / "pricing_resources.csv")
    budgets = (0.25, 0.5, 1.0, 2.0, 5.0)
    rows = []
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.4, 3.4), layout="constrained")
    for estimate, color in zip(estimates, ("#075985", "#a16207"), strict=True):
        depth = int(estimate["t_depth"])
        count = int(estimate["t_count"])
        case = estimate["case"]
        delays = [s / depth * 1e9 for s in budgets]
        rates = [count / s / 1e9 for s in budgets]
        for budget, delay, rate in zip(budgets, delays, rates, strict=True):
            rows.append(
                {
                    "case": case,
                    "budget_s": budget,
                    "max_layer_ns": delay,
                    "min_t_gates_per_ns": rate,
                }
            )
        left.plot(budgets, delays, ".-", color=color, label=case)
        right.plot(budgets, rates, ".-", color=color, label=case)
    for ax, y_label in (
        (left, "Maximum layer latency (ns)"),
        (right, "Minimum executed T gates (billions/s)"),
    ):
        ax.axvline(1, color="#94a3b8", ls=":", lw=1)
        ax.set(
            xlabel="Target duration (s)",
            ylabel=y_label,
            xscale="log",
            yscale="log",
            xticks=budgets,
            xticklabels=[str(x) for x in budgets],
        )
        ax.minorticks_off()
        ax.grid(alpha=0.18)
    right.legend(frameon=False, fontsize=9)
    fig.savefig(out / "pricing_requirements.png", dpi=155)
    plt.close(fig)
    return rows


def run(out=HERE / "results"):
    out.mkdir(parents=True, exist_ok=True)
    workload, crossover = workload_experiment(out)
    tables = {
        "stress_test": stress_test(),
        "workload": workload,
        "pricing": resource_experiment(out),
    }
    for name, rows in tables.items():
        write_csv(out / f"{name}.csv", rows)
    (out / "workload_crossover.json").write_text(
        json.dumps({"distinct_solves_per_epoch": crossover}, indent=2) + "\n"
    )
    return tables, crossover


if __name__ == "__main__":
    results, threshold = run()
    print(f"Stress test: {results['stress_test'][-1]['evaluations']:,} checks per method")
    print(f"Grover crossover: {threshold:.5f} distinct solves per data epoch")
    print(f"Results: {HERE / 'results'}")
