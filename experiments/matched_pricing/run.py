"""Run the single-instance comparison and emit its evidence and compiled circuit."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import flint
import matplotlib.pyplot as plt
import numpy as np
import qiskit
from qiskit import qpy
from scipy.stats import binom

from experiments.aligned_evidence import price_enclosure
from experiments.aligned_evidence.run import write_csv
from experiments.matched_pricing.quantum import (
    compile_blocks,
    depth,
    gate_count,
    payoff_preparation,
    phase_design,
    phase_probabilities,
    schedule,
    verify_compilation,
)
from experiments.matched_pricing.representation import conditional_table, enclosure
from qmaudit.claims import classify_certification_direction
from qmaudit.enums import RatioEvidence

HERE = Path(__file__).resolve().parent


def _json(path, contents):
    path.write_text(json.dumps(contents, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _cpu_name():
    proc = Path("/proc/cpuinfo")
    if proc.exists():
        for line in proc.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or "unreported"


def _measure(function, repeats):
    rows = []
    result = None
    for _ in range(repeats):
        start = perf_counter()
        result = function()
        rows.append(perf_counter() - start)
    return result, rows


def _reference(contract, validation, out):
    intervals = contract["conditional_rule"]["classical_certified_uniform_intervals"]

    def bounded_price():
        table = conditional_table(contract, intervals)
        price = float(table.expected_value)
        interval = enclosure(table.expected_value, table.representation_error)
        return len(table.weights), price, interval

    (cells, price, interval), bounded_times = _measure(bounded_price, validation["cpu_repeats"])
    radius = max(price - interval[0], interval[1] - price)
    assert radius <= contract["target"]["absolute_error_usd"]
    (estimate, error), quad_times = _measure(
        lambda: price_enclosure.conditional_price(validation["conditional_quadrature_tolerance"]),
        validation["cpu_repeats"],
    )
    # The older independent conditional-integral implementation uses the same market and payoff.
    assert interval[0] <= estimate <= interval[1]
    refined = conditional_table(
        contract, contract["conditional_rule"]["verification_uniform_intervals"]
    )
    refined_interval = enclosure(refined.expected_value, refined.representation_error)
    assert refined_interval[0] < estimate < refined_interval[1]
    assert interval[0] < refined_interval[0] < refined_interval[1] < interval[1]
    rows = [
        {"method": name, "run": i + 1, "seconds": elapsed}
        for name, elapsed_list in (
            ("certified_centroids", bounded_times),
            ("scipy_quad", quad_times),
        )
        for i, elapsed in enumerate(elapsed_list)
    ]
    write_csv(out / "cpu_timings.csv", rows)
    return {
        "certified_method": {
            "cells": cells,
            "price_usd": price,
            "interval_usd": interval,
            "error_upper_usd": radius,
            "median_time_s": median(bounded_times),
            "min_time_s": min(bounded_times),
            "max_time_s": max(bounded_times),
            "time_type": "empirical local CPU timing",
        },
        "scipy_quadrature": {
            "price_usd": estimate,
            "error_estimate_usd": error,
            "median_time_s": median(quad_times),
            "agreement_interval_usd": refined_interval,
            "time_type": "empirical local CPU timing",
        },
        "verification_only": {
            "price_usd": float(refined.expected_value),
            "interval_usd": refined_interval,
            "cells": len(refined.weights),
        },
    }


def _simulate(amplitude, design, span, floor, ref, tolerance, validation, out):
    pmf = phase_probabilities(amplitude, design.phase_bits)
    rng = np.random.default_rng(validation["simulation_seed"])
    measurements = rng.choice(
        len(pmf), p=pmf, size=(validation["simulated_replicates"], design.median_shots)
    )
    normalized = np.sin(np.pi * measurements / len(pmf)) ** 2
    prices = floor + span * np.median(normalized, axis=1)
    fails_for_any = np.maximum(np.abs(prices - ref[0]), np.abs(prices - ref[1])) > tolerance
    fails_for_all = (prices < ref[0] - tolerance) | (prices > ref[1] + tolerance)
    write_csv(
        out / "simulated_qae.csv",
        [
            {"run": i + 1, "price_usd": price, "succeeds_throughout_reference_interval": not fail}
            for i, (price, fail) in enumerate(zip(prices, fails_for_any, strict=True))
        ],
    )
    in_amplitude_budget = (
        np.abs(span * (np.sin(np.pi * np.arange(len(pmf)) / len(pmf)) ** 2 - amplitude))
        <= design.usd_radius
    )
    exact_failure_for_continuum = []
    for price in ref:
        estimates = floor + span * np.sin(np.pi * np.arange(len(pmf)) / len(pmf)) ** 2
        low = float(pmf[estimates < price - tolerance].sum())
        high = float(pmf[estimates > price + tolerance].sum())
        exact_failure_for_continuum.append(
            float(
                binom.sf(design.median_shots // 2, design.median_shots, low)
                + binom.sf(design.median_shots // 2, design.median_shots, high)
            )
        )
    return {
        "mode": "sampling from the two-eigenphase model of the ideal compiled schedule",
        "runs": len(prices),
        "price_median_usd": float(np.median(prices)),
        "price_central_95_percentiles_usd": np.quantile(prices, [0.025, 0.975]).tolist(),
        "success_fraction_lower_from_reference_interval": float(np.mean(~fails_for_any)),
        "success_fraction_upper_from_reference_interval": float(np.mean(~fails_for_all)),
        "analytic_single_phase_success_at_actual_amplitude": float(pmf[in_amplitude_budget].sum()),
        "analytic_median_failure_at_reference_interval_endpoints": exact_failure_for_continuum,
    }, prices


def _make_figure(out, resources, improved, prices, reference, target):
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.4, 3.35), layout="constrained")
    check = reference["verification_only"]
    values, frequencies = np.unique(np.round(prices, 10), return_counts=True)
    left.vlines(values, 0.75, frequencies, color="#155c80", lw=1.2)
    left.scatter(values, frequencies, color="#155c80", s=15, zorder=3)
    left.axvspan(
        check["interval_usd"][1] - target,
        check["interval_usd"][0] + target,
        color="#007c72",
        alpha=0.12,
        label="Within tolerance for all reference values",
    )
    left.axvline(check["price_usd"], color="#007c72", lw=1.4, label="Continuous reference")
    left.set(
        xlabel="Median QAE price (USD)",
        ylabel="Ideal simulated repetitions",
        yscale="log",
        ylim=(0.75, 2 * frequencies.max()),
        title="a  Matched price output",
    )
    left.legend(frameon=False, fontsize=8)
    exposure = np.geomspace(0.01, 100, 180)
    right.loglog(
        exposure,
        exposure * resources["cx_depth_per_shot"] * 1e-9,
        label="No scratch qubit",
        color="#155c80",
    )
    right.loglog(
        exposure,
        exposure * improved["cx_depth_per_shot"] * 1e-9,
        ls="--",
        label="One clean scratch qubit",
        color="#b34527",
    )
    cpu = reference["certified_method"]
    right.axhspan(
        cpu["min_time_s"],
        cpu["max_time_s"],
        color="#007c72",
        alpha=0.18,
        label="Classical observed range",
    )
    right.axvline(1, color="#4b5864", ls=":", lw=1)
    right.set(
        xlabel="Assumed CX layer latency (ns)",
        ylabel="Seconds",
        title="b  One-shot CX timing floor",
    )
    right.legend(frameon=False, fontsize=8)
    for axis in (left, right):
        axis.grid(alpha=0.18)
    fig.savefig(out / "matched_pricing.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(out / "matched_pricing.png", dpi=160)
    plt.close(fig)


def _compile_variant(
    out,
    preparation,
    weights,
    fractions,
    design,
    basis,
    seed,
    validation,
    construction_time,
    floor,
    span,
    *,
    clean_auxiliary,
):
    start = perf_counter()
    blocks = compile_blocks(
        preparation, design.phase_bits, basis, seed, clean_auxiliary=clean_auxiliary
    )
    rows = schedule(preparation.num_qubits, design.phase_bits, int(clean_auxiliary))
    width = preparation.num_qubits + design.phase_bits + int(clean_auxiliary)
    compile_time = perf_counter() - start + construction_time
    counts = gate_count(blocks, rows)
    assert set(counts) <= {*basis, "measure"}
    suffix = "_clean" if clean_auxiliary else ""
    with (out / f"compiled_blocks{suffix}.qpy").open("wb") as stream:
        qpy.dump(blocks, stream)
    _json(
        out / f"execution_schedule{suffix}.json",
        {
            "qubits": width,
            "classical_bits": design.phase_bits,
            "shots": design.median_shots,
            "basis": basis,
            "rows": rows,
            "reducer": "floor + span * median(sin(pi * word / M)^2)",
            "floor": floor,
            "span": span,
            "M": 2**design.phase_bits,
        },
    )
    resources = {
        "logical_qubits": width,
        "phase_bits": design.phase_bits,
        "shots": design.median_shots,
        "native_gates_per_shot": counts,
        "asap_depth_per_shot": depth(blocks, rows, width),
        "cx_depth_per_shot": depth(blocks, rows, width, two_qubit_only=True),
        "cx_total_all_shots": counts["cx"] * design.median_shots,
        "controlled_grover_iterations_per_shot": 2**design.phase_bits - 1,
        "forward_or_inverse_preparations_total": (2 ** (design.phase_bits + 1) - 1)
        * design.median_shots,
        "cold_circuit_build_and_compile_cpu_s": compile_time,
        "order_model": "exact for the emitted all-to-all native gate stream, independent shots",
    }
    amplitude, checks = verify_compilation(
        preparation, weights, fractions, blocks, validation["qae_small_phase_bits"], basis, seed
    )
    block_rows = [
        {
            "implementation": "one_clean_auxiliary" if clean_auxiliary else "no_auxiliary",
            "block": index,
            "name": block.name,
            "qubits": block.num_qubits,
            "cx": block.count_ops().get("cx", 0),
            "depth": block.depth(),
            "applications_per_shot": sum(r["repeats"] for r in rows if r["block"] == index),
        }
        for index, block in enumerate(blocks)
    ]
    return resources, amplitude, checks, block_rows


def run(out=HERE / "results"):
    specification = (HERE / "contract.json").read_bytes()
    contract = json.loads(specification)
    validation, target = contract["validation"], contract["target"]
    parameters = contract["payoff"]
    market = contract["market"]
    # The independent SciPy check is the original fixed-instance P6 implementation.
    assert market["annual_rate"] == price_enclosure.RATE
    assert market["annual_volatility"] == price_enclosure.VOLATILITY
    assert np.isclose(np.log(parameters["autocall_price"]), price_enclosure.CALL, atol=1e-15)
    assert np.isclose(np.log(parameters["knock_in_price"]), price_enclosure.BARRIER, atol=1e-15)
    assert parameters["annual_coupon_step_usd"] == 2
    assert parameters["put_notional_usd"] == price_enclosure.NOTIONAL
    floor = parameters["normalization_floor_usd"]
    span = parameters["normalization_ceiling_usd"] - floor
    assert (
        abs(
            sum(
                target[k]
                for k in (
                    "quantum_representation_usd",
                    "quantum_estimation_usd",
                    "numerical_and_implementation_usd",
                )
            )
            - target["absolute_error_usd"]
        )
        < 1e-15
    )
    out.mkdir(parents=True, exist_ok=True)
    reference = _reference(contract, validation, out)
    design = phase_design(span, target["quantum_estimation_usd"], target["max_failure_probability"])

    start = perf_counter()
    table = conditional_table(
        contract,
        contract["conditional_rule"]["uniform_intervals_before_inserting_barrier_and_call"],
    )
    weights, payoffs = table.circuit_data()
    fractions = (payoffs - floor) / span
    assert np.all((fractions >= 0) & (fractions <= 1))
    table_time = perf_counter() - start
    exact_table_interval = enclosure(table.expected_value, flint.arb(0))
    continuous_from_table = enclosure(table.expected_value, table.representation_error)
    table_radius = float(np.nextafter(float(table.representation_error.upper()), np.inf))
    assert table_radius <= target["quantum_representation_usd"]
    assert (
        continuous_from_table[0]
        < reference["verification_only"]["price_usd"]
        < continuous_from_table[1]
    )

    start = perf_counter()
    preparation = payoff_preparation(weights, fractions)
    basis, seed = contract["logical_basis"], validation["transpilation_seed"]
    construction_time = perf_counter() - start
    resources, compiled_a, checks, block_rows = _compile_variant(
        out,
        preparation,
        weights,
        fractions,
        design,
        basis,
        seed,
        validation,
        construction_time,
        floor,
        span,
        clean_auxiliary=False,
    )
    improved, improved_a, improved_checks, improved_block_rows = _compile_variant(
        out,
        preparation,
        weights,
        fractions,
        design,
        basis,
        seed,
        validation,
        construction_time,
        floor,
        span,
        clean_auxiliary=True,
    )
    resources["cold_table_build_cpu_s"] = improved["cold_table_build_cpu_s"] = table_time
    assert abs(compiled_a - improved_a) < 1e-14
    encoded_price = floor + span * compiled_a
    amplitude_discrepancy = max(abs(encoded_price - p) for p in exact_table_interval)
    assert amplitude_discrepancy < target["numerical_and_implementation_usd"]
    checks["encoded_price_residual_vs_arb_usd"] = amplitude_discrepancy
    difference = table_radius + amplitude_discrepancy + design.usd_radius
    assert difference < target["absolute_error_usd"]
    simulations, prices = _simulate(
        compiled_a,
        design,
        span,
        floor,
        reference["verification_only"]["interval_usd"],
        target["absolute_error_usd"],
        validation,
        out,
    )
    write_csv(out / "circuit_block_resources.csv", [*block_rows, *improved_block_rows])
    cpu_time = reference["certified_method"]["median_time_s"]
    clock_latency_ns = validation["clock_scenario_two_qubit_ns"]
    cx_depth = resources["cx_depth_per_shot"]
    improved_depth = improved["cx_depth_per_shot"]
    summary = {
        "experiment_contract_sha256": hashlib.sha256(specification).hexdigest(),
        "benchmark_host": {
            "machine": platform.machine(),
            "cpu": _cpu_name(),
            "python": platform.python_version(),
            "qiskit": qiskit.__version__,
            "python_flint": flint.__version__,
            "numpy": np.__version__,
        },
        "classical": reference,
        "same_table_direct_classical_sum": {
            "terms": len(weights),
            "price_interval_usd": exact_table_interval,
            "scope": "explicit weighted payoff table, preprocessing already accounted",
        },
        "quantum_representation": {
            "slots": len(weights),
            "width_in_address_qubits": preparation.num_qubits - 1,
            "price_usd": encoded_price,
            "arb_encoded_price_interval_usd": exact_table_interval,
            "continuum_bias_upper_usd": table_radius,
        },
        "quantum_guarantee_ideal_logical_model": {
            "estimation_radius_usd": design.usd_radius,
            "median_failure_upper": design.failure_bound,
            "combined_radius_usd_using_full_numeric_allowance": (
                table_radius + design.usd_radius + target["numerical_and_implementation_usd"]
            ),
            "numerical_allowance_usd": target["numerical_and_implementation_usd"],
        },
        "logical_resources": resources,
        "numerical_compiler_checks": checks,
        "exploratory_clean_auxiliary": {
            "logical_resources": improved,
            "numerical_compiler_checks": improved_checks,
            "cx_count_reduction_fraction": 1
            - (improved["native_gates_per_shot"]["cx"] / resources["native_gates_per_shot"]["cx"]),
            "necessary_cx_layer_latency_ns_to_beat_cpu_median": cpu_time * 1e9 / improved_depth,
        },
        "ideal_qae_simulation": simulations,
        "p6_evidence": {
            "continuous_task_and_accuracy": "matched in the declared ideal gate model",
            "classical_accuracy": "deterministic enclosure",
            "classical_time": "empirical local CPU timing",
            "quantum_accuracy": "ideal logical theorem with compiler residual checks",
            "quantum_cost": "exact logical count and dependency depth for emitted gates",
            "physical_time_ratio": RatioEvidence.INDETERMINATE.value,
            "physical_time_verdict": classify_certification_direction(
                ratio_evidence=RatioEvidence.INDETERMINATE
            ).value,
        },
        "clock_sensitivity": {
            "necessary_cx_layer_latency_ns_to_beat_cpu_median": cpu_time * 1e9 / cx_depth,
            "declared_cx_layer_scenario_ns": clock_latency_ns,
            "per_shot_cx_critical_path_floor_s_in_scenario": cx_depth * clock_latency_ns * 1e-9,
            "role": "conditional schedule requirement; CPU median is empirical; no measured QPU",
        },
    }
    _json(out / "summary.json", summary)
    _make_figure(
        out,
        resources,
        improved,
        prices,
        reference,
        target["absolute_error_usd"],
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=HERE / "results", type=Path)
    results = run(parser.parse_args().out)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
