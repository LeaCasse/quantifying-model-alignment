"""Publication panels from the controlled evidence and application experiments."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, ScalarFormatter

from ..project import ProjectPaths

BLUE = "#155c80"
TEAL = "#007c72"
RED = "#b34527"
GREY = "#4b5864"
INK = "#182530"


def _rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _panel(ax, key, title):
    ax.set_title(f"{key}   {title}", loc="left", fontweight="bold", pad=8)


def _save(fig, destination, name):
    if destination is None:
        plt.close(fig)
        return fig
    fig.savefig(
        destination / f"{name}.pdf",
        metadata={"CreationDate": None, "ModDate": None, "Creator": "P6"},
        bbox_inches="tight",
        pad_inches=0.07,
    )
    plt.close(fig)


def _evidence(data, destination):
    rows = _rows(data / "stress_test.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.1, 2.42), layout="constrained")
    _panel(ax, "a", "Mixed evidence")
    ax.set(xlim=(0.45, 1.91), ylim=(-0.55, 2.55), xlabel="Classical / quantum cost")
    ax.axvline(1, ymax=0.89, ls="--", color=GREY, lw=0.9)
    ax.set_yticks([0, 1, 2], ["Minimum", "Baseline B", "Baseline A"])
    for y, endpoint, direction, color in (
        (2, 1.2, 0.55, BLUE),
        (1, 1.4, 1.83, TEAL),
        (0, 1.2, 0.55, BLUE),
    ):
        ax.annotate(
            "",
            xy=(direction, y),
            xytext=(endpoint, y),
            arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.45},
        )
        ax.plot(endpoint, y, "o", ms=4, color=color)
        ax.text(
            endpoint + 0.04 if direction < endpoint else endpoint - 0.04,
            y + 0.07,
            f"{endpoint:.1f}",
            color=color,
            ha="left" if direction < endpoint else "right",
        )
    ax.scatter(
        [0.8, 1.6, 0.8], [2, 1, 0], marker="D", s=17, c=INK, zorder=3, label="One possible pair"
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.49, 1.02), fontsize=6.5)
    ax.grid(axis="x", alpha=0.23)
    ax.spines.left.set_visible(False)
    ax.tick_params(axis="y", length=0, pad=2)

    _panel(bx, "b", "Verdicts on a controlled grid")
    metrics = (
        ("false_quantum", "Wrong\nquantum", RED),
        ("valid_quantum", "Correct\nquantum", TEAL),
        ("valid_classical", "Correct\nclassical", BLUE),
    )
    for i, (name, _, color) in enumerate(metrics):
        for j, row in enumerate(rows):
            value = int(row[name])
            pos = i + (j - 0.5) * 0.34
            if value:
                bx.bar(
                    pos,
                    value,
                    width=0.30,
                    edgecolor=color,
                    color=color if j else "white",
                    hatch=None if j else "////",
                    linewidth=0.8,
                )
            bx.annotate(
                f"{value:,}",
                (pos, value),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
                color=INK,
            )
    bx.set(ylim=(0, 11300), ylabel="Number of cases", yticks=(0, 5000, 10000))
    bx.set_xticks(range(len(metrics)), [label for _, label, _ in metrics])
    bx.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x):,}"))
    bx.grid(axis="y", alpha=0.2)
    bx.legend(
        handles=[
            Patch(facecolor="white", edgecolor=GREY, hatch="////", label="Pooled reports"),
            Patch(facecolor=GREY, edgecolor=GREY, label="Separate bounds"),
        ],
        loc="upper left",
        fontsize=7,
    )
    return _save(fig, destination, "publication_evidence")


def _grover(data, destination):
    rows = _rows(data / "workload_grid.csv")
    grid = np.full((8, 256), np.nan)
    for row in rows:
        epoch, distinct = int(row["epochs"]), int(row["distinct"])
        grid[epoch - 1, distinct - 1] = float(row["classical_over_quantum"])
    threshold = json.loads((data / "workload_crossover.json").read_text())[
        "distinct_solves_per_epoch"
    ]
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(6.1, 2.47), layout="constrained", gridspec_kw={"width_ratios": (1.30, 1)}
    )
    _panel(ax, "a", "Cost across workloads")
    cmap = mpl.colormaps["RdBu"].with_extremes(bad="#edeeee")
    img = ax.pcolormesh(
        np.arange(257) + 0.5,
        np.arange(9) + 0.5,
        np.log2(grid),
        shading="flat",
        cmap=cmap,
        norm=TwoSlopeNorm(vmin=-3, vcenter=0, vmax=3),
    )
    epochs = np.arange(1, 9)
    ax.plot(threshold * epochs, epochs, color=INK, ls="--", lw=1.05, label="Parity")
    ax.plot([128, 128], [3, 4], "o-", mfc="white", c=INK, ms=4, lw=1.2)
    ax.set(
        xlim=(0.5, 256.5),
        xlabel="Distinct searches",
        ylabel="Data epochs",
        xticks=(32, 96, 160, 224),
        yticks=(1, 2, 3, 4, 5, 6, 7, 8),
    )
    ax.legend(loc="upper left", fontsize=7, frameon=True)
    cb = fig.colorbar(img, ax=ax, shrink=0.85, pad=0.025, ticks=(-3, 0, 3), extend="both")
    cb.set_ticklabels(["⅛", "1", "8"])
    cb.solids.set_rasterized(False)
    cb.set_label("Scan / Grover")

    _panel(bx, "b", "128 distinct searches")
    ratios = grid[:, 127]
    bx.axhline(1, color=GREY, ls="--", lw=0.9)
    bx.plot(epochs, ratios, "o-", c=BLUE, ms=4, lw=1.25)
    bx.set(
        yscale="log",
        xlabel="Data epochs",
        ylabel="Scan / Grover",
        xticks=(1, 2, 3, 4, 6, 8),
        yticks=(0.5, 1, 2, 4),
        ylim=(0.42, 4.6),
        xlim=(0.7, 8.35),
    )
    bx.yaxis.set_major_formatter(ScalarFormatter())
    bx.minorticks_off()
    for i, offset in [(2, (11, 9)), (3, (-6, -16))]:
        bx.annotate(
            f"{ratios[i]:.4f}",
            (epochs[i], ratios[i]),
            xytext=offset,
            textcoords="offset points",
            ha="center",
            fontsize=7,
        )
    bx.grid(axis="y", alpha=0.22)
    return _save(fig, destination, "publication_grover")


def _channel(pilot, destination):
    rows = _rows(pilot / "sweep.csv")
    summary = json.loads((pilot / "summary.json").read_text())
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.1, 2.49), layout="constrained")
    _panel(ax, "a", "Channel error")
    rounding = [row for row in rows if row["rounding"] == "mean_preserving"]
    truncation = [row for row in rows if row["rounding"] == "truncate"]
    calls = [int(row["preparation_calls_compute_and_inverse"]) for row in rounding]
    lower_key = "pair_probe_half_diamond_lower"
    lower = [float(row[lower_key]) for row in rounding]
    upper = [float(row["half_diamond_upper"]) for row in rounding]
    ax.fill_between(calls, lower, upper, color=BLUE, alpha=0.22, label="Mean-preserving bounds")
    ax.plot(calls, lower, ".-", c=BLUE, lw=1.05)
    ax.plot(calls, upper, ".-", c=BLUE, lw=1.05)
    ax.plot(
        calls,
        [float(row[lower_key]) for row in truncation],
        "^--",
        c=RED,
        lw=1,
        ms=3,
        label="Truncation lower bound",
    )
    dephased = summary["address_dephasing_pair_probe_half_diamond_lower"]
    ax.axhline(dephased, c=GREY, ls=":", lw=1.3, label="Dephasing lower bound")
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="Preparation and inverse calls",
        ylabel="Half diamond distance",
    )
    ax.grid(axis="y", which="major", alpha=0.22)
    ax.legend(loc="lower left", fontsize=6.6, facecolor="white", frameon=True)

    _panel(bx, "b", "Mixer output")
    basis = np.arange(len(summary["inputs"]))
    ideal = summary["ideal_mixer_distribution"]
    dephased_dist = summary["address_dephased_distribution"]
    np.testing.assert_allclose(np.sum(ideal), 1)
    np.testing.assert_allclose(np.sum(dephased_dist), 1)
    assert np.isclose(
        0.5 * np.sum(np.abs(np.array(ideal) - dephased_dist)),
        summary["address_dephasing_mixer_total_variation_from_ideal"],
    )
    bx.bar(basis - 0.19, ideal, width=0.36, color=BLUE, label="Ideal coherent")
    bx.bar(
        basis + 0.19,
        dephased_dist,
        width=0.36,
        color="white",
        edgecolor=GREY,
        hatch="////",
        label="Address dephased",
    )
    bx.set(xlabel="Output address", ylabel="Probability", xticks=basis, ylim=(0, 0.41))
    bx.grid(axis="y", alpha=0.22)
    bx.legend(loc="upper center", fontsize=6.6, facecolor="white", frameon=True)
    return _save(fig, destination, "publication_channel")


def _pricing(data, destination):
    rows, prices = _rows(data / "pricing.csv"), _rows(data / "price_enclosure.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.1, 2.35), layout="constrained")
    _panel(ax, "a", "Published contracts")
    for case, color, style in (("Autocallable", BLUE, "o-"), ("TARF", TEAL, "s--")):
        series = [r for r in rows if r["case"] == case]
        ax.loglog(
            [float(r["max_layer_ns"]) for r in series],
            [float(r["min_t_gates_per_ns"]) for r in series],
            style,
            ms=4,
            lw=1.1,
            c=color,
            label=case,
        )
        one = next(r for r in series if float(r["budget_s"]) == 1.0)
        ax.scatter(
            float(one["max_layer_ns"]),
            float(one["min_t_gates_per_ns"]),
            s=86,
            facecolors="none",
            edgecolors=color,
            zorder=3,
        )
    ax.set(xlabel="Maximum ns per T layer", ylabel="Minimum billion T gates / s")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=7, loc="upper right")

    _panel(bx, "b", "Illustrative classical contract")
    bx.loglog(
        [int(r["price_cells"]) for r in prices],
        [float(r["normalized_radius"]) for r in prices],
        "o-",
        c=BLUE,
        lw=1.2,
        ms=4,
        label="Price enclosure",
    )
    bx.axhline(0.002, c=RED, ls="--", lw=1, label="Declared tolerance")
    bx.set(xlabel="Log-price cells", ylabel="Interval radius / payoff span")
    bx.grid(alpha=0.2)
    bx.legend(fontsize=7)
    return _save(fig, destination, "publication_pricing")


def _matched_pricing(experiment, destination):
    """Show the common accuracy target and the conditional runtime threshold."""
    data = experiment / "results"
    result = json.loads((data / "summary.json").read_text())
    contract_bytes = (experiment / "contract.json").read_bytes()
    if hashlib.sha256(contract_bytes).hexdigest() != result["experiment_contract_sha256"]:
        raise ValueError("Matched-pricing results do not match the declared contract.")
    contract = json.loads(contract_bytes)
    target = contract["target"]["absolute_error_usd"]
    classical = result["classical"]["certified_method"]
    ideal = result["quantum_guarantee_ideal_logical_model"]
    bias = result["quantum_representation"]["continuum_bias_upper_usd"]
    estimation = ideal["estimation_radius_usd"]
    reserve = ideal["numerical_allowance_usd"]
    assert np.isclose(
        bias + estimation + reserve, ideal["combined_radius_usd_using_full_numeric_allowance"]
    )

    fig = plt.figure(figsize=(6.45, 3.75), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[2.5, 1.05])
    ax, bx, cx = (
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[1, :]),
    )
    _panel(ax, "a", "Matched price accuracy")
    window = json.loads((experiment.parent / "contract_checks/results/window.json").read_text())
    if window["source_sha256"] != result["experiment_contract_sha256"]:
        raise ValueError("Check pricing contract for randomized readout")
    one = 24 * np.pi / 2 ** window["bits"]
    assert bias + one + reserve <= window["certificate"]["price_radius_upper"] < target
    assert (
        window["certificate"]["success_floor"] >= 1 - contract["target"]["max_failure_probability"]
    )
    ax.barh(2, classical["error_upper_usd"], height=0.49, color=TEAL)
    for y, cost in [(1, estimation), (0, one)]:
        ax.barh(y, bias, height=0.49, color="#9bbdd1", label="Representation" if y else None)
        ax.barh(y, cost, left=bias, height=0.49, color=BLUE, label="QAE estimation" if y else None)
        ax.barh(
            y,
            reserve,
            left=bias + cost,
            height=0.49,
            color="white",
            edgecolor=GREY,
            hatch="////",
            linewidth=0.65,
            label="Numerical allowance" if y else None,
        )
    ax.axvline(target, color=GREY, lw=0.9, ls="--")
    ax.annotate(
        f"Target ${target:.3f}",
        (target, 2.45),
        xytext=(-4, 1),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=7,
    )
    ax.set(
        yticks=[0, 1, 2],
        yticklabels=["1 shot", "7 shots", "Classical"],
        xlabel="Absolute price-error bound (USD)",
        xlim=(0, 0.0525),
        ylim=(-0.54, 2.95),
        xticks=(0, 0.01, 0.02, 0.03, 0.04, 0.05),
    )
    ax.tick_params(axis="y", length=0)
    ax.legend(ncols=2, loc="upper left", bbox_to_anchor=(0, -0.25), fontsize=6.9)
    ax.grid(axis="x", alpha=0.18)

    _panel(bx, "b", "Warm execution threshold")
    times = np.array(
        [
            1e3 * float(row["seconds"])
            for row in _rows(data / "cpu_timings.csv")
            if row["method"] == "certified_centroids"
        ]
    )
    median = np.median(times)
    assert np.isclose(median * 1e-3, classical["median_time_s"])
    q1, q3 = np.quantile(times, (0.25, 0.75))
    bx.axhspan(q1, q3, color=TEAL, alpha=0.17, label="CPU interquartile range")
    bx.axhline(median, c=TEAL, lw=0.9, ls=":", label="CPU median")
    latency = np.array([0.0, 3.0])
    auxiliary = result["exploratory_clean_auxiliary"]["logical_resources"]
    for resources, style, color, label in (
        (result["logical_resources"], "-", BLUE, "20 qubits"),
        (auxiliary, "--", RED, "21 qubits"),
    ):
        slope = 1e-6 * resources["cx_depth_per_shot"]
        bx.plot(latency, slope * latency, style, c=color, lw=1.25, label=label)
        bx.plot(median / slope, median, "o", c=color, mfc="white", ms=4)
    bx.set(
        xlim=(0, latency[-1]),
        ylim=(0, 8.7),
        xlabel="Assumed CX layer time (ns)",
        ylabel="Time (ms)",
        xticks=(0, 1, 2, 3),
        yticks=(0, 2, 4, 6, 8),
    )
    bx.text(0.09, 0.96, "CX layers only", transform=bx.transAxes, va="top", fontsize=7)
    bx.grid(alpha=0.2)
    bx.legend(loc="upper left", ncols=2, bbox_to_anchor=(0, -0.25), fontsize=6.9)
    snapshot = json.loads((experiment.parent / "contract_checks/results/routing.json").read_text())
    _panel(cx, "c", "Routed circuits on a Brisbane snapshot (model, one shot)")
    for i, (entry, suffix, color) in enumerate(
        zip(snapshot["schedules"], ["", "_clean"], [BLUE, RED], strict=True)
    ):
        for kind, name in [
            ("blocks", "compiled_blocks" + suffix + ".qpy"),
            ("schedule", "execution_schedule" + suffix + ".json"),
        ]:
            if hashlib.sha256((data / name).read_bytes()).hexdigest() != entry[kind + "_sha256"]:
                raise ValueError("Recompute routing for the supplied circuits")
        t = entry["modeled_seconds_per_shot"]
        cx.barh(1 - i, t, color=color, height=0.51)
        cx.text(t + 0.16, 1 - i, f"{t:.2f} s", va="center", fontsize=8)
    cx.set(
        yticks=[0, 1],
        yticklabels=["21 qubits", "20 qubits"],
        xlim=(0, 14),
        xticks=range(0, 15, 2),
        xlabel="Nominal duration along gate dependencies (s)",
        ylim=(-0.55, 1.55),
    )
    cx.tick_params(axis="y", length=0)
    cx.grid(axis="x", alpha=0.18)
    return _save(fig, destination, "publication_matched_pricing")


def render_publication_figures(project: ProjectPaths, *, preview: bool = False):
    """Return figures in memory for notebooks or write vector PDFs."""
    experiments = project.root / "experiments"
    data = experiments / "aligned_evidence" / "results"
    pilot = experiments / "coherent_score_oracle" / "results"
    destination = None if preview else project.figures
    if destination is not None:
        destination.mkdir(parents=True, exist_ok=True)
    settings = {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 8.7,
        "axes.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "axes.axisbelow": True,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
    with mpl.rc_context(settings):
        return {
            "evidence": _evidence(data, destination),
            "grover": _grover(data, destination),
            "channel": _channel(pilot, destination),
            "pricing": _pricing(data, destination),
            "matched_pricing": _matched_pricing(experiments / "matched_pricing", destination),
        }


if __name__ == "__main__":
    render_publication_figures(ProjectPaths.from_root(Path.cwd()))
