"""Classical error enclosure for a declared instantiation of Algorithm A.1.

The transition bounds are analytic in real arithmetic. This implementation
uses float64 evaluations of the Gaussian CDF and ordinary floating-point sums.
"""

from __future__ import annotations

from itertools import pairwise
from math import ceil, log, sqrt
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

from experiments.aligned_evidence.run import HERE, write_csv

RATE = 0.03
VOLATILITY = 0.25
CALL = log(1.1)
BARRIER = log(0.7)
NOTIONAL = 18.0
FLOOR, CEILING = -NOTIONAL, 6.0
PAYOFF_SPAN = CEILING - FLOOR
TOLERANCE = 0.002 * PAYOFF_SPAN
ALPHA = 0.05
DRIFT = RATE - VOLATILITY**2 / 2


def normal_bin_mass(edges, means):
    """Return masses of log-price cells given the previous log price."""
    z = (edges - means[..., None]) / VOLATILITY
    left, right = z[..., :-1], z[..., 1:]
    return np.where(left > 0, ndtr(-left) - ndtr(-right), ndtr(right) - ndtr(left))


def continuation_bounds(probabilities, bounds):
    """Assign all uncertified probability mass to the global payoff bounds."""
    lower, upper = bounds
    return np.array(
        [FLOOR + probabilities @ (lower - FLOOR), CEILING - probabilities @ (CEILING - upper)]
    )


def value_bounds(n):
    edges = np.unique(np.r_[np.linspace(-3, 3, n + 1), BARRIER, 0.0, CALL])
    left, right = edges[:-1], edges[1:]
    centers = (left + right) / 2
    called, breached = centers >= CALL, centers < BARRIER

    put = NOTIONAL * np.expm1(np.minimum(np.array([left, right]), 0)) * np.exp(-3 * RATE)
    values = np.stack((np.where(breached, put, 0.0), put), axis=-1)
    values[:, called] = 6 * np.exp(-3 * RATE)

    for year in (2, 1):
        updated = np.empty_like(values)
        for start in range(0, len(left), 128):
            chunk = slice(start, start + 128)
            # Gaussian bin mass is unimodal in the conditional mean. Its
            # minimum on the entire parent cell is attained at an endpoint.
            probability_lower = np.minimum(
                normal_bin_mass(edges, left[chunk] + DRIFT),
                normal_bin_mass(edges, right[chunk] + DRIFT),
            )
            updated[:, chunk] = continuation_bounds(probability_lower, values)
        updated[:, breached, 0] = updated[:, breached, 1]
        updated[:, called] = 2 * year * np.exp(-year * RATE)
        values = updated

    bounds = continuation_bounds(normal_bin_mass(edges, np.array(DRIFT)), values[:, :, 0])
    return bounds, len(left)


def discounted_payoff(log_paths):
    """Pay the first call, or the annual knock-in put at maturity."""
    eligible = log_paths >= CALL
    first_call = eligible.argmax(axis=1) + 1
    knocked_in = (log_paths < BARRIER).any(axis=1)
    last = log_paths[:, -1]
    put = np.where(knocked_in, NOTIONAL * np.expm1(np.minimum(last, 0.0)), 0.0)
    return np.where(
        eligible.any(axis=1), 2 * first_call * np.exp(-RATE * first_call), put * np.exp(-3 * RATE)
    )


def conditional_price(tolerance):
    """Reduce the continuous-state expectation to 1D integrals over year two."""
    sd_two = sqrt(2) * VOLATILITY
    sd_bridge = VOLATILITY / sqrt(2)

    def density(x):
        z = (x - 2 * DRIFT) / sd_two
        return np.exp(-0.5 * z**2) / (sqrt(2 * np.pi) * sd_two)

    def first_below(x, threshold):
        return ndtr((threshold - x / 2) / sd_bridge)

    def third_above(x):
        return ndtr((x + DRIFT - CALL) / VOLATILITY)

    def put_moment(x, threshold):
        mean = x + DRIFT
        z = (threshold - mean) / VOLATILITY
        return np.exp(mean + VOLATILITY**2 / 2) * ndtr(z - VOLATILITY) - ndtr(z)

    def put_with_earlier_barrier(x):
        return first_below(x, CALL) * put_moment(x, 0)

    def put_without_year_two_barrier(x):
        first_hit = first_below(x, BARRIER)
        first_clear = first_below(x, CALL) - first_hit
        return first_hit * put_moment(x, 0) + first_clear * put_moment(x, BARRIER)

    terms = [
        (4 * np.exp(-2 * RATE), lambda x: first_below(x, CALL), CALL, np.inf),
        (6 * np.exp(-3 * RATE), lambda x: first_below(x, CALL) * third_above(x), -np.inf, CALL),
        (NOTIONAL * np.exp(-3 * RATE), put_with_earlier_barrier, -np.inf, BARRIER),
        (NOTIONAL * np.exp(-3 * RATE), put_without_year_two_barrier, BARRIER, CALL),
    ]
    price = 2 * np.exp(-RATE) * ndtr((DRIFT - CALL) / VOLATILITY)
    estimated_error = 0.0
    for coefficient, integrand, left, right in terms:
        value, error = quad(
            lambda x, integrand: density(x) * integrand(x),
            left,
            right,
            args=(integrand,),
            epsabs=tolerance,
            epsrel=tolerance,
        )
        price += coefficient * value
        estimated_error += coefficient * error
    return float(price), float(estimated_error)


def enclosure_experiment(out):
    # Check the contract independently of the integration routine.
    paths = np.log([[0.6, 1.2, 0.5], [0.6, 0.8, 0.9], [0.8, 0.8, 0.9], [1.2, 1.3, 1.4]])
    np.testing.assert_allclose(
        discounted_payoff(paths),
        [4 * np.exp(-2 * RATE), -1.8 * np.exp(-3 * RATE), 0, 2 * np.exp(-RATE)],
    )
    rows = []
    for n in (64, 128, 256, 512, 1024, 2048, 4096):
        start = perf_counter()
        (lower, upper), cells = value_bounds(n)
        elapsed = perf_counter() - start
        rows.append(
            {
                "price_cells": cells,
                "lower_usd": float(lower),
                "upper_usd": float(upper),
                "normalized_radius": float((upper - lower) / (2 * PAYOFF_SPAN)),
                "wall_s": elapsed,
            }
        )
    assert all(
        a["lower_usd"] <= b["lower_usd"] <= b["upper_usd"] <= a["upper_usd"]
        for a, b in pairwise(rows)
    )

    quadrature = []
    for tolerance in (1e-5, 1e-8, 1e-11):
        start = perf_counter()
        price, estimated_error = conditional_price(tolerance)
        elapsed = perf_counter() - start
        assert rows[-1]["lower_usd"] < price < rows[-1]["upper_usd"]
        quadrature.append(
            {
                "quad_tolerance": tolerance,
                "estimate_usd": price,
                "quad_error_estimate_usd": estimated_error,
                "wall_s": elapsed,
            }
        )
    assert abs(quadrature[-1]["estimate_usd"] - quadrature[-2]["estimate_usd"]) < 1e-6

    paths_required = ceil(log(2 / ALPHA) * PAYOFF_SPAN**2 / (2 * TOLERANCE**2))
    radius = PAYOFF_SPAN * sqrt(log(2 / ALPHA) / (2 * paths_required))
    simulations = []
    for seed in (314, 159, 265):
        start = perf_counter()
        random = np.random.default_rng(seed)
        log_paths = (DRIFT + VOLATILITY * random.standard_normal((paths_required, 3))).cumsum(1)
        payoffs = discounted_payoff(log_paths)
        assert (payoffs >= FLOOR).all() and (payoffs <= CEILING).all()
        estimate = float(payoffs.mean())
        elapsed = perf_counter() - start
        simulations.append(
            {
                "seed": seed,
                "paths": paths_required,
                "estimate_usd": estimate,
                "hoeffding_lower_usd": estimate - radius,
                "hoeffding_upper_usd": estimate + radius,
                "wall_s": elapsed,
            }
        )

    plot_enclosure(out, rows)
    write_csv(out / "price_enclosure.csv", rows)
    write_csv(out / "price_mc.csv", simulations)
    write_csv(out / "price_quadrature.csv", quadrature)
    return rows, simulations, quadrature


def plot_enclosure(out, rows):
    fig, ax = plt.subplots(figsize=(8.4, 3.5), layout="constrained")
    ax.loglog(
        [r["price_cells"] for r in rows],
        [r["normalized_radius"] for r in rows],
        "o-",
        color="#075985",
        label="Deterministic enclosure (ideal arithmetic)",
    )
    ax.axhline(TOLERANCE / PAYOFF_SPAN, color="#9f1239", ls="--", label="Declared tolerance")
    ax.set(xlabel="Log-price cells", ylabel="Interval radius / payoff span")
    ax.grid(alpha=0.18)
    ax.legend(frameon=False)
    fig.savefig(out / "price_enclosure.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    destination = HERE / "results"
    destination.mkdir(exist_ok=True)
    enclosures, mc, quadrature = enclosure_experiment(destination)
    print(enclosures[-1])
    print(mc)
    print(quadrature[-1])
