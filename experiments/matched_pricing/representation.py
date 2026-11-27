"""Certified Gaussian integration for the fixed three-date pricing contract."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from flint import arb, ctx


@dataclass(frozen=True)
class ConditionalTable:
    weights: tuple[arb, ...]
    payoffs: tuple[arb, ...]
    expected_value: arb
    representation_error: arb

    def circuit_data(self) -> tuple[np.ndarray, np.ndarray]:
        probabilities = np.array([float(value) for value in self.weights])
        return probabilities / probabilities.sum(), np.array(
            [float(value) for value in self.payoffs]
        )


def _decimal(value) -> arb:
    return arb(str(value))


def _normal_left(z: arb) -> arb:
    return (-z / arb(2).sqrt()).erfc() / 2


def _normal_density(z: arb) -> arb:
    return (-(z**2) / 2).exp() / (2 * arb.pi()).sqrt()


def _upper(value: arb) -> float:
    """Round the displayed float outward, including Python's conversion."""
    return float(np.nextafter(float(value.upper()), np.inf))


def enclosure(center: arb, radius: arb) -> tuple[float, float]:
    lo = float(np.nextafter(float((center - radius).lower()), -np.inf))
    hi = _upper(center + radius)
    return lo, hi


def conditional_table(contract: dict, intervals: int) -> ConditionalTable:
    """Integrate a piecewise smooth conditional payoff by bin centroids.

    Arb encloses the Gaussian bin masses, centroid payoff and curvature bound.
    On a smooth bin, its first moment about the centroid vanishes exactly.
    """
    with ctx.workprec(160):
        return _conditional_table(contract, intervals)


def _conditional_table(contract: dict, intervals: int) -> ConditionalTable:
    market, payoff = contract["market"], contract["payoff"]
    rule = contract["conditional_rule"]
    rate = _decimal(market["annual_rate"])
    sigma = _decimal(market["annual_volatility"])
    drift = rate - sigma**2 / 2
    call = _decimal(payoff["autocall_price"]).log()
    barrier = _decimal(payoff["knock_in_price"]).log()
    strike = _decimal(payoff["put_strike"])
    assert (
        market["initial_price"] == 1.0 and market["observation_years"] == [1, 2, 3] and strike == 1
    )
    mu_two = 2 * drift
    sigma_two = sigma * arb(2).sqrt()
    sigma_bridge = sigma / arb(2).sqrt()
    coupons = [
        _decimal(payoff["annual_coupon_step_usd"]) * year * (-rate * year).exp()
        for year in (1, 2, 3)
    ]
    notional = _decimal(payoff["put_notional_usd"]) * (-3 * rate).exp()

    # For a Gaussian convolution of a [0,1]-valued function whose mean
    # changes at rate a, |g'| <= |a|/(2*sigma) and |g''| <= a²/(2*sigma²).
    bridge_scale, third_scale = 1 / (2 * sigma_bridge), 1 / sigma
    product_curvature = (bridge_scale**2 + third_scale**2 + bridge_scale * third_scale) / 2
    curvature = (coupons[0] + coupons[1]) * bridge_scale**2 / 2 + (
        coupons[2] + 2 * notional
    ) * product_curvature
    declared = _decimal(rule["max_abs_conditional_curvature_usd"])
    assert curvature < declared

    def loss(x: arb, threshold: arb) -> arb:
        """Mean of (1-exp(X3)) restricted to X3 below a nonpositive threshold."""
        mean = x + drift
        z = (threshold - mean) / sigma
        return _normal_left(z) - (mean + sigma**2 / 2).exp() * _normal_left(z - sigma)

    def conditional(x: arb, region: int) -> arb:
        no_first_call = _normal_left((call - x / 2) / sigma_bridge)
        value = coupons[0] * (1 - no_first_call)
        if region == 2:
            return value + coupons[1] * no_first_call
        last_call = _normal_left((x + drift - call) / sigma)
        if region == 0:
            redemption_loss = no_first_call * loss(x, arb(0))
        else:
            early_barrier = _normal_left((barrier - x / 2) / sigma_bridge)
            redemption_loss = early_barrier * loss(x, arb(0)) + (
                no_first_call - early_barrier
            ) * loss(x, barrier)
        return value + coupons[2] * no_first_call * last_call - notional * redemption_loss

    lo, hi = map(_decimal, rule["central_log_price_range"])
    edges = sorted(
        [lo + (hi - lo) * i / intervals for i in range(intervals + 1)] + [barrier, call], key=float
    )
    barrier_index = next(i for i, edge in enumerate(edges) if edge is barrier)
    call_index = next(i for i, edge in enumerate(edges) if edge is call)
    tails = [_normal_left((lo - mu_two) / sigma_two), _normal_left((mu_two - hi) / sigma_two)]
    tail_payoff = _decimal(rule["tail_representative_payoff_usd"])
    payoff_floor = _decimal(payoff["normalization_floor_usd"])
    payoff_ceiling = _decimal(payoff["normalization_ceiling_usd"])
    assert payoff_floor <= tail_payoff <= payoff_ceiling
    tail_error = (payoff_ceiling - payoff_floor) * sum(tails)
    weights, values = [tails[0]], [tail_payoff]
    moment_upper = arb(0)
    for i, (left, right) in enumerate(pairwise(edges)):
        assert left < right
        z_left, z_right = (left - mu_two) / sigma_two, (right - mu_two) / sigma_two
        mass = _normal_left(z_right) - _normal_left(z_left)
        centroid = mu_two + sigma_two * (_normal_density(z_left) - _normal_density(z_right)) / mass
        region = int(i >= barrier_index) + int(i >= call_index)
        weights.append(mass)
        values.append(conditional(centroid, region))
        distance = (
            left - mu_two if left > mu_two else (mu_two - right if right < mu_two else arb(0))
        )
        density_upper = _normal_density(distance / sigma_two) / sigma_two
        # The weighted centroid minimizes the second moment. The moment
        # about the ordinary midpoint is at most f_max * width³ / 12.
        moment_upper += density_upper * (right - left) ** 3 / 12
    weights.append(tails[1])
    values.append(tail_payoff)
    expectation = sum(weight * value for weight, value in zip(weights, values, strict=True))
    return ConditionalTable(
        tuple(weights), tuple(values), expectation, tail_error + declared * moment_upper / 2
    )
