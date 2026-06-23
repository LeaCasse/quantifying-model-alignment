from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import factorial
from typing import Callable, Iterable, Mapping, Sequence


@dataclass(frozen=True)
class ShapleyResult:
    values: dict[str, float]
    total: float
    efficiency_error: float


def powerset(items: Sequence[str]) -> list[tuple[str, ...]]:
    out: list[tuple[str, ...]] = []
    for r in range(len(items) + 1):
        out.extend(combinations(items, r))
    return out


def compute_shapley_exact(
    dimensions: Sequence[str],
    value_function: Callable[[frozenset[str]], float],
) -> ShapleyResult:
    """Exact Shapley attribution for a finite alignment-dimension set."""
    dims = tuple(dimensions)
    n = len(dims)
    if n == 0:
        return ShapleyResult({}, 0.0, 0.0)
    phi = {d: 0.0 for d in dims}
    full = frozenset(dims)
    empty = frozenset()
    for d in dims:
        others = [x for x in dims if x != d]
        for subset in powerset(others):
            S = frozenset(subset)
            weight = factorial(len(S)) * factorial(n - len(S) - 1) / factorial(n)
            phi[d] += weight * (value_function(S | {d}) - value_function(S))
    total = value_function(full) - value_function(empty)
    efficiency_error = sum(phi.values()) - total
    return ShapleyResult(phi, total, efficiency_error)


def additive_shapley_from_isolated_fragilities(
    isolated: Mapping[str, float | None],
) -> ShapleyResult:
    """Diagnostic Shapley values under an additive singleton-fragility model.

    This is intentionally conservative: it is used only when the executed audit has
    isolated singleton fragilities but not all subset-alignment costs. Missing
    dimensions are excluded rather than filled with zero.
    """
    finite = {k: float(v) for k, v in isolated.items() if v is not None}
    total = sum(finite.values())
    return ShapleyResult(dict(finite), total, 0.0)
