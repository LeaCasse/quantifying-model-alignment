"""Audit one minimized coordinate at a time under explicit hard caps."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import inf, isfinite


@dataclass(frozen=True)
class Interval:
    lo: float = 0
    hi: float = inf

    def __post_init__(self):
        if not (isfinite(self.lo) and 0 <= self.lo <= self.hi):
            raise ValueError("Invalid resource interval")


@dataclass(frozen=True)
class Envelope:
    possible: tuple[str, ...]
    guaranteed: tuple[str, ...]
    best: Interval | None
    witness: str | None


def capped_minimum(
    rows: Mapping[str, Mapping[str, Interval]], objective: str, caps: Mapping[str, float]
) -> Envelope:
    """All rows must refer to the same task and units. Missing means unknown.
    best=None means proven infeasible. A finite upper needs a guaranteed witness.
    """
    if not rows or not objective or objective in caps:
        raise ValueError("Choose one objective and separate constraints")
    if any(not isfinite(c) or c < 0 for c in caps.values()):
        raise ValueError("Use finite nonnegative caps")
    possible = []
    guaranteed = []
    for name, row in rows.items():
        if all(row.get(k, Interval()).lo <= v for k, v in caps.items()):
            possible.append(name)
        if all(row.get(k, Interval()).hi <= v for k, v in caps.items()):
            guaranteed.append(name)
    if not possible:
        return Envelope((), (), None, None)
    lower = min(rows[k].get(objective, Interval()).lo for k in possible)
    upper, witness = min(
        ((rows[k].get(objective, Interval()).hi, k) for k in guaranteed), default=(inf, None)
    )
    return Envelope(
        tuple(possible),
        tuple(guaranteed),
        Interval(lower, upper),
        witness if isfinite(upper) else None,
    )
