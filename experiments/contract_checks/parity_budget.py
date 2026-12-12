"""Sharp fixed budgets among decoders of independent ideal Simon parities."""

import json
from collections import Counter
from fractions import Fraction
from math import comb
from random import Random

from simon import OUT, N, W, nullspace

GROUPS = 4096
SEED = 25261


def proof():
    total = sum(comb(N, j) for j in range(1, W + 1))
    heavy = total - N - comb(N, 2)
    rivals = (
        sum(comb(N - 3, j) for j in range(W + 1)) - 1 + 3 * sum(comb(N - 3, j) for j in range(W))
    )

    def ambiguous(k):
        return Fraction(rivals, 2**k) - Fraction(comb(rivals, 2), 4**k)

    unique = ambiguous(25)
    bayes = Fraction(heavy, 2 * total) * ambiguous(24)
    fail = Fraction(total - 1, 2**26)
    assert min(unique, bayes) > Fraction(1, 20) > fail
    return {
        "rivals": rivals,
        "heavy": heavy,
        "total": total,
        "ambiguity_25_lower": float(unique),
        "bayes_failure_24_lower": float(bayes),
        "failure_upper": float(fail),
        "unique_minimum": 26,
        "uniform_tie_minimum": 25,
    }


def simulate():
    rng = Random(SEED)
    by = {}
    for weight in range(1, W + 1):
        # Coordinate symmetry permits a representative at each weight.
        s = (1 << weight) - 1
        hist = {k: Counter() for k in (24, 25, 26)}
        for _ in range(GROUPS):
            rows = []
            for _j in range(26):
                y = rng.getrandbits(N - 1) << 1
                rows.append(y | ((y & s).bit_count() % 2))
            assert all((y & s).bit_count() % 2 == 0 for y in rows)
            for k, counts in hist.items():
                span = [0]
                for b in nullspace(rows[:k], N):
                    span.extend([x ^ b for x in span])
                assert s in span
                counts[sum(1 <= x.bit_count() <= W for x in span)] += 1
        by[weight] = {
            k: {
                "histogram": dict(c),
                "unique": c[1] / GROUPS,
                "uniform": sum(v / j for j, v in c.items()) / GROUPS,
            }
            for k, c in hist.items()
        }
    return by


if __name__ == "__main__":
    result = {"proof": proof(), "groups": GROUPS, "seed": SEED, "by_weight": simulate()}
    print(result["proof"])
    (OUT / "parity_budget.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
