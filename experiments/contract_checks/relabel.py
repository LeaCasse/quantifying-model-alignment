"""Preserve equality of labels while hiding affine structure, with no lookup table."""

from random import Random

from simon import N, W, affine_solve, oracle, save, split, trial_set


def permutation(seed):
    # Composition of reversible Toffoli maps. Each gate is its own inverse.
    rng = Random(seed)
    gates = [tuple(1 << j for j in rng.sample(range(N), 3)) for _ in range(90)]

    def apply(y):
        for a, b, c in gates:
            if y & a and y & b:
                y ^= c
        return y

    return apply


def run():
    rows = []
    for i, params in enumerate(list(trial_set())[1:], 1):
        f = oracle(params)
        g = permutation(i + 3000)

        def h(x, f=f, g=g):
            return g(f(x))

        # Supply an explicit failure of the affine parallelogram identity.
        witness = next(
            (x, y)
            for x in [1 << j for j in range(N)]
            for y in [1 << j for j in range(N)]
            if h(x) ^ h(y) ^ h(0) ^ h(x ^ y)
        )
        a = affine_solve(h, N)
        b, _ = split(h, N, W)
        assert b == params[2]
        rows.append(
            {
                "trial": i,
                "period": b,
                "nonlinear_x": witness[0],
                "nonlinear_y": witness[1],
                "affine_guess": a,
                "affine_correct": int(a == b),
            }
        )
    save("relabel.csv", rows)
    print(sum(r["affine_correct"] for r in rows), len(rows))


if __name__ == "__main__":
    run()
