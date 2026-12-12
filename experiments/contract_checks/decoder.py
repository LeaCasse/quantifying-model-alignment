"""A separate small-instance diagnostic. Fixed budgets, shared prefixes, ties fail."""

from random import Random

import numpy as np
from check_budget import summarize
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeBrisbane
from simon import SEED, affine, circuit, samples, save

BUDGETS = (9, 27, 81, 243)
GROUPS = 512


def compare(memory, allowed, s, k):
    odd = np.array([[(v & h).bit_count() % 2 for h in allowed] for v in range(32)])
    violations = odd[memory[:, :k]].sum(axis=1)
    minimum = violations.min(axis=1)
    unique = (violations == minimum[:, None]).sum(axis=1) == 1
    correct = unique & (violations[:, allowed.index(s)] == minimum)
    strict = correct & (minimum == 0)
    return {
        "shots": k,
        "groups": GROUPS,
        "strict": int(strict.sum()),
        "soft": int(correct.sum()),
        "tied": int((~unique).sum()),
        "wrong": int((unique & ~correct).sum()),
    }


def run(seed, suffix):
    target = FakeBrisbane()
    engine = AerSimulator.from_backend(target, method="density_matrix", max_parallel_threads=2)
    allowed = [s for s in range(1, 32) if s.bit_count() <= 2]
    rows = []
    for s in allowed:
        # Keep invertible factor and offset fixed to isolate changes of the period.
        p = affine(5, s, Random(SEED))
        q = transpile(circuit(p), target, optimization_level=3, seed_transpiler=SEED)
        memory = np.array(samples(q, engine, GROUPS * max(BUDGETS), seed + s)).reshape(GROUPS, -1)
        for k in BUDGETS:
            rows.append(dict(period=s, ecr=q.count_ops()["ecr"], **compare(memory, allowed, s, k)))
        print(rows[-1], flush=True)
    save(f"decoder{suffix}.csv", rows)
    summarize(suffix)


if __name__ == "__main__":
    run(8603, "")
    run(45109, "_holdout")
