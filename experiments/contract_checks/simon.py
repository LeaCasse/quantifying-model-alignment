"""Fixed-budget Simon. CPU ports of the two-half construction and affine oracle.
Reference: quantumz-io/quanutm-runtime-disadvantage, SimonSolver at
dddb82e6321fd6fa11619a7dd01c77c8d0a84f03, solver_ones, o_linear and f_linear.
"""

import csv
import json
import platform
from importlib.metadata import version
from itertools import combinations
from math import comb
from pathlib import Path
from random import Random
from time import perf_counter_ns

from hardware import timed
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeBrisbane

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
N, W = 29, 7
SEED = 157
TRIALS = 31


def budget(n, w):
    m = sum(comb(n, i) for i in range(1, w + 1))
    q = 1
    while 20 * (comb(q, 2) + 1) < 19 * m:
        q += 1
    k = (20 * (m - 1) - 1).bit_length()
    return {"periods": m, "classical_floor": q, "ideal_shots": k, "failure_upper": (m - 1) / 2**k}


def nullspace(rows, n):
    """Basis of the kernel over GF(2), packed low bit first."""
    pivots = {}
    for row in rows:
        while row:
            j = row.bit_length() - 1
            if j not in pivots:
                pivots[j] = row
                break
            row ^= pivots[j]
    basis = []
    for i in range(n):
        if i not in pivots:
            v = 1 << i
            for j in sorted(pivots):
                v |= ((v & pivots[j]).bit_count() % 2) << j
            basis.append(v)
    return basis


def decode(rows, n, w):
    span = [0]
    candidate = 0
    for v in nullspace(rows, n):
        new = [u ^ v for u in span]
        for x in new:
            if x.bit_count() <= w:
                if candidate:
                    return 0
                candidate = x
        span += new
    return candidate


def affine(n, s, rng):
    # The larger representative of each pair has pivot bit 1. Outputs are A rep + b.
    while True:
        a = [rng.getrandbits(n) for _ in range(n)]
        if not nullspace(a, n):
            break
    return a, rng.getrandbits(n), s


def oracle(params):
    a, b, s = params
    high = 1 << (s.bit_length() - 1)

    def f(x):
        y = x if x & high else x ^ s
        return sum(((r & y).bit_count() & 1) << j for j, r in enumerate(a)) ^ b

    return f


def affine_solve(f, n):
    offset = f(0)
    cols = [f(1 << j) ^ offset for j in range(n)]
    rows = [sum(((v >> i) & 1) << j for j, v in enumerate(cols)) for i in range(n)]
    basis = nullspace(rows, n)
    return basis[0] if len(basis) == 1 else 0


def half_inputs(n, w):
    k = n // 2
    for start, length, first in [(0, k, 0), (k, n - k, 1)]:
        for i in range(first, min(w, length) + 1):
            for subset in combinations(range(start, start + length), i):
                yield sum(1 << x for x in subset)


def split(f, n, w):
    # Two full batches, shared origin once, no early stop during the queries.
    pairs = [(f(x), x) for x in half_inputs(n, w)]
    seen = {}
    for y, x in pairs:
        if y in seen:
            return seen[y] ^ x, len(pairs)
        seen[y] = x
    raise AssertionError("missing collision")


def circuit(params):
    # Synthesize the exact same truth table. These columns are computed by the
    # oracle provider. Neither solver sees them.
    n = len(params[0])
    f = oracle(params)
    qc = QuantumCircuit(2 * n, n)
    qc.h(range(n))
    qc.barrier()
    off = f(0)
    for i in range(n):
        if off >> i & 1:
            qc.x(n + i)
        col = f(1 << i) ^ off
        for j in range(n):
            if col >> j & 1:
                qc.cx(i, n + j)
    qc.barrier()
    qc.h(range(n))
    qc.measure(range(n), range(n))
    return qc


def trial_set():
    rng = Random(SEED)
    for _ in range(TRIALS + 1):
        while True:
            s = rng.getrandbits(N)
            if 1 <= s.bit_count() <= W:
                break
        yield affine(N, s, rng)


def cpu(params):
    rows = []
    for i, p in enumerate(params):
        f = oracle(p)
        order = ["split", "affine"] if i % 2 else ["affine", "split"]
        record = {"trial": i, "secret": p[-1]}
        for key in order:
            start = perf_counter_ns()
            if key == "split":
                got, calls = split(f, N, W)
            else:
                got, calls = affine_solve(f, N), N + 1
            record[key + "_ns"] = perf_counter_ns() - start
            assert got == p[-1]
            record[key + "_calls"] = calls
            record[key + "_answer"] = got
        if i:
            rows.append(record)
    save("cpu.csv", rows)
    k = next(
        i
        for i in range(1, TRIALS + 1)
        if 20 * sum(comb(TRIALS, j) for j in range(i)) >= 19 * 2**TRIALS
    )
    result = {
        "trials": TRIALS,
        "order": k,
        "iid_coverage": sum(comb(TRIALS, j) for j in range(k)) / 2**TRIALS,
    }
    for key in order:
        ns = sorted(r[key + "_ns"] for r in rows)
        result[key] = {
            "calls": rows[0][key + "_calls"],
            "median_ms": ns[TRIALS // 2] * 1e-6,
            "iid_median_upper_ms": ns[k - 1] * 1e-6,
        }
    return result


def save(name, rows):
    with (OUT / name).open("w", newline="") as h:
        csvfile = csv.DictWriter(h, fieldnames=rows[0])
        csvfile.writeheader()
        csvfile.writerows(rows)


def batch(memory, n, w, truth, k):
    answers = [decode(memory[i : i + k], n, w) for i in range(0, len(memory), k)]
    return {
        "groups": len(answers),
        "success": answers.count(truth),
        "abstain": answers.count(0),
        "wrong": len(answers) - answers.count(truth) - answers.count(0),
    }


def samples(circ, sim, count, seed):
    res = sim.run(circ, shots=count, memory=True, seed_simulator=seed).result()
    return [int(x, 2) for x in res.get_memory()]


def run():
    params = list(trial_set())
    b = budget(N, W)
    k = b["ideal_shots"]
    results = {
        "seed": SEED,
        "n": N,
        "w": W,
        "python": platform.python_version(),
        "versions": {
            name: version(name) for name in ["qiskit", "qiskit-aer", "qiskit-ibm-runtime"]
        },
        "cpu_name": next(
            line.split(":")[-1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if "model name" in line
        )
        if Path("/proc/cpuinfo").exists()
        else platform.processor(),
        "bounds": b,
        "cpu": cpu(params),
    }
    sim = AerSimulator(method="stabilizer", max_parallel_threads=1)
    backend = FakeBrisbane()
    rows = []
    for i, p in enumerate(params[1:], 1):
        qc = circuit(p)
        raw = samples(qc, sim, k * 128, SEED + i)
        assert all((y & p[-1]).bit_count() % 2 == 0 for y in raw)
        row = batch(raw, N, W, p[-1], k)
        assert not row["wrong"]
        rows.append(dict(trial=i, secret=p[-1], **row))
    save("ideal.csv", rows)
    results["ideal"] = {
        key: sum(row[key] for row in rows) for key in ("success", "groups", "abstain", "wrong")
    }
    # Clock only. No physical probability of success follows from this target.
    native = transpile(circuit(params[1]), backend, optimization_level=3, seed_transpiler=SEED)
    t = float(timed(native, backend.target).max() * backend.dt)
    gap = backend.configuration().default_rep_delay
    results["timing"] = {
        "first_secret": params[1][-1],
        "ecr": native.count_ops()["ecr"],
        "model_one_shot_us": t * 1e6,
        "default_gap_us": gap * 1e6,
        "serial_gap_only_ms": (k - 1) * gap * 1e3,
        "model_with_gaps_ms": (k * t + (k - 1) * gap) * 1e3,
        "ratio_upper_iid": results["cpu"]["affine"]["iid_median_upper_ms"] / ((k - 1) * gap * 1e3),
    }
    # Small diagnostic, same public affine family. Freeze the noiseless decoder and budget.
    n, w = 5, 2
    p = affine(n, 5, Random(SEED))
    small = circuit(p)
    k = budget(n, w)["ideal_shots"]
    groups = 512
    native = transpile(small, backend, optimization_level=3, seed_transpiler=SEED)
    noisy = AerSimulator.from_backend(backend, method="density_matrix", max_parallel_threads=2)
    mini = {"n": n, "w": w, "period": 5, "k": k, "ecr": native.count_ops()["ecr"]}
    for name, qc, engine in [("ideal", small, sim), ("snapshot", native, noisy)]:
        raw = samples(qc, engine, k * groups, SEED)
        mini[name] = batch(raw, n, w, 5, k)
        mini[name]["odd"] = sum((y & 5).bit_count() % 2 for y in raw)
    results["mini"] = mini
    (OUT / "simon.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results)


if __name__ == "__main__":
    run()
