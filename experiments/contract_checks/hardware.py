"""Offline schedules on the static Brisbane target. No execution or accuracy inference."""

import hashlib
import itertools
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, qpy, transpile
from qiskit.transpiler import CouplingMap
from qiskit_ibm_runtime.fake_provider import FakeBrisbane

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "matched_pricing/results"
SEED = 173
# One connected line, identical first 20 positions. Routing never borrows a spare.
LINE = [13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 14, 18, 19, 20, 21, 22, 23]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def timed(circuit, target, wires=None):
    """Integer sample ticks. Disjoint instructions may overlap. No forced barriers."""
    if wires is None:
        wires = list(range(circuit.num_qubits))
    mat = np.full((len(wires), len(wires)), -np.inf)
    np.fill_diagonal(mat, 0)
    local = {w: i for i, w in enumerate(wires)}
    for inst in circuit.data:
        ids = tuple(circuit.find_bit(q).index for q in inst.qubits)
        idx = [local[i] for i in ids]
        if inst.operation.name == "barrier":
            ticks = 0
        else:
            t = target[inst.operation.name][ids].duration / target.dt
            ticks = round(t)
            assert abs(t - ticks) < 1e-6
        mat[idx] = mat[idx].max(axis=0) + ticks
    return mat


def advance(mat, steps, vec):
    while steps:
        if steps & 1:
            vec = (mat + vec[None, :]).max(axis=1)
        steps //= 2
        if steps:
            mat = (mat[:, :, None] + mat[None, :, :]).max(axis=1)
    return vec


def route(block, ids, n, backend):
    embedded = QuantumCircuit(n, block.num_clbits)
    embedded.compose(block, ids, inplace=True)
    # Keep swaps explicit. Undo the complete swap sequence to restore the placement.
    circ = transpile(
        embedded,
        coupling_map=CouplingMap.from_line(n),
        initial_layout=list(range(n)),
        routing_method="sabre",
        optimization_level=0,
        seed_transpiler=SEED,
    )
    swaps = [
        tuple(circ.find_bit(q).index for q in inst.qubits)
        for inst in circ.data
        if inst.operation.name == "swap"
    ]
    perm = list(range(n))
    for a, b in swaps:
        perm[a], perm[b] = perm[b], perm[a]
    assert [perm.index(i) for i in range(n)] == circ.layout.final_index_layout()
    # Readout is terminal. No placement needs to be restored after measurement.
    if not block.num_clbits:
        for a, b in reversed(swaps):
            circ.swap(a, b)
    native = transpile(
        circ,
        backend,
        initial_layout=LINE[:n],
        routing_method="none",
        optimization_level=0,
        seed_transpiler=SEED,
    )
    assert native.layout.final_index_layout() == LINE[:n]
    return native, len(swaps)


def evaluate(suffix, backend):
    file = DATA / f"compiled_blocks{suffix}.qpy"
    schedule = DATA / f"execution_schedule{suffix}.json"
    with file.open("rb") as f:
        blocks = qpy.load(f)
    spec = json.loads(schedule.read_text())
    n = spec["qubits"]
    vec = np.zeros(n)
    rows = []
    for row in spec["rows"]:
        block = blocks[row["block"]]
        native, swaps = route(block, row["qubits"], n, backend)
        mat = timed(native, backend.target, LINE[:n])
        count = row["repeats"]
        if count <= 16:
            manual = vec.copy()
            for _ in range(count):
                manual = (mat + manual[None, :]).max(axis=1)
            assert np.array_equal(manual, advance(mat, count, vec))
        vec = advance(mat, count, vec)
        rows.append(
            dict(
                **row,
                forward_swaps=swaps,
                native_counts=dict(native.count_ops()),
                finish_ticks=int(max(vec)),
            )
        )
    return {
        "width": n,
        "physical_line": LINE[:n],
        "blocks_sha256": sha(file),
        "schedule_sha256": sha(schedule),
        "blocks": rows,
        "ecr_per_shot": sum(r["native_counts"].get("ecr", 0) * r["repeats"] for r in rows),
        "modeled_seconds_per_shot": float(max(vec) * backend.dt),
        "shots": spec["shots"],
    }


if __name__ == "__main__":
    backend = FakeBrisbane()
    assert not backend.properties().faulty_qubits()
    assert all(backend.coupling_map.distance(a, b) == 1 for a, b in itertools.pairwise(LINE))
    times = [prop.duration * 1e9 for prop in backend.target["ecr"].values()]
    result = {
        "target": backend.name,
        "as_of": backend.properties().last_update_date.isoformat(),
        "runtime": version("qiskit-ibm-runtime"),
        "qiskit": version("qiskit"),
        "dt_s": backend.dt,
        "seed": SEED,
        "nominal_ecr_ns": np.quantile(times, [0, 0.5, 1]).tolist(),
        "edges": len(times),
        "model": "ASAP dependencies, nominal durations, no reset, delay or control overhead",
        "schedules": [evaluate(s, backend) for s in ("", "_clean")],
    }
    (HERE / "results/routing.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        [
            (a["width"], a["ecr_per_shot"], a["modeled_seconds_per_shot"])
            for a in result["schedules"]
        ]
    )
