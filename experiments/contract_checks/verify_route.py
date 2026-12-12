"""Independent checks for the timing and placement conventions, offline."""

import json

import numpy as np
from hardware import DATA, HERE, LINE, advance, route, timed
from qiskit import QuantumCircuit, qpy
from qiskit.quantum_info import Operator
from qiskit_ibm_runtime.fake_provider import FakeBrisbane


def verify():
    target = FakeBrisbane()
    # Complex unitary with non-nearest-neighbour gates, on a reversed physical line.
    block = QuantumCircuit(4)
    block.h(0)
    block.ry(0.71, 2)
    block.cx(0, 3)
    block.rz(0.41, 1)
    block.cx(3, 1)
    block.cx(2, 0)
    native, swaps = route(block, list(range(4)), 4, target)
    assert swaps > 0
    reduced = QuantumCircuit(4)
    ticks = [0] * 4
    for op in native.data:
        ids = tuple(native.find_bit(q).index for q in op.qubits)
        mapped = [LINE.index(i) for i in ids]
        reduced.append(op.operation, mapped)
        end = max(ticks[i] for i in mapped) + round(
            target.target[op.operation.name][ids].duration / target.dt
        )
        for i in mapped:
            ticks[i] = end
    assert Operator(reduced).equiv(Operator(block))
    assert np.array_equal(advance(timed(native, target.target, LINE[:4]), 1, np.zeros(4)), ticks)
    # Verify an actual controlled iterate by propagating every instruction of
    # a repeated block directly, using an unequal initial clock on each wire.
    report = json.loads((HERE / "results/routing.json").read_text())
    for spec, suffix in zip(report["schedules"], ["", "_clean"], strict=True):
        n = spec["width"]
        with (DATA / f"compiled_blocks{suffix}.qpy").open("rb") as f:
            blocks = qpy.load(f)
        row = spec["blocks"][-2]
        native, _ = route(blocks[1], row["qubits"], n, target)
        assert dict(native.count_ops()) == row["native_counts"]
        v = np.arange(n) * 37
        literal = list(v)
        m = timed(native, target.target, LINE[:n])
        stream = []
        for op in native.data:
            ids = tuple(native.find_bit(q).index for q in op.qubits)
            stream.append(
                (
                    [LINE.index(i) for i in ids],
                    round(target.target[op.operation.name][ids].duration / target.dt),
                )
            )
        for _ in range(17):
            for wires, dt in stream:
                end = max(literal[i] for i in wires) + dt
                for i in wires:
                    literal[i] = end
        assert np.array_equal(advance(m, 17, v), literal)
        print(n, "qubits: 17 literal repetitions agree on every wire.")


if __name__ == "__main__":
    verify()
