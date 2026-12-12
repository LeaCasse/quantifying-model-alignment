"""Model sensitivity of the four pricing schedules in Microsoft QDK QRE."""

import os

os.environ["QDK_PYTHON_TELEMETRY"] = "none"
import json
import re
from importlib.metadata import version
from math import pi

import numpy as np
from hardware import advance
from qdk import qre
from qdk.qre import instruction_ids as ids
from qdk.qre import models
from qdk.qre.application import TraceApplication
from window import OUT, load_variant

from qmaudit.budgets import Interval, capped_minimum

BUDGET = 0.005
DISTANCES = list(range(3, 34, 2))
PRECISION = list(range(20, 33))
MODELS = [0.001, 0.0001]


def account(blocks, rows, width):
    # Max-plus recurrence for the critical path of arbitrary rotations.
    # Multiple copies of a multi-gate block must act in their actual order.
    depths = np.zeros(width)
    t = rot = meas = cx = 0
    drift = 0.0
    for row in rows:
        block = blocks[row["block"]]
        r = row["repeats"]
        a = np.full((width, width), -np.inf)
        np.fill_diagonal(a, 0)
        for inst in block:
            wires = [row["qubits"][block.find_bit(q).index] for q in inst.qubits]
            name = inst.operation.name
            weight = 0
            if name == "rz":
                theta = float(inst.operation.params[0])
                m = round(theta * 4 / pi)
                delta = abs(theta - m * (pi / 4))
                # Charge all offset slots as general rotations, independent of the random seed.
                if delta < 1e-14 and row["block"] != 4:
                    drift += r * (delta + abs(m) * 1.0e-16) / 2
                    t += (m % 2) * r
                else:
                    rot += r
                    weight = 1
            elif name == "measure":
                meas += r
            elif name == "cx":
                cx += r
            elif name not in {"sx", "x"}:
                raise ValueError(name)
            a[wires] = a[wires].max(axis=0) + weight
        depths = advance(a, r, depths)
    return {
        "width": width,
        "rotations": rot,
        "rotation_depth": int(depths.max()),
        "t": t,
        "measurements": meas,
        "cx": cx,
        "snap_indicator": drift,
    }


def trace_for(c):
    # QRE's PSSPC transform uses exactly these sufficient statistics. This
    # compressed trace is an estimator input, never a computational replacement.
    trace = qre.Trace(c["width"])
    depth = c["rotation_depth"]
    n = c["rotations"]
    for i in range(c["width"]):
        if n == 0:
            break
        count = min(depth, n)
        trace.add_block(count).add_operation(ids.RZ, [i], [0.12])
        n -= count
    assert n == 0
    trace.add_block(c["t"]).add_operation(ids.T, [0])
    trace.add_block(c["measurements"]).add_operation(ids.MEAS_Z, [0])
    for prec in (20, 24, 32):
        u = qre.PSSPC(num_ts_per_rotation=prec).transform(trace)
        assert u.resource_states[ids.T] == prec * c["rotations"] + c["t"]
        assert (
            sum(u.gate_counts.values())
            == c["t"] + c["measurements"] + c["rotations"] + prec * depth
        )
        assert np.isclose(
            u.base_error, c["rotations"] * 2 ** ((4.86 - prec) / 0.53), rtol=1.0e-10, atol=1.0e-13
        )
    return trace


def estimate(trace, error_rate, shots):
    # One physical allocation reused for all serial shots. Sum error allowances.
    arch = models.GateBased(error_rate=error_rate, gate_time=50, measurement_time=100)
    isa = models.SurfaceCode.q(distance=DISTANCES) * models.Litinski19Factory.q()
    query = qre.PSSPC.q(num_ts_per_rotation=PRECISION) * qre.LatticeSurgery.q()
    answers = qre.estimate(
        TraceApplication(trace),
        arch,
        isa,
        query,
        max_error=BUDGET / shots,
        composition=qre.ErrorComposition.UnionBound,
        use_graph=False,
    )
    grid = []
    for a in answers:
        props = {qre.property_name(k): v for k, v in a.properties.items()}
        grid.append(
            {
                "physical": a.qubits,
                "serial_ns": a.runtime * shots,
                "model_error": a.error * shots,
                "compute": props["PHYSICAL_COMPUTE_QUBITS"],
                "factory": props["PHYSICAL_FACTORY_QUBITS"],
                "ts_per_r": props["NUM_TS_PER_ROTATION"],
                "distance": int(re.search(r"distance=(\d+)", str(a.source)).group(1)),
            }
        )
    assert grid and max(g["model_error"] for g in grid) <= BUDGET
    return sorted(grid, key=lambda r: (r["physical"], r["serial_ns"]))


def run():
    assert version("qdk") == "1.35.0"
    configs = []
    for clean in (False, True):
        for tapered in (False, True):
            c = account(*load_variant(clean, tapered))
            assert c["snap_indicator"] < 1e-7
            t = trace_for(c)
            shots = 1 if tapered else 7
            for rate in MODELS:
                frontier = estimate(t, rate, shots)
                row = {"counts": c, "shots": shots, "physical_error": rate, "frontier": frontier}
                print(c, shots, rate, len(frontier), frontier[0], frontier[-1], flush=True)
                configs.append(row)
    caps = {}
    for rate in MODELS:
        candidates = {}
        for d in configs:
            if d["physical_error"] != rate:
                continue
            for i, rec in enumerate(d["frontier"]):
                name = f"{d['counts']['width']}q_{d['shots']}shot_{i}"
                candidates[name] = {k: Interval(rec[k], rec[k]) for k in ("physical", "serial_ns")}
        caps[rate] = {}
        for cap in (50000, 100000, 140000, 150000, 200000, 300000, 500000, 1000000):
            best = capped_minimum(candidates, "serial_ns", {"physical": cap})
            caps[rate][cap] = {"witness": best.witness, "ns": best.best.lo if best.best else None}
    (OUT / "fault_tolerant.json").write_text(
        json.dumps(
            {
                "qdk": version("qdk"),
                "gate_ns": 50,
                "measure_ns": 100,
                "distances": DISTANCES,
                "t_per_rotation": PRECISION,
                "answer_budget": BUDGET,
                "runs": configs,
                "caps": caps,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    run()
