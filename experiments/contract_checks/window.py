"""One randomized, cosine-tapered phase readout at the original pricing tolerance."""

import csv
import json
import sys
from math import pi

import numpy as np
from flint import arb, ctx
from hardware import DATA, HERE, LINE, FakeBrisbane, advance, route, timed
from qiskit import QuantumCircuit, qpy, transpile
from qiskit.quantum_info import Statevector

sys.path.insert(0, str(DATA.parent))
import itertools

import quantum as qa

OUT = HERE / "results"
L = 64
BITS = 11
M = 1 << BITS
BASIS = ["rz", "sx", "x", "cx"]
CONTRACT = json.loads((DATA.parent / "contract.json").read_text())
SUMMARY = json.loads((DATA / "summary.json").read_text())
SEED = CONTRACT["validation"]["transpilation_seed"]


def certificate():
    """Lower Riemann sum on each side of the unknown phase. Outward-rounded balls."""
    with ctx.workprec(112):
        x = [(arb(2 * j + 1 - M) / (2 * M)) for j in range(M)]
        a = [arb(2).sqrt() * u.cos_pi() / M for u in x]
        assert (M * sum(v * v for v in a)).contains(1)
        f = [
            sum(v * (2 * r * u / L).cos_pi() for v, u in zip(a, x, strict=True))
            for r in range(1, L + 1)
        ]
        assert f[-1] > 0 and all(left > right for left, right in itertools.pairwise(f))
        p = 2 * sum(v * v for v in f) / L
        rad = 24 * arb.pi() / M
        total = rad + arb("0.006473") + arb("0.001")
        assert p > arb("0.95881664") and rad < arb("0.037") and total < arb("0.04429")
        assert SUMMARY["quantum_representation"]["continuum_bias_upper_usd"] < 0.006473
        return {
            "probability_ball": str(p),
            "edge_ball": str(f[-1]),
            "radius_ball": str(rad),
            "success_floor": 0.9588,
            "price_radius_upper": 0.04429,
            "grid_bounds": [str(v) for v in f],
        }


def init(bits):
    # Two opposite phase ramps are orthogonal on the high bit.
    m = 1 << bits
    q = QuantumCircuit(bits, name="taper")
    top = bits - 1
    q.h(range(bits))
    q.p(pi - pi / m, top)
    for j in range(top):
        q.p(pi * 2**j / m, j)
        q.cp(-2 * pi * 2**j / m, top, j)
    q.h(top)
    q.s(top)
    q.global_phase = pi / (2 * m) - pi / 2
    return q


def shift(bits, r):
    q = QuantumCircuit(bits, name="offset")
    for j in range(bits):
        q.rz(-2 * pi * r * 2**j / (L * 2**bits), j)
    return q


def vectors(bits=BITS):
    k = np.arange(1 << bits)
    return np.sqrt(2 / len(k)) * np.sin(pi * (k + 0.5) / len(k))


def distribution(phi, r, bits=BITS, taper=True):
    k = np.arange(1 << bits)
    init = vectors(bits) if taper else np.ones(len(k)) / np.sqrt(len(k))
    p = sum(
        abs(np.fft.fft(init * np.exp(2j * pi * (z * phi - r / (L * len(k))) * k), norm="ortho"))
        ** 2
        / 2
        for z in (-1, 1)
    )
    return p / p.sum()


def check_readout(blocks, phi):
    # All phase wires, both branches and every offset. No millions-of-gates expansion.
    a = Statevector.from_instruction(blocks[2]).data
    residual = float(np.linalg.norm(a - vectors()))
    assert residual < 1e-11
    iqft = blocks[3].remove_final_measurements(inplace=False)
    tv = []
    for r in range(L):
        p = np.zeros(M)
        for z in (-1, 1):
            v = Statevector(a * np.exp(2j * pi * z * phi * np.arange(M)))
            p += v.evolve(shift(BITS, r)).evolve(iqft).probabilities() / 2
        tv.append(float(np.abs(p - distribution(phi, r)).sum() / 2))
    assert max(tv) < 1e-10
    return residual, max(tv)


def load_variant(clean, tapered=True, r=L - 1):
    suffix = "_clean" if clean else ""
    with (DATA / f"compiled_blocks{suffix}.qpy").open("rb") as f:
        b = qpy.load(f)
    spec = json.loads((DATA / f"execution_schedule{suffix}.json").read_text())
    rows = spec["rows"]
    if tapered:
        b[2] = transpile(init(BITS), basis_gates=BASIS, optimization_level=1, seed_transpiler=SEED)
        b.append(shift(BITS, r))
        rows.insert(-1, {"block": 4, "qubits": rows[1]["qubits"], "repeats": 1})
    return b, rows, spec["qubits"]


def literal(b, phi, clean):
    bits = 3
    r = 37
    small = [*b[:2], init(bits), qa.phase_blocks(bits)[1], shift(bits, r)]
    rows = qa.schedule(9, bits, int(clean))
    rows.insert(-1, {"block": 4, "qubits": rows[1]["qubits"], "repeats": 1})
    width = 9 + int(clean) + bits
    qc = qa.expand(small, rows, width, bits).remove_final_measurements(inplace=False)
    marginal = Statevector.from_instruction(qc).probabilities(qargs=rows[1]["qubits"])
    tv = float(np.abs(distribution(phi, r, bits) - marginal).sum() / 2)
    assert tv < 1e-10
    return tv


def resource(clean, phi, snapshot):
    b, rows, n = load_variant(clean)
    costs = qa.gate_count(b, rows)
    depth = qa.depth(b, rows, n, two_qubit_only=True)
    old = snapshot["schedules"][int(clean)]
    backend = FakeBrisbane()
    # Reuse unchanged blocks under exactly the same routing pass. Route the
    # modified phase preparation and verify all offsets use virtual RZ gates.
    t = np.zeros(n)
    ecr = 0
    for row in rows:
        native, _ = route(b[row["block"]], row["qubits"], n, backend)
        mat = timed(native, backend.target, LINE[:n])
        if row["block"] == 4:
            assert not (set(native.count_ops()) - {"rz"})
            assert np.array_equal(advance(mat, 1, np.arange(n)), np.arange(n))
        t = advance(mat, row["repeats"], t)
        ecr += row["repeats"] * native.count_ops().get("ecr", 0)
    assert all(backend.target["rz"][(i,)].duration == 0 for i in LINE)
    standard = (SUMMARY["exploratory_clean_auxiliary"] if clean else SUMMARY)["logical_resources"]
    assert costs["cx"] == standard["native_gates_per_shot"]["cx"] + b[2].count_ops()["cx"]
    assert sum(row["repeats"] for row in rows if row["block"] == 1) == M - 1
    return {
        "width": n,
        "gates": costs,
        "cx_depth": depth,
        "added_cx": b[2].count_ops()["cx"],
        "controlled_calls": M - 1,
        "original_cx": standard["cx_total_all_shots"],
        "routed_ecr": ecr,
        "routed_seconds": float(max(t) * backend.target.dt),
        "original_ecr": old["ecr_per_shot"],
        "literal_tv": literal(b, phi, clean),
    }


def point(phi, taper, randomize):
    # A numerical diagnostic only. Both branches and the whole price tolerance for estimation.
    probs = []
    for r in range(L) if randomize else [0]:
        diff = 24 * abs(np.sin(pi * (np.arange(M) + r / L) / M) ** 2 - np.sin(pi * phi) ** 2)
        probs.append(float(distribution(phi, r, taper=taper)[diff <= 0.037].sum()))
    return float(np.mean(probs))


def run():
    assert CONTRACT["target"] == {
        "absolute_error_usd": 0.048,
        "max_failure_probability": 0.05,
        "quantum_representation_usd": 0.01,
        "quantum_estimation_usd": 0.037,
        "numerical_and_implementation_usd": 0.001,
    }
    cert = certificate()
    tab = SUMMARY["quantum_representation"]["price_usd"]
    phi = float(np.arcsin(np.sqrt((tab + 18) / 24)) / pi)
    b, _, _ = load_variant(True)
    residual, tv = check_readout(b, phi)
    snapshot = json.loads((OUT / "routing.json").read_text())
    resources = [resource(c, phi, snapshot) for c in (False, True)]
    pts = {}
    for name, x in [("table", phi), ("near_grid", 0.25 + 0.012 / M), ("halfway", 0.25 + 0.5 / M)]:
        pts[name] = {
            "phase": x,
            "plain": point(x, False, False),
            "shift": point(x, False, True),
            "taper": point(x, True, False),
            "both": point(x, True, True),
        }
    # One shot per answer. Uniform offset selected independently of the price.
    rng = np.random.default_rng(88501)
    offsets = rng.integers(0, L, size=10000)
    outcomes = np.empty(len(offsets), int)
    for r in range(L):
        outcomes[offsets == r] = rng.choice(M, size=(offsets == r).sum(), p=distribution(phi, r))
    answer = 24 * np.sin(pi * (outcomes + offsets / L) / M) ** 2 - 18
    lo, hi = SUMMARY["classical"]["verification_only"]["interval_usd"]
    good = np.maximum(abs(answer - lo), abs(answer - hi)) <= 0.048
    with (OUT / "window_draws.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["offset_code", "outcome", "price_usd", "covers_reference"])
        w.writerows(zip(offsets, outcomes, answer, good.astype(int), strict=True))
    result = {
        "offsets": L,
        "bits": BITS,
        "seed": 88501,
        "source_sha256": SUMMARY["experiment_contract_sha256"],
        "certificate": cert,
        "preparation_residual": residual,
        "max_tv": tv,
        "resources": resources,
        "points": pts,
        "draws": len(good),
        "hits": int(good.sum()),
    }
    (OUT / "window.json").write_text(json.dumps(result, indent=2) + "\n")
    print(cert["probability_ball"], tv, resources, pts, int(good.sum()))


if __name__ == "__main__":
    run()
