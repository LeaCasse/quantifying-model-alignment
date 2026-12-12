"""Resolve integer budgets under one fixed simulated law, with joint testing."""

import json
from random import Random

import numpy as np
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeBrisbane
from scipy.stats import binom
from simon import OUT, SEED, affine, circuit

from qmaudit.budgets import Interval, capped_minimum

LABELS = [s for s in range(1, 32) if s.bit_count() <= 2]
PARITY = np.array([[(v & h).bit_count() % 2 for h in LABELS] for v in range(32)], dtype=np.int8)
K = 81
SEEDS = [90021, 112231, 200127]
GROUPS = [4096, 65536, 1048576]
ALPHA = 0.05 / (2 * len(LABELS) * K * len(GROUPS))


def pmf(s, target, engine):
    c = transpile(
        circuit(affine(5, s, Random(SEED))), target, optimization_level=3, seed_transpiler=SEED
    )
    wires = [None] * 5
    for op in c:
        if op.operation.name == "measure":
            wires[c.find_bit(op.clbits[0]).index] = c.find_bit(op.qubits[0]).index
    assign = {
        e["gate_qubits"][0][0]: np.array(e["probabilities"])
        for e in engine.options.noise_model.to_dict()["errors"]
        if e["type"] == "roerror"
    }
    bare = c.remove_final_measurements(inplace=False)
    bare.save_probabilities(wires)
    probs = np.asarray(
        engine.run(bare, shots=1, seed_simulator=229 + s).result().data(0)["probabilities"]
    )
    mat = np.array([[1.0]])
    for w in wires:
        mat = np.kron(assign[w], mat)
    law = probs @ mat
    assert min(law) >= 0 and abs(law.sum() - 1) < 1e-6, (
        s,
        min(law),
        law.sum(),
        probs.sum(),
        mat.sum(axis=1).min(),
    )
    mass = float(law.sum())
    law /= mass
    # Separate direct noisy samples include measurement assignment by Aer itself.
    count = 1 << 17
    obs = engine.run(c, shots=count, seed_simulator=27001 + s).result().get_counts()
    h = np.array([obs.get(format(i, "05b"), 0) for i in range(32)])
    tv = float(np.abs(h / count - law).sum() / 2)
    assert h.sum() == count and tv < 0.02, (s, tv)
    return {
        "period": s,
        "raw_mass": mass,
        "outputs": wires,
        "ecr": c.count_ops()["ecr"],
        "p": law.tolist(),
        "direct": h.tolist(),
        "tv": tv,
    }


def draw(law, s, klist, g, seed):
    # Shared prefixes. All candidate comparisons for one group use the same shots.
    rng = np.random.default_rng(seed)
    hit = np.zeros(K + 1, dtype=np.int64)
    for start in range(0, g, 4096):
        m = min(4096, g - start)
        penalties = np.zeros((m, len(LABELS)), dtype=np.int16)
        sample = rng.choice(32, (max(klist), m), p=law)
        for k, y in enumerate(sample, 1):
            penalties += PARITY[y]
            if k in klist:
                best = penalties.min(1)
                ok = (penalties[:, LABELS.index(s)] == best) & (
                    (penalties == best[:, None]).sum(1) == 1
                )
                hit[k] += ok.sum()
    return hit


def run():
    target = FakeBrisbane()
    engine = AerSimulator.from_backend(
        target, method="density_matrix", max_parallel_threads=2, zero_threshold=1.0e-15
    )
    laws = [pmf(s, target, engine) for s in LABELS]
    events = []
    final = {}
    for step, (g, seed) in enumerate(zip(GROUPS, SEEDS, strict=True)):
        lo = int(binom.ppf(ALPHA, g, 0.95)) - 1
        hi = int(binom.isf(ALPHA, g, 0.95)) + 1
        assert binom.cdf(lo, g, 0.95) <= ALPHA < binom.cdf(lo + 1, g, 0.95)
        assert binom.sf(hi - 1, g, 0.95) <= ALPHA < binom.sf(hi - 2, g, 0.95)
        active = {
            k for k in range(1, K + 1) if not any(final.get((s, k)) == "fail" for s in LABELS)
        }
        for spec in laws:
            s = spec["period"]
            ks = {k for k in active if final.get((s, k), "open") == "open"}
            if not ks:
                continue
            hits = draw(spec["p"], s, ks, g, seed + s)
            for k in sorted(ks):
                v = int(hits[k])
                verdict = "pass" if v >= hi else "fail" if v <= lo else "open"
                events.append(
                    {
                        "step": step,
                        "groups": g,
                        "seed": seed + s,
                        "period": s,
                        "shots": k,
                        "hits": v,
                        "lo": lo,
                        "hi": hi,
                        "verdict": verdict,
                    }
                )
                final[s, k] = verdict
    registry = {}
    for k in range(1, K + 1):
        vv = [final[s, k] for s in LABELS]
        registry[str(k)] = {
            "shots": Interval(k, k),
            "violations": Interval(int("fail" in vv), int(set(vv) != {"pass"})),
        }
    bound = capped_minimum(registry, "shots", {"violations": 0})
    assert bound.witness
    report = {
        "interval": [bound.best.lo, bound.best.hi],
        "maximum_tv": max(x["tv"] for x in laws),
        "simultaneous": 0.95,
        "alpha": ALPHA,
        "tests": len(events),
        "laws": laws,
        "events": events,
    }
    (OUT / "dense_budget.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["interval"], report["maximum_tv"], len(events))
    print([x for x in events if x["step"] == 2][:7])


if __name__ == "__main__":
    run()
