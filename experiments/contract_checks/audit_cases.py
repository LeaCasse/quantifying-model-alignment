"""Check both delivery paths, resource ceilings and conditional Simon certificates."""

import json

import numpy as np
from hardware import DATA, HERE, sha
from qiskit import qpy
from qiskit.quantum_info import Statevector

from experiments.matched_pricing.representation import conditional_table
from qmaudit.audit import evaluate_raa_result
from qmaudit.budgets import Interval, capped_minimum
from qmaudit.claims import classify_certification_direction
from qmaudit.enums import BaselineSetScope
from qmaudit.resources import ResourceVector, pareto_relation

OUT = HERE / "results"


def audit(c, q, c_tag, q_tag, full=False):
    scope = (
        BaselineSetScope.COMPLETE_UNDER_DECLARED_MODEL if full else BaselineSetScope.DECLARED_SUBSET
    )
    a = evaluate_raa_result(
        np.array([float(q)]),
        [np.array([float(c)])],
        numerator_evidence=(c_tag,),
        denominator_evidence=q_tag,
        baseline_scope=scope,
    )
    lower = None if a.lower is None else float(a.lower[0])
    u = None if a.upper is None else float(a.upper[0])
    v = classify_certification_direction(
        ratio_lower=lower,
        ratio_upper=u,
        ratio_evidence=a.ratio_evidence,
        baseline_set_scope=a.baseline_scope,
    )
    return {"lower": lower, "upper": u, "verdict": v.value, "scope": scope.value}


def main():
    s = json.loads((OUT / "simon.json").read_text())
    b = s["bounds"]
    verdicts = {
        "published_seconds": audit(0.035, 2, "empirical", "stylized_proxy"),
        "arbitrary_labels_query_class": audit(
            b["classical_floor"], b["ideal_shots"], "lower_bound", "exact", True
        ),
        "affine_query_witness": audit(
            s["cpu"]["affine"]["calls"], b["ideal_shots"], "upper_bound", "exact"
        ),
        "affine_iid_serial_ms": audit(
            s["cpu"]["affine"]["iid_median_upper_ms"],
            s["timing"]["serial_gap_only_ms"],
            "upper_bound",
            "lower_bound",
        ),
    }
    m = json.loads((DATA / "summary.json").read_text())
    r = json.loads((OUT / "routing.json").read_text())
    resources = [m["logical_resources"], m["exploratory_clean_auxiliary"]["logical_resources"]]
    vectors = []
    for index, (record, suffix) in enumerate(zip(r["schedules"], ["", "_clean"], strict=True)):
        assert record["blocks_sha256"] == sha(DATA / f"compiled_blocks{suffix}.qpy")
        assert record["schedule_sha256"] == sha(DATA / f"execution_schedule{suffix}.json")
        a = resources[index]
        vectors.append(
            ResourceVector(
                memory=a["logical_qubits"],
                depth=a["cx_depth_per_shot"],
                gates_2q=a["cx_total_all_shots"],
            )
        )
    costs = {
        str(int(v.memory)): {k: Interval(x, x) for k, x in v.to_dict().items()} for v in vectors
    }
    best = {}
    for width in [19, 20, 21]:
        a = capped_minimum(costs, "depth", {"memory": width})
        best[width] = {"witness": a.witness, "depth": a.best.lo if a.best else None}
    # Vary only the required output. The target state includes phases.
    contract = json.loads((DATA.parent / "contract.json").read_text())
    t = conditional_table(
        contract,
        contract["conditional_rule"]["uniform_intervals_before_inserting_barrier_and_call"],
    )
    weights, h = t.circuit_data()
    a = (h + 18) / 24
    expected = np.sqrt(np.r_[weights * (1 - a), weights * a])
    with (DATA / "compiled_blocks.qpy").open("rb") as f:
        loader = qpy.load(f)[0]
    state = Statevector.from_instruction(loader).data
    residual = float(
        np.linalg.norm(expected - state * np.exp(-1j * np.angle(np.vdot(expected, state))))
    )
    assert residual < 1e-10
    mean = weights @ h
    flag = 24 * np.linalg.norm(state[256:]) ** 2 - 18
    assert abs(mean - flag) < 1e-10
    output = {
        "terms": len(a),
        "weighted_sum_usd": float(mean),
        "flag_check_usd": float(flag),
        "state_l2_residual": residual,
        "loader_qubits": loader.num_qubits,
        "loader_gates": dict(loader.count_ops()),
        "incremental_cx_from_live_state": 0,
    }
    # Fixed starting point: the 256-bin table. Only additive CX counts
    # are partitioned. A preparation nested inside an iterate stays there.
    deliveries = []
    for a, suffix in zip(resources, ["", "_clean"], strict=True):
        with (DATA / f"compiled_blocks{suffix}.qpy").open("rb") as f:
            blocks = qpy.load(f)
        spec = json.loads((DATA / f"execution_schedule{suffix}.json").read_text())
        by_block = [0] * 4
        for row in spec["rows"]:
            idx = row["block"]
            by_block[idx] += blocks[idx].count_ops().get("cx", 0) * row["repeats"] * spec["shots"]
        assert sum(by_block) == a["cx_total_all_shots"] and by_block[2] == 0
        assert by_block[0] == spec["shots"] * loader.count_ops()["cx"]
        deliveries.append(
            {
                "width": spec["qubits"],
                "shots": spec["shots"],
                "cold_table_s": a["cold_table_build_cpu_s"],
                "cold_compile_s": a["cold_circuit_build_and_compile_cpu_s"],
                "initial_preparations_cx": by_block[0],
                "controlled_iterations_cx": by_block[1],
                "fourier_readout_cx": by_block[3],
                "total_cx": sum(by_block),
            }
        )
    output["delivery"] = {
        "scalar_from_table": {"products": len(h), "additions": len(h) - 1, "qae": deliveries},
        "coherent_from_table": {
            "load_cx": loader.count_ops()["cx"],
            "delivery_cx": 0,
            "requires_quantum_operations": True,
            "admissible_classical_only": False,
        },
        "coherent_from_same_live_wires": {"delivery_cx": 0, "prior_load_charged": True},
    }
    result = {
        "output": output,
        "verdicts": verdicts,
        "relation": pareto_relation(*vectors).value,
        "best": best,
    }
    (OUT / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result)


if __name__ == "__main__":
    main()
