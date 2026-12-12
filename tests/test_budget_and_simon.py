"""Cross-check released evidence without depending on optional simulator packages."""

import csv
import json
from itertools import product
from math import comb, inf
from pathlib import Path
from statistics import median

import pytest

from qmaudit.budgets import Interval, capped_minimum

DATA = Path(__file__).resolve().parents[1] / "experiments" / "contract_checks" / "results"


def read(name):
    return json.loads((DATA / f"{name}.json").read_text())


def rows(name):
    with (DATA / f"{name}.csv").open() as f:
        return [{k: int(v) for k, v in row.items()} for row in csv.DictReader(f)]


def test_caps_are_joint_and_missing_is_unknown():
    a = {"latency": Interval(1, 2), "joules": Interval(2, 2)}
    b = {"latency": Interval(1, 4), "bytes": Interval(1, 1)}
    r = capped_minimum({"a": a, "b": b}, "latency", {"joules": 3, "bytes": 3})
    assert r.possible == ("a", "b") and not r.guaranteed
    assert r.best == Interval(1, inf) and r.witness is None
    assert capped_minimum({"a": a}, "latency", {"joules": 1}).best is None
    assert capped_minimum({"a": a}, "latency", {"joules": 2}).witness == "a"
    with pytest.raises(ValueError):
        capped_minimum({"a": a}, "latency", {"latency": 1})
    with pytest.raises(ValueError):
        Interval(3, 2)


def test_caps_grid_exhaustive():
    options = [(1, 1), (1, 3), (3, 3)]
    for caps in product(options, repeat=3):
        data = {
            str(i): {"x": Interval(i + 1, i + 2), "y": Interval(*cap)} for i, cap in enumerate(caps)
        }
        audit = capped_minimum(data, "x", {"y": 2})
        outcomes = []
        for y in product(*caps):
            for x in product((1, 2), (2, 3), (3, 4)):
                outcomes.append(min((a for a, b in zip(x, y, strict=True) if b <= 2), default=inf))
        if min(outcomes) == inf:
            assert audit.best is None
        else:
            assert audit.best == Interval(min(outcomes), max(outcomes))


def test_simon_fixed_budget():
    b = read("simon")["bounds"]
    n = sum(comb(29, i) for i in range(1, 8))
    k, q = b["ideal_shots"], b["classical_floor"]
    assert n == b["periods"] == 2182395
    assert 2 ** (k - 1) < 20 * (n - 1) <= 2**k
    assert 20 * (comb(q - 1, 2) + 1) < 19 * n <= 20 * (comb(q, 2) + 1)
    assert (q, k) == (2037, 26)


def test_sample_evidence():
    s = read("simon")
    cpu, ideal, control = map(rows, ["cpu", "ideal", "relabel"])
    assert len(cpu) == len(ideal) == len(control) == 31
    for c, i, r in zip(cpu, ideal, control, strict=True):
        assert c["secret"] == c["affine_answer"] == c["split_answer"] == i["secret"] == r["period"]
        assert c["split_calls"] == sum(comb(n, j) for n in (14, 15) for j in range(8)) - 1
        assert c["affine_calls"] == 30
        assert r["affine_guess"] != r["period"]
        assert i["success"] + i["abstain"] == i["groups"] == 128
    assert sum(i["success"] for i in ideal) == s["ideal"]["success"]
    ns = sorted(c["affine_ns"] for c in cpu)
    assert s["cpu"]["affine"]["median_ms"] == pytest.approx(median(ns) / 1e6)
    assert s["cpu"]["affine"]["iid_median_upper_ms"] == pytest.approx(ns[20] / 1e6)
    assert sum(comb(31, j) for j in range(21, 32)) / 2**31 < 0.036
    assert s["timing"]["serial_gap_only_ms"] == 25 * 0.25
    assert ns[20] / 6250000 == pytest.approx(
        read("audit")["verdicts"]["affine_iid_serial_ms"]["upper"]
    )


@pytest.mark.parametrize("suffix,lo", [("", 81), ("_holdout", 27)])
def test_two_sided_finite_budget(suffix, lo):
    values = rows("decoder" + suffix)
    stats = read("decoder" + suffix)
    assert len(values) == 60
    masses = [comb(512, i) * 19**i for i in range(513)]
    for tail, other in [(sum(masses[:467]), masses[467]), (sum(masses[503:]), masses[502])]:
        assert 4800 * tail <= 20**512 < 4800 * (tail + other)
    possible = []
    certain = []
    for k in (9, 27, 81, 243):
        cells = [i for i in values if i["shots"] == k]
        assert {c["period"] for c in cells} == {i for i in range(1, 32) if i.bit_count() <= 2}
        assert all(c["soft"] + c["tied"] + c["wrong"] == 512 for c in cells)
        m = min(c["soft"] for c in cells)
        assert m == stats[str(k)]["minimum"]
        if m > 466:
            possible.append(k)
        if m >= 503:
            certain.append(k)
    envelope = read("envelope" + suffix)
    assert min(possible) == envelope["minimum_lower"] == lo
    assert min(certain) == envelope["minimum_upper"] == 81


def test_loader_and_native_resources():
    a = read("audit")
    assert a["relation"] == "incomparable"
    assert [a["best"][str(n)]["witness"] for n in (19, 20, 21)] == [None, "20", "21"]
    assert a["output"]["state_l2_residual"] < 1e-12
    assert a["output"]["loader_gates"]["cx"] == 503
    assert a["output"]["weighted_sum_usd"] == pytest.approx(a["output"]["flag_check_usd"])
    r = read("routing")
    for x in r["schedules"]:
        assert sum(b["repeats"] for b in x["blocks"] if b["block"] == 1) == 2047
        assert x["ecr_per_shot"] == sum(
            b["repeats"] * b["native_counts"].get("ecr", 0) for b in x["blocks"]
        )
        assert x["blocks"][-1]["finish_ticks"] * r["dt_s"] == pytest.approx(
            x["modeled_seconds_per_shot"]
        )


def test_output_charges_partition_the_actual_stream():
    d = read("audit")["output"]["delivery"]
    assert d["coherent_from_table"]["admissible_classical_only"] is False
    assert d["coherent_from_same_live_wires"]["prior_load_charged"]
    assert d["coherent_from_table"]["delivery_cx"] == 0
    for q in d["scalar_from_table"]["qae"]:
        assert q["initial_preparations_cx"] == d["coherent_from_table"]["load_cx"] * q["shots"]
        assert (
            q["initial_preparations_cx"] + q["controlled_iterations_cx"] + q["fourier_readout_cx"]
            == q["total_cx"]
        )
