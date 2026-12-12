"""Cross-check the paper's certificates using released data and the base environment."""

import ast
import csv
import json
from itertools import combinations
from math import comb, pi
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/contract_checks"
DATA = EXP / "results"


def read(name):
    return json.loads((DATA / f"{name}.json").read_text())


def test_sharp_ideal_parities():
    d = read("parity_budget")
    m = sum(comb(29, i) for i in range(1, 8))
    # Count by weight, omitting the zero vector.
    u = sum(comb(26, i) + 3 * comb(26, i - 1) for i in range(1, 8))
    assert d["proof"]["rivals"] == u
    assert u / 2**25 - comb(u, 2) / 4**25 > 0.055
    assert (1 - 435 / m) * (u / 2**24 - comb(u, 2) / 4**24) / 2 > 0.053
    assert (m - 1) / 2**26 < 0.033
    for series in d["by_weight"].values():
        for r in series.values():
            assert sum(r["histogram"].values()) == d["groups"]
            assert r["uniform"] >= r["unique"]


def test_dense_shot_budgets():
    d = read("dense_budget")
    assert d["alpha"] * 2 * 15 * 81 * 3 <= 0.05000000000001
    states = {}
    for e in d["events"]:
        assert binom.cdf(e["lo"], e["groups"], 0.95) <= d["alpha"]
        assert binom.sf(e["hi"] - 1, e["groups"], 0.95) <= d["alpha"]
        verdict = "fail" if e["hits"] <= e["lo"] else "pass" if e["hits"] >= e["hi"] else "open"
        assert e["verdict"] == verdict
        key = (e["shots"], e["period"])
        assert states.get(key, "open") == "open"
        states[key] = verdict
    assert len(states) == 15 * 81
    assert all(any(v == "fail" for (t, _), v in states.items() if t == k) for k in range(1, 35))
    assert {v for (k, _), v in states.items() if k == 35} == {"pass"}
    for d0 in d["laws"]:
        freq = np.array(d0["direct"]) / 2**17
        assert np.isclose(sum(d0["p"]), 1)
        assert np.abs(freq - d0["p"]).sum() / 2 < 0.0067


def test_full_hardware_histograms():
    with (DATA / "public_replay.csv").open() as f:
        rows = list(csv.DictReader(f))
    primary = [r for r in rows if r["series"].endswith("Simple")]
    assert len(rows) == 130 and len(primary) == 99
    assert [
        sum(float(r[f"failure_upper_{k}"]) <= 0.05 for r in primary) for k in (27, 81, 243)
    ] == [78, 96, 97]
    assert sum(int(r["margin"]) <= 0 for r in primary) == 2
    assert sum(int(r["margin"]) <= 0 for r in rows) == 23
    # Direct parity checks independent of the transform, on all raw files.
    with ZipFile(EXP / "robertson/counts.zip") as files:
        for r in rows:
            path = Path("data") / ("IBM" + r["series"]) / f"n{r['bits']}i{r['run']}.txt"
            raw = ast.literal_eval(files.read(path.as_posix()).decode())
            assert sum(raw.values()) == 8192
            for label, field in [("period", "violations"), ("rival", "rival_violations")]:
                mask = int(r[label])
                assert sum(v for y, v in raw.items() if (int(y, 2) & mask).bit_count() % 2) == int(
                    r[field]
                )
    x = read("public_replay")["sensitivity"]
    assert (x["record"]["win"], x["record"]["loss"]) == (27, 80)
    assert abs(x["adjusted_p"] - 97992 * binom.sf(79, 107, 0.5)) < 1e-14


def test_subset_bounds_on_every_small_ternary_population():
    # Exhaust all vote tallies with up to 8 rows and every subset size.
    for n in range(1, 9):
        for a in range(n + 1):
            for b in range(n - a + 1):
                votes = [1] * a + [-1] * b + [0] * (n - a - b)
                for k in range(1, n + 1):
                    p = sum(sum(t) > 0 for t in combinations(votes, k)) / comb(n, k)
                    if a <= b:
                        assert p <= 0.5
                    else:
                        assert 1 - p <= (1 - (a**0.5 - b**0.5) ** 2 / n) ** k + 1e-13


def test_shifted_readout_certificate_and_controls():
    w = read("window")
    m, steps = 2 ** w["bits"], w["offsets"]
    x = (np.arange(m) + 0.5) / m - 0.5
    # Independent finite geometric series evaluation via shifted sinc functions.
    t = np.arange(1, steps + 1) / steps
    f = sum(np.sinc(t + j) / np.sinc((t + j) / m) for j in (-0.5, 0.5)) / np.sqrt(2)
    assert f[-1] > 0.3 and np.all(np.diff(f) < 0) and len(x) == 2048
    assert 0.9588 < 2 * (f**2).mean() < 0.95882
    assert (
        24 * pi / m < 0.037
        and 24 * pi / m + 0.006473 + 0.001 < w["certificate"]["price_radius_upper"] < 0.048
    )
    assert w["max_tv"] < 1.0e-12
    assert w["points"]["near_grid"]["taper"] < 0.95
    assert w["points"]["halfway"]["plain"] < 0.95
    assert w["points"]["halfway"]["shift"] < 0.95
    assert all(r["both"] >= 0.9588 for r in w["points"].values())
    assert w["resources"][1]["gates"]["cx"] == 2340369
    for c, r in zip(w["resources"], read("routing")["schedules"], strict=True):
        assert c["gates"]["cx"] == c["original_cx"] // 7 + 20
        assert c["routed_ecr"] == r["ecr_per_shot"] + 164
        assert c["routed_seconds"] == r["modeled_seconds_per_shot"]
    with (DATA / "window_draws.csv").open() as f0:
        draws = list(csv.DictReader(f0))
    assert sum(int(x["covers_reference"]) for x in draws) == w["hits"] == 9944


def test_physical_caps_apply_to_one_schedule():
    d = read("fault_tolerant")
    assert len(d["runs"]) == 8
    for e in d["runs"]:
        for c in e["frontier"]:
            assert c["physical"] == c["compute"] + c["factory"]
            assert c["model_error"] <= d["answer_budget"]
            assert c["distance"] in d["distances"]
            assert c["ts_per_r"] in d["t_per_rotation"]
    for rate, caps in d["caps"].items():
        for cap, s in caps.items():
            possible = [
                x["serial_ns"]
                for r in d["runs"]
                if r["physical_error"] == float(rate)
                for x in r["frontier"]
                if x["physical"] <= int(cap)
            ]
            assert s["ns"] == min(possible, default=None)
    assert d["caps"]["0.001"]["140000"]["witness"].startswith("20q_1shot")
    assert d["caps"]["0.001"]["150000"]["witness"].startswith("21q_1shot")
