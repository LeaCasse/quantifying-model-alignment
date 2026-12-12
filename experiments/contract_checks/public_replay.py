"""Finite-population audit of the IBM count series from Robertson et al."""

import ast
import csv
import hashlib
import json
from zipfile import ZipFile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RAW = HERE / "robertson"
OUT = HERE / "results"
SERIES = ["BrisbaneSimple", "KyotoSimple", "OsakaSimple", "OsakaPostUpdate"]


def archive():
    meta = json.loads((RAW / "source.json").read_text())
    with ZipFile(RAW / "counts.zip") as files:
        for dev in SERIES:
            for n in range(2, 13):
                for i in range(1, 4):
                    name = f"data/IBM{dev}/n{n}i{i}.txt"
                    b = files.read(name)
                    assert (
                        hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest() == meta["blobs"][name]
                    )
                    d = ast.literal_eval(b.decode())
                    widths = sorted(set(map(len, d)))
                    if widths != [2 * n]:
                        if dev != "OsakaPostUpdate" or i != 2 or n not in (9, 10):
                            raise ValueError(f"{name} has widths {widths}")
                        continue
                    h = np.zeros(1 << n, dtype=np.int32)
                    for key, v in d.items():
                        assert len(key) == 2 * n and type(v) is int and v > 0
                        h[int(key[n:], 2)] += v
                    yield dev, n, i, h


def walsh(h):
    """Sum (-1)**(u . y) for each u. Larger is fewer violated equations."""
    y = h.copy()
    b = 1
    while b < h.shape[-1]:
        z = y.reshape(-1, 2, b)
        left = z[:, 0, :].copy()
        z[:, 0, :] += z[:, 1, :]
        z[:, 1, :] = left - z[:, 1, :]
        b *= 2
    return y


SCALE = 10**12
GRID = (9, 27, 81, 243, 729)
REPLAYS = 1024
SEED = 21071


def root_rates(h, s):
    """Integer upper bounds on the minimized exponential moments, scaled by SCALE."""
    from math import isqrt

    N = int(h.sum())
    w = walsh(h)
    v = (N - w) // 2
    labels = np.arange(len(h))
    others = labels[(labels != 0) & (labels != s)]
    # Only observations odd on exactly one of s and u contribute.
    gap = v[others] - v[s]
    disagreements = v[others ^ s]
    a = (disagreements + gap) // 2
    b = (disagreements - gap) // 2
    assert np.all(a + b == disagreements) and min(a.min(), b.min()) >= 0
    j = int(np.argmin(gap))
    record = {
        "violations": int(v[s]),
        "rival": int(others[j]),
        "rival_violations": int(v[others[j]]),
        "win": int(a[j]),
        "loss": int(b[j]),
        "margin": int(gap[j]),
    }
    if gap[j] <= 0:
        return record, None
    rates = []
    for wins, loss in zip(a.tolist(), b.tolist(), strict=True):
        # ceil(2*SCALE*sqrt(wins*loss)) rounded upwards even at a perfect square.
        top = (N - wins - loss) * SCALE + isqrt(4 * SCALE * SCALE * wins * loss) + 1
        rates.append(min(SCALE, (top + N - 1) // N))
    return record, rates


def failure(rates, k):
    # Repeated upward division keeps all powers on a fixed rational grid.
    total = 0
    for rate in rates:
        x = SCALE
        b = rate
        power = k
        while power:
            if power & 1:
                x = (x * b + SCALE - 1) // SCALE
            b = (b * b + SCALE - 1) // SCALE
            power //= 2
        total += x
    return min(SCALE, total)


def replay(h, k, rng):
    # The decoder never sees the true period or the oracle class.
    pop = np.repeat(np.arange(len(h)), h)
    samples = np.stack([rng.choice(pop, size=k, replace=False) for _ in range(REPLAYS)])
    hist = np.zeros((REPLAYS, len(h)), dtype=np.int32)
    np.add.at(hist, (np.arange(REPLAYS)[:, None], samples), 1)
    w = walsh(hist)
    w[:, 0] = -k - 1
    best = w.argmax(axis=1)
    ties = np.count_nonzero(w == w.max(axis=1)[:, None], axis=1) > 1
    best[ties] = 0
    return best


def run():
    rng = np.random.default_rng(SEED)
    rows = []
    for dev, n, i, h in archive():
        assert h.sum() == 8192
        s = 1 if dev.endswith("Simple") else (1 << n) - 1
        row, rates = root_rates(h, s)
        row = dict(series=dev, bits=n, run=i, period=s, shots=int(h.sum()), **row)
        # Directly check the two signed counts that give the closest margin.
        a = b = 0
        for y, num in enumerate(h.tolist()):
            diff = (y & row["rival"]).bit_count() % 2 - (y & s).bit_count() % 2
            a += num * (diff == 1)
            b += num * (diff == -1)
        assert (a, b) == (row["win"], row["loss"])
        for k in GRID:
            row[f"failure_upper_{k}"] = failure(rates, k) / SCALE if rates is not None else 1
            if k in (27, 81, 243):
                best = replay(h, k, rng)
                row[f"hits_{k}"] = int(sum(best == s))
                row[f"ties_{k}"] = int(sum(best == 0))
        rows.append(row)
    assert len(rows) == 130
    with (OUT / "public_replay.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    stats = {}
    for dev in [*SERIES, "simple"]:
        rr = [
            r
            for r in rows
            if (dev == "simple" and r["series"].endswith("Simple")) or r["series"] == dev
        ]
        stats[dev] = {
            "files": len(rr),
            "wins": sum(r["margin"] > 0 for r in rr),
            "impossible": sum(r["margin"] <= 0 for r in rr),
            "enough": {k: sum(r[f"failure_upper_{k}"] <= 0.05 for r in rr) for k in GRID},
            "replay_hits": {k: sum(r[f"hits_{k}"] for r in rr) for k in (27, 81, 243)},
        }
    from math import comb

    # Conditional iid sensitivity analysis, with a conservative family covering
    # all four intended series, even the two files of invalid width.
    family = 12 * sum((1 << n) - 2 for n in range(2, 13))
    example = next(r for r in rows if (r["series"], r["bits"], r["run"]) == ("OsakaSimple", 12, 3))
    a, b = example["win"], example["loss"]
    p = sum(comb(a + b, i) for i in range(b, a + b + 1)) / 2 ** (a + b)
    study = {
        "record": example,
        "nominal_contrasts": family,
        "raw_p": p,
        "adjusted_p": min(1.0, p * family),
        "skipped": ["IBMOsakaPostUpdate/n9i2.txt", "IBMOsakaPostUpdate/n10i2.txt"],
    }
    summary = {
        "sensitivity": study,
        "seed": SEED,
        "replays": REPLAYS,
        "source": json.loads((RAW / "source.json").read_text())["commit"],
        "stats": stats,
    }
    (OUT / "public_replay.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    run()
