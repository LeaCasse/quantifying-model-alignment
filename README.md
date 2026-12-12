# When Do Cost Comparisons Support Quantum Advantage?

[Open the notebook](P6_Research_Log.ipynb) and try Figure 1. Change one cost bound to see when the comparison becomes conclusive.

### Rebuild the paper’s results

From the repository root with Python 3.13, run

```sh
python -m pip install -e .
python scripts/run_all.py
```

Open `paper/article/` for Figures 1–3 and Table 1. The full set of figures is in `paper/figures/`. Both use the recorded measurements.

### Repeat the experiments

```sh
python -m pip install -e ".[replay]"
python scripts/run_all.py --full
```

Each run goes into a new folder under `runs/`. CPU times depend on your machine. Simulations, routing and resource estimates run offline. The [IBM measurements](experiments/contract_checks/robertson) come from [Robertson et al.](https://github.com/reecejrobertson/simons-algorithm/tree/c3af190/data).

For the separate QRU experiments, run `qmaudit qru all --recompute`. For tests, install `.[dev]` and run `qmaudit validate`.
