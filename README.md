# Quantifying Model Alignment

Code for comparing classical and quantum costs under the same task, access and accuracy requirements.

With Python 3.13, run:

```sh
python -m pip install -e .
python scripts/run_all.py
```

The [research notebook](P6_Research_Log.ipynb) walks through the results. Figures are written to `paper/figures/` and audit tables to `outputs/audit/`.

To redraw figures with the recorded CPU timings, run `qmaudit release` on a fresh checkout. Run `qmaudit qru all --recompute` to rerun the QRU numerical experiments. For the tests, install `.[dev]` and run `qmaudit validate`.
