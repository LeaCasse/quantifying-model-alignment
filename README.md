# Quantifying Model Alignment in Quantum Advantage Claims

Minimal reproducible audit repo for the paper.

## Install

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e .[dev]
```

## Run

```bash
python scripts/run_all.py
pytest -q
```

Outputs are written to `outputs/` and are not tracked by Git.

## Current audit cases

- Grover oracle-cost phase diagram
- HHL output-alignment penalty
- Case-study audit table

## Scope

This repo does not prove quantum advantage. It implements explicit cost-model audits for testing how claimed speedups change under model alignment.
