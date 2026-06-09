# Quantifying Model Alignment in Quantum Advantage Claims

## Install

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e .[dev]
```
A tested Python implementation of a policy-indexed audit framework for quantum–classical comparison models.

## Run

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q
python scripts/run_all.py
```

`run_all.py` recreates `outputs/` and generates case-level and cross-case JSON, CSV, LaTeX, and figure artifacts.

## Implemented

- typed comparison models and resource vectors;
- admissibility checks and alignment policies;
- native/aligned advantage, penalties, survival factor, and corrected RAA;
- declared-set versus global RAA semantics;
- exact/bound/proxy/undefined evidence propagation;
- bilateral Grover audit;
- task-specific HHL audit;
- matched-access recommendation audit;
- global audit matrix and fragility atlas;
- reproducibility manifest and CI tests.

## Paper

`main.tex` is concise and self-contained. It uses only:

- `figures/grover_phase_diagram.pdf`
- `figures/global_fragility_heatmap.pdf`

## Scope

The repository audits declared models. It does not infer model-independent quantum advantage and does not promote finite-grid or stylised results to asymptotic theorems.

## Next work

Follow `TODO.md`. Quantastica validation, FastAPI, and Streamlit are deliberately deferred until the mathematical and evidence pipeline is final.
