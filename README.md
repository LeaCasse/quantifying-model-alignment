# Quantifying Model Alignment in Quantum Advantage Claims

Minimal, reproducible implementation for auditing quantum-advantage claims under explicit comparison-model alignment.

## Scope

Implemented case studies:

- Grover search: oracle/preprocessing accounting and finite-vs-asymptotic status.
- HHL-type linear systems: output-dependent task status.
- Quantum recommendation: access-model realignment.

The repo computes declared-model audit quantities. It does not claim model-independent quantum advantage.

## Layout

```text
configs/       Scenario parameters
src/qmaudit/   Audit framework, costs, alignment, resources, reporting
scripts/       Reproducible generation commands
tests/         Unit and regression tests
figures/       Selected paper figures copied from generated outputs
outputs/       Generated artifacts
```

## Validate

```bash
pip install -e ".[dev]"
PYTHONPATH=src python scripts/run_all.py --clean
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src pytest -q
```

## Main generated figures

```text
figures/survival_audit_plot.pdf
figures/alignment_fragility_atlas.pdf
figures/grover_finite_vs_asymptotic.pdf
```

Each selected figure is generated under `outputs/figures/` and then synchronized to `figures/` by `scripts/run_all.py --clean`.

## Core generated tables/reports

```text
outputs/tables/audit_matrix.csv
outputs/reports/audit_matrix.json
outputs/reports/scientific_summary.json
outputs/tables/survival_audit_summary.csv
outputs/tables/fragility_matrix.csv
outputs/tables/fragility_matrix_status.csv
outputs/tables/grover_finite_asymptotic_sweep.csv
outputs/tables/hhl_output_task_audit.csv
outputs/tables/case_study_audit_summary.csv
outputs/tables/evidence_interval_audit.csv
outputs/tables/admissibility_candidates.csv
outputs/tables/admissibility_rejections.csv
outputs/tables/shapley_fragility.csv
outputs/reports/config_causality_report.json
outputs/manifests/run_manifest.json
```

## Current constraints

- No proxy result may become `CERTIFIED_*` or theorem-level.
- No policy may change input/oracle/access/output without a costed conversion trace.
- HHL full-vector remains inconclusive unless bounds cross the decision threshold.
- Admissibility rejections are generated from typed candidate-pair assessment.
- Recommendation theorem-class and numeric stylized scenario are separated.
- QRU audit remains gated off for the main release.

- Manifest records config causality and selected paper-figure source hashes.
