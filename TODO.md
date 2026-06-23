# QMA completion TODO — after pass7

Scope: finish the paper/repo release. Only code, tests, generated tables/figures, equations/proofs required by `main.tex`. No manual narrative reports, no dashboard, no new main case study.

## Locked paper objects

- Main figures: `survival_audit_plot.png`, `alignment_fragility_atlas.png`, `grover_finite_vs_asymptotic.png`.
- Main generated tables: `hhl_output_task_audit.tex`, `case_study_audit_summary.tex`, `symbol_table.tex`.
- Bibliography: `references.bib` via `\bibliography{references}`.
- Claims source: `outputs/reports/scientific_summary.json` and `outputs/tables/audit_matrix.csv`.
- Forbidden: proxy => `CERTIFIED_*`; stylized ratio => theorem-level; policy change without conversion trace; QRU/hardware as main-paper case.

## Current validated state

- `main.tex` is present and uses the three generated PNG figures.
- `references.bib` is present and cited.
- Core modules exist: enums, claims, domains, conversions, evidence intervals, lower bounds, admissibility enumeration, resources/access costs, QRU cost skeleton, Shapley diagnostic.
- Recommendation theorem-class claim is separated from the stylized numeric scenario.
- HHL full-vector is `INDETERMINATE`, not a refutation.
- Local test gate used so far: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src pytest -q -k 'not run_all_from_clean_output_tree'`.

---

## Sprint 1 — Strict config schema

Goal: prevent decorative or silently ignored config fields.

Files:
- `src/qmaudit/config_schema.py`
- `tests/test_config_schema.py`

Outputs:
- `outputs/reports/config_schema_report.json`

Tasks:
1. Add per-file schemas for:
   - `configs/grover.json`
   - `configs/grover/*.json`
   - `configs/hhl.json`
   - `configs/recommendation.json`
2. Validate required keys, allowed keys, numeric types, positive/range constraints.
3. Fail on unknown keys unless `experimental: true`.
4. Export schema status per config file.
5. Add tests:
   - missing required key => fail
   - unknown key => fail
   - invalid numeric range => fail
   - valid current configs => pass
   - schema report includes all discovered configs

Exit:
- config causality still passes.
- invalid configs cannot reach cost evaluation.

---

## Sprint 2 — Main/output consistency gate

Goal: every claim, value, figure, table and citation in `main.tex` is traceable.

Files:
- `tests/test_paper_consistency.py`
- `tests/test_latex_values.py`
- `tests/test_bibliography.py`

Tasks:
1. Parse `main.tex` numerical values and assert each appears in generated CSV/JSON.
2. Assert all `\includegraphics` paths are root `figures/*.png`.
3. Assert root figures hash-match `outputs/figures/*.png`.
4. Assert all `\input{tables/*.tex}` hash-match `outputs/tables/*.tex`.
5. Assert all `\cite{...}` keys exist in `references.bib`.
6. Assert all BibTeX entries are cited, unless explicitly marked `unused_reserved`.
7. Assert forbidden phrases are absent:
   - `HHL is refuted`
   - `Recommendation has no quantum advantage`
   - `certified quantum advantage` without `L_Pi > 1`
   - `proxy` near `theorem-level` or `certified`
8. Assert `main.tex` has exactly three main figures and no old phase/heatmap figure paths.

Exit:
- text cannot drift above machine-readable claim status.

---

## Sprint 3 — Per-claim conversion trace

Goal: make conversion-aware alignment auditable at claim level, not only as a registry.

Files:
- `src/qmaudit/alignment.py`
- `src/qmaudit/conversions.py`
- `src/qmaudit/consolidation.py`
- `tests/test_conversion_trace_exports.py`

Outputs:
- `outputs/tables/claim_conversion_trace.csv`
- `outputs/reports/claim_conversion_trace.json`

Tasks:
1. Export every conversion edge actually used by each claim:
   - `claim_id`
   - `policy`
   - `side`
   - `dimension`
   - `source_value`
   - `target_value`
   - `conversion_id`
   - `cost_transform_id`
   - `evidence_type`
   - `domain_id`
2. Assert any change in input/oracle/access/output has at least one trace row.
3. Assert identity edges are not counted as evidence-bearing conversions.
4. Assert `scientific_summary.json` links each claim to its conversion trace IDs.
5. Add tests for:
   - output conversion in HHL full-vector
   - access conversion in recommendation matched access
   - no hidden conversion in Grover black-box

Exit:
- no alignment policy can remain metadata-only for scientific dimensions.

---

## Sprint 4 — Config-driven admissibility enumeration

Goal: remove hand-curated candidate-pair coverage.

Files:
- `src/qmaudit/candidate_admissibility.py`
- `configs/*`
- `tests/test_admissibility_candidates.py`

Outputs:
- `outputs/tables/admissibility_candidates.csv`
- `outputs/tables/admissibility_rejections.csv`
- `outputs/reports/admissibility_candidates.json`
- `outputs/reports/admissibility_rejections.json`

Tasks:
1. Add declared candidate-baseline blocks to configs or a compact machine-readable registry.
2. Generate candidate pairs from declarations, not hardcoded examples.
3. Preserve synthetic edge-case candidates only under `tests/fixtures/`, not production outputs.
4. Rejection rows must include:
   - `dimension`
   - `quantum_value`
   - `classical_value`
   - `reason`
   - `required_conversion`
   - `missing_cost_model_id`
5. Test that every declared rejected baseline appears in both candidate and rejection tables.
6. Test required rejections:
   - explicit vector vs amplitude state without conversion
   - sparse matrix vs block encoding without conversion
   - boolean predicate vs phase oracle without conversion
   - explicit scan vs sample/query without conversion

Exit:
- admissibility set is reproducible from configs.

---

## Sprint 5 — HHL theorem-level refinement gate

Goal: improve HHL only if the generated table changes scientific status.

Files:
- `src/qmaudit/cost_registry.py`
- `src/qmaudit/costs.py`
- `scripts/run_hhl_audit.py`
- `tests/test_hhl_semantics.py`

Outputs:
- `outputs/tables/hhl_output_task_audit.csv`
- `outputs/tables/hhl_regime_sweep.csv` only if needed

Tasks:
1. Add theorem-level optional cost models:
   - `qlsa_state_block_encoding_upper_bound`
   - `qlsa_observable_estimation_upper_bound`
2. Keep proxy models separate:
   - `hhl_state_proxy`
   - `hhl_observable_proxy`
3. Keep tomography separate from full-vector output.
4. Add a comparison test:
   - if theorem-level branch does not change `hhl_output_task_audit.csv`, do not add extra main-paper text/table columns.
5. Assert full-vector remains `INDETERMINATE` unless ratio interval crosses 1.
6. Assert no HHL proxy row exports `THEOREM_CLASS` or `CERTIFIED_*`.

Exit:
- HHL table is stricter, or unchanged with tests proving why.

---

## Sprint 6 — Recommendation dimension-only lock

Goal: make the theorem-class statement precise under rank/precision dependence.

Files:
- `src/qmaudit/cost_registry.py`
- `scripts/run_recommendation_audit.py`
- `tests/test_recommendation_semantics.py`

Outputs:
- `outputs/tables/recommendation_audit.csv`
- `outputs/reports/scientific_summary.json`

Tasks:
1. Add fields:
   - `dimension_only_statement`
   - `rank_varies_with_D`
   - `epsilon_varies_with_D`
   - `theorem_class_scope`
2. Assert theorem-class row has no finite numeric ratio.
3. Assert stylized numeric row cannot be cited as theorem-level.
4. If rank or epsilon varies with D, export `dimension_only_statement=false` or scope qualifier.

Exit:
- Tang/recommendation result cannot be overclaimed.

---

## Sprint 7 — Evidence and summary completeness

Goal: make `scientific_summary.json` a complete source of truth.

Files:
- `src/qmaudit/consolidation.py`
- `src/qmaudit/evidence.py`
- `src/qmaudit/lower_bounds.py`
- `tests/test_scientific_summary.py`

Outputs:
- `outputs/reports/scientific_summary.json`
- `outputs/tables/evidence_interval_audit.csv`
- `outputs/tables/lower_bound_registry.csv`

Tasks:
1. Enforce non-null fields according to status:
   - `claim_id`
   - `task`
   - `policy`
   - `domain_id`
   - `config_hash`
   - `evidence_type`
   - `claim_status`
   - `certification_direction`
   - `L_Pi`
   - `U_Pi`
   - `finite_status`
   - `scaling_status`
2. Assert proxy rows have no certification direction except `declared_scenario_only` or `inconclusive`.
3. Assert `L_Pi > 1` is required for positive global/class certification.
4. Assert `U_Pi < 1` is enough only for declared-baseline classical-favouring/refutation.
5. Add lower bounds only if used and cited by a precise scope.

Exit:
- all paper conclusions are machine-readable and bounded.

---

## Sprint 8 — Figure finalization gate

Goal: freeze only figures that survive paper-scale readability.

Files:
- figure scripts inside `scripts/` or existing `run_all.py` figure builders
- `src/qmaudit/style.py`
- `tests/test_figure_sources.py`

Outputs:
- `outputs/figures/survival_audit_plot.png`
- `outputs/figures/alignment_fragility_atlas.png`
- `outputs/figures/grover_finite_vs_asymptotic.png`
- root `figures/*.png`

Tasks:
1. Use the final two-colour palette from `src/qmaudit/style.py`.
2. Keep all figure labels short; move details to tables.
3. Survival audit:
   - exact/proxy/upper-bound visually distinct
   - HHL full-vector not drawn as certified point estimate
4. Fragility atlas:
   - no N/A encoded as zero
   - status mask visible but not overloaded
   - no extra dimensions unless real conversion exists
5. Grover finite/asymptotic:
   - emphasize amortized finite/asymptotic divergence
   - remove decorative scenarios if unreadable
6. Add automated size checks:
   - PNG exists
   - minimum resolution
   - root hash matches output hash

Exit:
- figures are final enough for Springer compile.

---

## Sprint 9 — Conditional fragility / Shapley decision

Goal: avoid pretending to have full Shapley unless subset costs exist.

Files:
- `src/qmaudit/shapley.py`
- `scripts/run_shapley_fragility.py`
- `tests/test_shapley_fragility.py`

Outputs:
- `outputs/tables/conditional_fragility_extrema.csv`
- `outputs/tables/shapley_fragility.csv`

Tasks:
1. Keep current additive-singleton diagnostic if subset costs are not implemented.
2. Export `status=additive_singleton_diagnostic`.
3. Add full Shapley only if `F(S)` or `G(S)` exists for every subset.
4. If full Shapley added:
   - test efficiency
   - test dummy dimension
   - test symmetry
   - test order-independence
5. Do not add a Shapley figure unless it replaces ambiguity in the fragility atlas.

Exit:
- fragility claims cannot overstate the computation performed.

---

## Sprint 10 — Resource / access-cost integrity

Goal: keep resource layer minimal but non-decorative.

Files:
- `src/qmaudit/resources.py`
- `src/qmaudit/access_costs.py`
- `tests/test_resources.py`
- `tests/test_access_costs.py`

Outputs:
- `outputs/tables/access_model_costs.csv`

Tasks:
1. Verify ResourceVector fields:
   - query
   - preprocessing
   - memory
   - shots
   - measurements
   - data_structure_build
   - wall_time_optional
2. Separate access models:
   - `idealized_qram_query`
   - `fault_tolerant_qram_placeholder`
   - `qrom_lookup_table`
   - `classical_sample_query_build`
3. Assert idealized QRAM cannot yield `CERTIFIED_*` end-to-end.
4. Assert no scalar hardware cost is computed without scalarization policy.
5. No full FTQC estimator.

Exit:
- resource/accounting caveats are operational but not a new project.

---

## Sprint 11 — QRU audit gate

Goal: keep QRU optional and prevent scope drift.

Files:
- `configs/qru_audit.json`
- `src/qmaudit/qru_costs.py`
- `scripts/run_qru_audit.py`
- `tests/test_qru_costs.py`

Outputs only if enabled:
- `outputs/tables/qru_parameter_vs_total_cost.csv`
- `outputs/reports/qru_audit.json`

Tasks:
1. Default `include_qru_case=false`.
2. Add test: flag off => no QRU paper artifact.
3. If enabled, audit only:
   - `few trainable parameters` does not imply `lower total cost`
4. Cost terms:
   - parameters
   - depth
   - shots
   - epochs
   - batch size
   - gradient evaluations
   - data loading
   - compile amortization
   - inference cost
5. Require at least one strong classical baseline; weak baseline cannot define robust claim.
6. Appendix/supplement only if output is concise and nontrivial.

Exit:
- QRU cannot contaminate main-paper scope.

---

## Sprint 12 — Release gate

Goal: produce a reproducible external release.

Commands:
```bash
pip install -e ".[dev]"
PYTHONPATH=src python scripts/run_all.py --clean
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src pytest -q
```

Manual compile gate:
- compile `main.tex` with `sn-jnl.cls` available.

Checks:
1. `main.tex` compiles.
2. Every numeric paper value exists in generated CSV/JSON.
3. Three root PNG figures hash-match generated outputs.
4. Root `.tex` tables hash-match generated outputs.
5. `references.bib` has no missing or unused required entries.
6. `run_manifest.json` contains:
   - config hashes
   - table hashes
   - figure hashes
   - paper figure source mapping
   - paper table source mapping
   - config causality signature
7. No unselected generated outputs are committed except allowed root figures/tables.
8. Add DOI/URL only after real archive.

Exit:
- clean clone reproduces paper artifacts.

---

## Exclusions until after release

- FastAPI
- Streamlit
- dashboard
- screenshots
- Quantastica dependency
- full fault-tolerant hardware estimator
- new main case study
- decorative conceptual figure
- manual narrative report
- extra main-paper figure
