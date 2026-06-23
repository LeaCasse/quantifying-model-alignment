from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_new_paper_figures_have_csv_sources():
    pairs = {
        "survival_audit_plot.png": "survival_audit_summary.csv",
        "alignment_fragility_atlas.png": "fragility_matrix.csv",
        "grover_finite_vs_asymptotic.png": "grover_finite_asymptotic_sweep.csv",
    }
    for figure, table in pairs.items():
        assert (ROOT / "outputs" / "figures" / figure).is_file()
        assert (ROOT / "outputs" / "tables" / table).is_file()
