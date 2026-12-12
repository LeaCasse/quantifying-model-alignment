from pathlib import Path

from qmaudit.project import PAPER_FIGURES

ROOT = Path(__file__).resolve().parents[1]


def test_canonical_paper_figures_are_vector_and_auditable():
    assert (ROOT / "src" / "qmaudit" / "figures" / "workflow.py").is_file()
    sources = {
        "audit_and_interface_repair.pdf": ("outputs/release/scientific_summary.json",),
        "qru_coherent_signed_interface.pdf": (
            "results/coherent/interface_summary.json",
            "src/qru_registerization/experiments/figures/circuit.py",
        ),
        "qru_alignment_evidence.pdf": (
            "outputs/cases/qru/features.csv",
            "outputs/cases/qru/geometry.csv",
            "outputs/cases/qru/register.csv",
            "outputs/cases/qru/precision_cost.csv",
        ),
        "grover_finite_vs_asymptotic.pdf": (
            "outputs/cases/grover/phase_diagram.csv",
            "outputs/cases/grover/finite_sweep.csv",
            "outputs/cases/grover/numeric_examples.csv",
        ),
        "cross_case_audit.pdf": ("outputs/release/scientific_summary.json",),
        "publication_evidence.pdf": ("experiments/aligned_evidence/results/stress_test.csv",),
        "publication_grover.pdf": (
            "experiments/aligned_evidence/results/workload_grid.csv",
            "experiments/aligned_evidence/results/workload_crossover.json",
        ),
        "publication_channel.pdf": (
            "experiments/coherent_score_oracle/results/sweep.csv",
            "experiments/coherent_score_oracle/results/summary.json",
        ),
        "publication_pricing.pdf": (
            "experiments/aligned_evidence/results/pricing.csv",
            "experiments/aligned_evidence/results/price_enclosure.csv",
        ),
        "publication_matched_pricing.pdf": (
            "experiments/matched_pricing/contract.json",
            "experiments/contract_checks/results/routing.json",
            "experiments/contract_checks/results/window.json",
            "experiments/matched_pricing/results/summary.json",
            "experiments/matched_pricing/results/cpu_timings.csv",
        ),
    }
    assert set(sources) == set(PAPER_FIGURES)
    for figure, inputs in sources.items():
        path = ROOT / "paper" / "figures" / figure
        assert path.is_file() and path.read_bytes().startswith(b"%PDF")
        for source in inputs:
            assert (ROOT / source).is_file(), source


def test_publication_figure_directory_contains_no_rasters():
    assert list((ROOT / "paper" / "figures").glob("*.png")) == []
    assert list((ROOT / "paper" / "figures").glob("*.jpg")) == []


def test_canonical_pdfs_omit_volatile_timestamp_metadata():
    for path in (ROOT / "paper" / "figures").glob("*.pdf"):
        payload = path.read_bytes()
        assert b"/CreationDate" not in payload
        assert b"/ModDate" not in payload


def test_grover_phase_source_uses_bilateral_exponents():
    table = ROOT / "outputs" / "cases" / "grover" / "phase_diagram.csv"
    header = table.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert set(header) == {
        "record_type",
        "record_id",
        "gamma_q",
        "gamma_c",
        "gamma_difference",
        "lower_gamma_difference",
        "upper_gamma_difference",
        "regime",
        "interpretation",
    }


def test_paper_plot_palette_is_shared_across_alignment_and_qru_figures():
    from qmaudit.figures.common import QMA_ACCENT, QMA_INK, QMA_LIGHT

    assert QMA_INK == "#16324F"
    assert QMA_ACCENT == "#008E84"
    assert QMA_LIGHT == "#E5F5F4"


def test_workflow_figure_contains_audit_and_constructive_repair_semantics():
    source = (
        (ROOT / "src" / "qmaudit" / "figures" / "workflow.py").read_text(encoding="utf-8").lower()
    )
    for forbidden in (
        "csv",
        "latex",
        "single semantic authority",
        "publication artefacts",
        "publication artifacts",
    ):
        assert forbidden not in source
    for required in (
        "broad family search",
        "admit or reject",
        "cost and error transport",
        "what changes the comparison?",
        "construction / oracle",
        "output / utility",
        "access / resources",
        "example of a coherent output",
        "signed coherent register",
        "uncomputation",
        "of a later gate",
    ):
        assert required in source
