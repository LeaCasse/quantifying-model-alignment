from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _paper() -> str:
    return (ROOT / "main.tex").read_text(encoding="utf-8")


def test_paper_uses_aligned_quantum_cost_in_raa_definition():
    text = _paper()
    assert r"\widetilde{C}_Q^{\PiPolicy}" in text
    assert r"\RAA_{\PiPolicy}" in text
    assert "The denominator is the aligned quantum cost" in text


def test_paper_uses_only_selected_root_figures():
    text = _paper()
    assert "figures/grover_phase_diagram.pdf" in text
    assert "figures/global_fragility_heatmap.pdf" in text
    assert "outputs/figures/" not in text
    assert "outputs/tables/" not in text


def test_paper_keeps_required_section_structure():
    text = _paper()
    lines = [line.strip() for line in text.splitlines()]
    main_sections = [line for line in lines if line.startswith(r"\section{")][:6]
    assert main_sections == [
        r"\section{Introduction}\label{sec:introduction}",
        r"\section{Background and related work}\label{sec:background}",
        r"\section{Model-alignment framework}\label{sec:framework}",
        r"\section{Case studies}\label{sec:case-studies}",
        r"\section{Discussion}\label{sec:discussion}",
        r"\section{Conclusion}\label{sec:conclusion}",
    ]
    assert text.count(r"\begin{appendices}") == 1
    appendix_text = text.split(r"\begin{appendices}", maxsplit=1)[1]
    assert appendix_text.count(r"\section{") == 3


def test_only_framework_and_case_studies_have_subsections():
    text = _paper()
    sections = text.split(r"\section{")
    for block in sections[1:]:
        title = block.split("}", maxsplit=1)[0]
        count = block.count(r"\subsection{")
        if title in {"Model-alignment framework", "Case studies"}:
            assert 1 <= count <= 4
        else:
            assert count == 0


def test_paper_defines_declared_set_raa_and_empty_set_semantics():
    text = _paper()
    assert r"\widehat{\RAA}_{\PiPolicy}" in text
    assert "the corresponding robust ratio is undefined" in text
    assert r"\RAA_{\PiPolicy}\leq\widehat{\RAA}_{\PiPolicy}" in text


def test_paper_has_balanced_core_environments():
    text = _paper()
    for environment in (
        "figure",
        "table",
        "tabular",
        "equation",
        "align",
        "definition",
        "proposition",
        "proof",
        "appendices",
    ):
        assert text.count(f"\\begin{{{environment}}}") == text.count(f"\\end{{{environment}}}")


def test_paper_contains_no_obsolete_planning_language():
    text = _paper().lower()
    for phrase in ("planned output", "expected result", "should generate", "future work will implement"):
        assert phrase not in text
