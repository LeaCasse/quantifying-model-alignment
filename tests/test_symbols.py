import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_symbol_table_is_generated_from_current_symbols_yml():
    assert (ROOT / "symbols.yml").is_file()
    path = ROOT / "outputs" / "registry" / "symbol_table.csv"
    assert path.is_file()
    with path.open(encoding="utf-8", newline="") as handle:
        symbols = {row["symbol"] for row in csv.DictReader(handle)}
    assert {"Claim", "Delta_jt", "RAAhat_Pi", "Surv_Pi"} <= symbols
    assert {"A_Pi", "Delta_Q", "Adv_native"}.isdisjoint(symbols)


def test_core_symbol_table_is_generated_for_the_manuscript():
    path = ROOT / "paper" / "tables" / "core_symbol_table.tex"
    assert path.is_file()
    text = path.read_text(encoding="utf-8")
    for token in ("\\mathcal{M}", "\\Pi", "\\mathrm{RAA}_{\\Pi}", "OS_k"):
        assert token in text
