from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_symbol_table_is_generated_from_symbols_yml():
    assert (ROOT / "symbols.yml").is_file()
    assert (ROOT / "outputs" / "tables" / "symbol_table.csv").is_file()
    text = (ROOT / "outputs" / "tables" / "symbol_table.csv").read_text(encoding="utf-8")
    for token in ("RAAhat_Pi", "Delta_Q", "Surv_Pi"):
        assert token in text
