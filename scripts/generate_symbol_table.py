from __future__ import annotations

from pathlib import Path

from qmaudit.io import ensure_output_tree
from qmaudit.reporting import write_csv, write_json

ROOT = Path(__file__).resolve().parents[1]


def _parse_simple_yaml(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    current: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.rstrip()
        if not line:
            continue
        if line.startswith("- "):
            if current:
                rows.append(current)
            current = {}
            line = line[2:]
        if ":" in line:
            key, value = line.split(":", 1)
            current[key.strip()] = value.strip().strip('"')
    if current:
        rows.append(current)
    return rows


def _latex_escape_text(value: str) -> str:
    replacements = {
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
    }
    return "".join(replacements.get(character, character) for character in value)


def _write_symbol_table(path: Path, rows: list[dict[str, str]]) -> None:
    lines = [
        r"\begin{tabular}{lll}",
        r"\toprule",
        r"Symbol & Meaning & Type \\",
        r"\midrule",
    ]
    row_end = r"\\"
    for row in rows:
        symbol = rf"$\displaystyle {row['latex']}$"
        meaning = _latex_escape_text(row.get("meaning", ""))
        type_ = _latex_escape_text(row.get("type", ""))
        lines.append("{} & {} & {} {}".format(symbol, meaning, type_, row_end))
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    paths = ensure_output_tree(ROOT)
    rows = _parse_simple_yaml(ROOT / "symbols.yml")
    write_csv(paths["tables"] / "symbol_table.csv", rows)
    _write_symbol_table(paths["tables"] / "symbol_table.tex", rows)
    write_json(paths["reports"] / "symbol_table.json", {"rows": rows})


if __name__ == "__main__":
    main()
