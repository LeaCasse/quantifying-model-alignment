from __future__ import annotations

from pathlib import Path

from .io import write_csv, write_text
from .project import ProjectPaths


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


def generate_symbol_table(paths: ProjectPaths) -> None:
    rows = _parse_simple_yaml(paths.root / "symbols.yml")
    write_csv(paths.registry / "symbol_table.csv", rows)
    selected = [row for row in rows if row.get("paper", "false").lower() == "true"]
    lines = [
        r"\begin{tabular}{@{}ll@{}}",
        r"\toprule",
        "Symbol & Meaning \\\\",
        r"\midrule",
    ]
    for row in selected:
        lines.append(f"${row['latex']}$ & {row['meaning']} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    write_text(paths.tables / "core_symbol_table.tex", "\n".join(lines))
