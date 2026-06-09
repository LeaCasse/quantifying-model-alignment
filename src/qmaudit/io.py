from __future__ import annotations

from pathlib import Path

OUTPUT_SUBDIRS = ("figures", "tables", "reports", "manifests")


def ensure_output_tree(root: str | Path) -> dict[str, Path]:
    """Create and return the canonical output directories."""
    output_root = Path(root) / "outputs"
    paths = {name: output_root / name for name in OUTPUT_SUBDIRS}
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths
