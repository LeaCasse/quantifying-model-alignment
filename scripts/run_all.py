from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from qmaudit.consolidation import build_global_audit
from qmaudit.io import ensure_output_tree
from qmaudit.manifest import build_run_manifest, write_run_manifest

ROOT = Path(__file__).resolve().parents[1]


def run(script: str) -> None:
    subprocess.run([sys.executable, str(ROOT / "scripts" / script)], check=True, cwd=ROOT)


def main() -> None:
    paths = ensure_output_tree(ROOT)
    run("run_grover_audit.py")
    run("run_hhl_audit.py")
    run("run_recommendation_audit.py")
    build_global_audit(ROOT / "outputs")

    generated = [
        path
        for path in (ROOT / "outputs").rglob("*")
        if path.is_file() and path.parent.name != "manifests"
    ]
    config_paths = sorted((ROOT / "configs").rglob("*.json"))
    manifest = build_run_manifest(ROOT, config_paths, generated)
    write_run_manifest(paths["manifests"] / "run_manifest.json", manifest)
    print("Audit complete. Outputs written to outputs/.")


if __name__ == "__main__":
    main()
