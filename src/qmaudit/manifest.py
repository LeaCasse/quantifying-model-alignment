from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit(root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def build_run_manifest(
    root: str | Path,
    config_paths: Iterable[str | Path],
    generated_paths: Iterable[str | Path],
) -> dict:
    root = Path(root).resolve()
    configs = [Path(path).resolve() for path in config_paths]
    generated = [Path(path).resolve() for path in generated_paths]

    package_versions: dict[str, str] = {}
    for package in ("numpy", "matplotlib", "pytest"):
        try:
            package_versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "git_commit": _git_commit(root),
        "package_versions": package_versions,
        "config_files": {
            str(path.relative_to(root)): _sha256(path)
            for path in configs
            if path.is_file() and path.is_relative_to(root)
        },
        "generated_files": [
            str(path.relative_to(root))
            for path in generated
            if path.is_file() and path.is_relative_to(root)
        ],
        "generated_file_hashes": {
            str(path.relative_to(root)): _sha256(path)
            for path in generated
            if path.is_file() and path.is_relative_to(root)
        },
    }


def write_run_manifest(path: str | Path, payload: dict) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
