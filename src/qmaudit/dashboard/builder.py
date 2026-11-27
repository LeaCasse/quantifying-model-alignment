from __future__ import annotations

import json
import shutil
from importlib.resources import files
from typing import Any

from qmaudit.canonical import file_hash
from qmaudit.io import write_json
from qmaudit.project import ProjectPaths
from qmaudit.scientific import ScientificSummary

from .projection import build_dashboard_payload
from .validation import validate_dashboard_payload

_ASSET_NAMES = ("index.html", "app.css", "app.js")


def build_dashboard(
    project: ProjectPaths,
    summary: ScientificSummary,
    *,
    release_id: str,
    source_date_epoch: int,
) -> dict[str, Any]:
    target = project.dashboard
    target.mkdir(parents=True, exist_ok=True)
    payload = build_dashboard_payload(
        summary,
        release_id=release_id,
        source_date_epoch=source_date_epoch,
    )
    validate_dashboard_payload(project, payload)
    data_path = target / "dashboard-data.json"
    write_json(data_path, payload)
    compact = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )
    (target / "dashboard-data.js").write_text(
        f"window.QMAUDIT_DASHBOARD_DATA={compact};\n",
        encoding="utf-8",
    )
    asset_root = files("qmaudit.dashboard.assets")
    for name in _ASSET_NAMES:
        with asset_root.joinpath(name).open("rb") as source, (target / name).open("wb") as output:
            shutil.copyfileobj(source, output)
    manifest = {
        "schema_version": "1.0.0",
        "entrypoint": "outputs/dashboard/index.html",
        "offline": True,
        "network_dependencies": [],
        "semantic_authority": "outputs/release/scientific_summary.json",
        "dashboard_hash": payload["dashboard_hash"],
        "files": {
            path.name: file_hash(path)
            for path in sorted(target.iterdir())
            if path.is_file() and path.name != "manifest.json"
        },
    }
    write_json(target / "manifest.json", manifest)
    return manifest
