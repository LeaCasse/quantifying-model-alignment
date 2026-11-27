from __future__ import annotations

import json
from typing import Any

from jsonschema import Draft202012Validator

from qmaudit.canonical import content_hash
from qmaudit.project import ProjectPaths


def validate_dashboard_payload(project: ProjectPaths, payload: dict[str, Any]) -> None:
    schema = json.loads(
        (project.schemas / "dashboard-data.schema.json").read_text(encoding="utf-8")
    )
    errors = sorted(
        Draft202012Validator(schema).iter_errors(payload), key=lambda error: list(error.path)
    )
    if errors:
        first = errors[0]
        location = "/" + "/".join(str(item) for item in first.path)
        raise ValueError(f"Invalid dashboard payload at {location}: {first.message}")
    raw = dict(payload)
    expected_hash = raw.pop("dashboard_hash")
    if content_hash(raw) != expected_hash:
        raise ValueError("Dashboard payload hash does not match its content.")
    claims = payload["claims"]
    if len({claim["id"] for claim in claims}) != len(claims):
        raise ValueError("Dashboard contains duplicate claim identifiers.")
    for claim in claims:
        proof = claim["proof"]["global"]
        if proof["tau"] in {"undefined", "indeterminate"} and any(
            proof[key] is not None for key in ("L", "U", "p")
        ):
            raise ValueError(f"Non-numeric proof {claim['id']} exposes a numeric value.")
        if claim["resources"]["idealized_qram"] and claim["resources"]["end_to_end_allowed"]:
            raise ValueError(
                f"Idealized QRAM incorrectly allows end-to-end certification for {claim['id']}."
            )
        factor_ids = {factor["id"] for factor in claim["sensitivity"]["factors"]}
        for coalition in claim["sensitivity"]["coalitions"]:
            if not set(coalition["factor_ids"]) <= factor_ids:
                raise ValueError(f"Coalition references an unknown factor for {claim['id']}.")
