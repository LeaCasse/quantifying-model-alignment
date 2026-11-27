from __future__ import annotations

import json
from typing import Any

from jsonschema import Draft202012Validator

from .canonical import content_hash
from .project import ProjectPaths


def validate_scientific_summary_document(project: ProjectPaths, payload: dict[str, Any]) -> None:
    schema_path = project.schemas / "scientific-summary.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    errors = sorted(Draft202012Validator(schema).iter_errors(payload), key=lambda e: list(e.path))
    if errors:
        first = errors[0]
        location = "/" + "/".join(str(item) for item in first.path)
        raise ValueError(f"Invalid scientific_summary.json at {location}: {first.message}")

    raw = dict(payload)
    expected_summary_hash = raw.pop("summary_hash")
    if content_hash(raw) != expected_summary_hash:
        raise ValueError("scientific_summary.json summary_hash does not match its content.")

    for key, claim in payload["claims"].items():
        if claim["claim_id"] != key:
            raise ValueError(f"Claim map key {key!r} disagrees with claim_id.")
        claim_payload = dict(claim)
        expected_claim_hash = claim_payload.pop("claim_hash")
        if content_hash(claim_payload) != expected_claim_hash:
            raise ValueError(f"Claim hash mismatch for {key}.")
        for proof in claim["evidence"].values():
            if proof["tau"] == "exact" and not (proof["L_Pi"] == proof["U_Pi"] == proof["p"]):
                raise ValueError(f"Exact proof tuple is not degenerate for {key}.")
            if (
                proof["L_Pi"] is not None
                and proof["U_Pi"] is not None
                and proof["L_Pi"] > proof["U_Pi"]
            ):
                raise ValueError(f"Proof interval is reversed for {key}.")

    claims = payload["claims"]
    full = claims["hhl:full_vector"]
    full_global = full["evidence"]["global_claim"]
    if full_global["tau"] != "indeterminate" or any(
        full_global[key] is not None for key in ("L_Pi", "U_Pi", "p")
    ):
        raise ValueError("HHL full-vector must remain indeterminate without a total interval.")

    theorem = claims["recommendation:theorem_class_access"]
    if theorem["semantics"]["claim_status"] != "THEOREM_CLASS":
        raise ValueError("Recommendation theorem-class claim lost qualitative status.")
    if theorem["numeric_series"].get("raa") is not None:
        raise ValueError("Recommendation theorem-class claim cannot contain a stylized ratio.")
