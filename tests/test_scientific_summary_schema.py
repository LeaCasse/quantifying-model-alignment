from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from qmaudit.canonical import content_hash
from qmaudit.project import ProjectPaths
from qmaudit.serialization import scientific_summary_from_dict
from qmaudit.summary_schema import validate_scientific_summary_document

ROOT = Path(__file__).resolve().parents[1]


def _document() -> dict:
    return json.loads((ROOT / "outputs/release/scientific_summary.json").read_text())


def test_canonical_document_validates_and_roundtrips():
    payload = _document()
    project = ProjectPaths.from_root(ROOT)
    validate_scientific_summary_document(project, payload)
    loaded = scientific_summary_from_dict(payload)
    assert content_hash(loaded.to_dict()) == content_hash(payload)


def test_proxy_proof_cannot_carry_certified_bounds():
    payload = deepcopy(_document())
    proof = payload["claims"]["hhl:observable"]["evidence"]["global_claim"]
    proof["L_Pi"] = 1.0
    with pytest.raises(ValueError, match=r"Invalid scientific_summary\.json"):
        validate_scientific_summary_document(ProjectPaths.from_root(ROOT), payload)


def test_indeterminate_proof_cannot_carry_a_point_value():
    payload = deepcopy(_document())
    proof = payload["claims"]["hhl:full_vector"]["evidence"]["global_claim"]
    proof["p"] = 2.0
    with pytest.raises(ValueError, match=r"Invalid scientific_summary\.json"):
        validate_scientific_summary_document(ProjectPaths.from_root(ROOT), payload)
