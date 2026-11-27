from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any


def to_primitive(value: Any) -> Any:
    """Convert typed scientific objects to deterministic JSON primitives."""
    if is_dataclass(value):
        return to_primitive(asdict(value))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, MappingProxyType):
        return {str(key): to_primitive(item) for key, item in value.items()}
    if isinstance(value, dict):
        return {str(key): to_primitive(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [to_primitive(item) for item in value]
    if isinstance(value, Path):
        return value.as_posix()
    return value


def _canonical_json_bytes(value: Any) -> bytes:
    """Return the repository's canonical JSON encoding for hashing.

    The representation is deliberately minimal, key-sorted and free of NaN/Inf.
    It is stable for all repository-owned JSON values.
    """
    primitive = to_primitive(value)
    return json.dumps(
        primitive,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def content_hash(value: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
