from __future__ import annotations

import copy
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from .constants import SCHEMA_VERSION
from .io import write_json

_SCHEMA_BY_CONFIG = {
    "release.json": "release.schema.json",
    "grover.json": "grover-grid.schema.json",
    "hhl.json": "hhl.schema.json",
    "recommendation.json": "recommendation.schema.json",
    "qru.json": "qru.schema.json",
    "manuscript_claims.json": "manuscript-claims.schema.json",
    "baselines.json": "baselines.schema.json",
    "resource_models.json": "resource-models.schema.json",
}


def _pointer(parts: tuple[str | int, ...]) -> str:
    if not parts:
        return ""
    escaped = [str(part).replace("~", "~0").replace("/", "~1") for part in parts]
    return "/" + "/".join(escaped)


def _walk_leaves(value: Any, parts: tuple[str | int, ...] = ()) -> Iterator[tuple[str, Any]]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield from _walk_leaves(child, (*parts, key))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _walk_leaves(child, (*parts, index))
    else:
        yield _pointer(parts), value


def _role(pointer: str) -> str:
    leaf = pointer.rsplit("/", 1)[-1]
    if leaf in {"$schema", "schema_version", "description", "release_id", "scenario_id"}:
        return "metadata"
    if pointer.startswith("/claims/"):
        return "mapping"
    if leaf == "include_qru_case":
        return "release_guard"
    return "scientific"


@dataclass
class ConsumptionRecord:
    path: str
    pointer: str
    role: str
    consumers: set[str] = field(default_factory=set)


class _TrackedMapping(Mapping[str, Any]):
    def __init__(
        self,
        value: dict[str, Any],
        *,
        registry: ConfigRegistry,
        relative_path: str,
        parts: tuple[str | int, ...],
        consumer: str,
    ) -> None:
        self._value = value
        self._registry = registry
        self._relative_path = relative_path
        self._parts = parts
        self._consumer = consumer

    def __getitem__(self, key: str) -> Any:
        value = self._value[key]
        return self._registry._wrap(
            value,
            relative_path=self._relative_path,
            parts=(*self._parts, key),
            consumer=self._consumer,
        )

    def __iter__(self) -> Iterator[str]:
        return iter(self._value)

    def __len__(self) -> int:
        return len(self._value)

    def raw_copy(self) -> dict[str, Any]:
        return copy.deepcopy(self._value)


class _TrackedSequence(Sequence[Any]):
    def __init__(
        self,
        value: list[Any],
        *,
        registry: ConfigRegistry,
        relative_path: str,
        parts: tuple[str | int, ...],
        consumer: str,
    ) -> None:
        self._value = value
        self._registry = registry
        self._relative_path = relative_path
        self._parts = parts
        self._consumer = consumer

    def __getitem__(self, index: int | slice) -> Any:
        if isinstance(index, slice):
            indices = range(*index.indices(len(self._value)))
            return [self[item] for item in indices]
        value = self._value[index]
        return self._registry._wrap(
            value,
            relative_path=self._relative_path,
            parts=(*self._parts, index),
            consumer=self._consumer,
        )

    def __len__(self) -> int:
        return len(self._value)


class ConfigRegistry:
    """Validate versioned configurations and record leaf values read by build stages."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.config_root = self.root / "configs"
        self.schema_root = self.root / "schemas" / "v1"
        self._payloads: dict[str, dict[str, Any]] = {}
        self._records: dict[tuple[str, str], ConsumptionRecord] = {}
        self._validate_all()

    def _schema_name(self, path: Path) -> str:
        relative = path.relative_to(self.config_root)
        if relative.parts[0] == "grover" and len(relative.parts) == 2:
            return "grover-scenario.schema.json"
        try:
            return _SCHEMA_BY_CONFIG[relative.as_posix()]
        except KeyError as exc:
            raise ValueError(f"No release schema registered for {relative.as_posix()}") from exc

    def _validate_all(self) -> None:
        paths = sorted(self.config_root.rglob("*.json"))
        if not paths:
            raise ValueError("No configuration files found.")
        for path in paths:
            schema_name = self._schema_name(path)
            schema = json.loads((self.schema_root / schema_name).read_text(encoding="utf-8"))
            payload = json.loads(path.read_text(encoding="utf-8"))
            errors = sorted(
                Draft202012Validator(schema).iter_errors(payload), key=lambda e: list(e.path)
            )
            if errors:
                first = errors[0]
                location = _pointer(tuple(first.path)) or "/"
                raise ValueError(
                    f"Invalid configuration {path.relative_to(self.root)} at {location}: {first.message}"
                )
            relative = path.relative_to(self.root).as_posix()
            self._payloads[relative] = payload
            for pointer, _value in _walk_leaves(payload):
                role = _role(pointer)
                consumers = {"schema_validator"} if role == "metadata" else set()
                self._records[(relative, pointer)] = ConsumptionRecord(
                    path=relative,
                    pointer=pointer,
                    role=role,
                    consumers=consumers,
                )
        self._validate_semantics()

    def _validate_semantics(self) -> None:
        grover = self._payloads["configs/grover.json"]
        if grover["audit_log2_max"] <= grover["audit_log2_min"]:
            raise ValueError(
                "Invalid configuration configs/grover.json: audit_log2_max must exceed "
                "audit_log2_min."
            )
        required_figure_max = max(grover["audit_log2_max"], grover["preimage_example_log2_N"])
        if grover["figure_log2_max"] < required_figure_max:
            raise ValueError(
                "Invalid configuration configs/grover.json: figure_log2_max must cover "
                "the audit range and preimage example."
            )

        for relative in ("configs/hhl.json", "configs/recommendation.json"):
            payload = self._payloads[relative]
            if payload["N_max_exp"] <= payload["N_min_exp"]:
                raise ValueError(
                    f"Invalid configuration {relative}: N_max_exp must exceed N_min_exp."
                )

        for relative, payload in self._payloads.items():
            if relative.startswith("configs/grover/"):
                expected = Path(relative).stem
                if payload["scenario_id"] != expected:
                    raise ValueError(
                        f"Invalid configuration {relative}: scenario_id must match filename "
                        f"({expected})."
                    )

        qru = self._payloads["configs/qru.json"]
        if qru["precision_grid"]["target_error_min"] >= qru["precision_grid"]["target_error_max"]:
            raise ValueError(
                "Invalid configuration configs/qru.json: target_error_min must be smaller than target_error_max."
            )
        if not (
            qru["precision_grid"]["target_error_min"]
            <= qru["precision_grid"]["representative_error"]
            <= qru["precision_grid"]["target_error_max"]
        ):
            raise ValueError(
                "Invalid configuration configs/qru.json: representative_error must lie inside the target-error grid."
            )
        if qru["fit_domain"]["minimum_calls"] >= qru["fit_domain"]["maximum_calls"]:
            raise ValueError(
                "Invalid configuration configs/qru.json: minimum_calls must be smaller than maximum_calls."
            )

        claims = self._payloads["configs/manuscript_claims.json"]["claims"]
        claim_ids = [item["claim_id"] for item in claims]
        duplicates = sorted({claim_id for claim_id in claim_ids if claim_ids.count(claim_id) > 1})
        if duplicates:
            raise ValueError(
                "Invalid configuration configs/manuscript_claims.json: duplicate claim_id(s): "
                + ", ".join(duplicates)
            )

    def get(self, relative: str, *, consumer: str) -> Mapping[str, Any]:
        normalized = relative if relative.startswith("configs/") else f"configs/{relative}"
        try:
            payload = self._payloads[normalized]
        except KeyError as exc:
            raise KeyError(f"Unknown configuration: {normalized}") from exc
        return _TrackedMapping(
            payload,
            registry=self,
            relative_path=normalized,
            parts=(),
            consumer=consumer,
        )

    def raw(self, relative: str) -> dict[str, Any]:
        normalized = relative if relative.startswith("configs/") else f"configs/{relative}"
        return copy.deepcopy(self._payloads[normalized])

    def paths(self) -> list[Path]:
        return [self.root / relative for relative in sorted(self._payloads)]

    def _wrap(
        self,
        value: Any,
        *,
        relative_path: str,
        parts: tuple[str | int, ...],
        consumer: str,
    ) -> Any:
        if isinstance(value, dict):
            return _TrackedMapping(
                value,
                registry=self,
                relative_path=relative_path,
                parts=parts,
                consumer=consumer,
            )
        if isinstance(value, list):
            return _TrackedSequence(
                value,
                registry=self,
                relative_path=relative_path,
                parts=parts,
                consumer=consumer,
            )
        pointer = _pointer(parts)
        self._records[(relative_path, pointer)].consumers.add(consumer)
        return value

    def assert_release_closed(self) -> None:
        release = self.raw("configs/release.json")
        if release["include_qru_case"] is not True:
            raise ValueError("Release requires include_qru_case=true.")
        unused = [
            record
            for record in self._records.values()
            if record.role in {"scientific", "mapping", "release_guard"} and not record.consumers
        ]
        if unused:
            locations = ", ".join(f"{item.path}#{item.pointer}" for item in unused[:12])
            raise RuntimeError(f"Validated configuration fields were not consumed: {locations}")

    def report(self, dependencies: dict[str, list[str]]) -> dict[str, Any]:
        rows = []
        for key in sorted(self._records):
            record = self._records[key]
            family = Path(record.path).name.split(".", 1)[0]
            if record.path.startswith("configs/grover/") or record.path.endswith("grover.json"):
                family = "grover"
            elif record.path.endswith("qru.json"):
                family = "qru"
            rows.append(
                {
                    "config_path": record.path,
                    "json_pointer": record.pointer,
                    "role": record.role,
                    "consumers": sorted(record.consumers),
                    "dependent_artifacts": dependencies.get(family, []),
                    "status": "consumed" if record.consumers else "unused",
                }
            )
        return {
            "schema_version": SCHEMA_VERSION,
            "all_release_fields_consumed": all(row["status"] == "consumed" for row in rows),
            "fields": rows,
        }

    def write_report(self, path: Path, dependencies: dict[str, list[str]]) -> dict[str, Any]:
        payload = self.report(dependencies)
        write_json(path, payload)
        return payload
