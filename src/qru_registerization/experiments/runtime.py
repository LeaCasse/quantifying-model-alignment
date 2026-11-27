from __future__ import annotations

import csv
import hashlib
import json
import os
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path


def repository_root() -> Path:
    """Locate the repository root from the environment, cwd, or package path."""
    candidates: list[Path] = []
    configured = os.environ.get("QRU_REPO_ROOT")
    if configured:
        candidates.append(Path(configured).expanduser().resolve())
    candidates.extend([Path.cwd().resolve(), *Path(__file__).resolve().parents])
    for candidate in candidates:
        if (candidate / "pyproject.toml").is_file() and (
            candidate / "src" / "qru_registerization"
        ).is_dir():
            return candidate
    raise RuntimeError("run from the repository root or set QRU_REPO_ROOT")


ROOT = repository_root()
PACKAGE = ROOT / "src" / "qru_registerization"
DIAGNOSTIC_FIGURES = ROOT / "outputs" / "qru_experiments" / "figures"
GEOMETRIC_RESULTS = ROOT / "results" / "geometric"
COHERENT_RESULTS = ROOT / "results" / "coherent"
ABLATION_RESULTS = ROOT / "results" / "ablation"

BENCHMARK_CACHE = GEOMETRIC_RESULTS / "cache" / "benchmark"
REGULARIZATION_CACHE = GEOMETRIC_RESULTS / "cache" / "regularization"
REGISTER_CACHE = COHERENT_RESULTS / "cache" / "register"

GAUGE_STRESS_CSV = GEOMETRIC_RESULTS / "gauge_stress.csv"
GAUGE_STRESS_JSON = GEOMETRIC_RESULTS / "gauge_stress.json"
BENCHMARK_METRICS_CSV = GEOMETRIC_RESULTS / "benchmark_metrics.csv"
BENCHMARK_SUMMARY_JSON = GEOMETRIC_RESULTS / "benchmark_summary.json"
REPRESENTATIVE_JSON = GEOMETRIC_RESULTS / "representative.json"
REGULARIZATION_GRID_CSV = GEOMETRIC_RESULTS / "regularization_grid.csv"
REGULARIZATION_SELECTED_CSV = GEOMETRIC_RESULTS / "regularization_selected.csv"
REGULARIZATION_SUMMARY_JSON = GEOMETRIC_RESULTS / "regularization_summary.json"

INTERFACE_RESOURCES_CSV = COHERENT_RESULTS / "interface_resources.csv"
INTERFACE_SUMMARY_JSON = COHERENT_RESULTS / "interface_summary.json"
REGISTER_TASKS_CSV = COHERENT_RESULTS / "register_tasks.csv"
REGISTER_SUMMARY_JSON = COHERENT_RESULTS / "register_summary.json"

ABLATION_FEATURES_CSV = ABLATION_RESULTS / "features.csv"
ABLATION_GEOMETRY_CSV = ABLATION_RESULTS / "geometry.csv"
ABLATION_COHERENCE_CSV = ABLATION_RESULTS / "coherence.csv"
ABLATION_SUMMARY_JSON = ABLATION_RESULTS / "summary.json"


@dataclass(frozen=True)
class ResultSet:
    """Files defining one reusable experiment result."""

    summary: Path
    data: tuple[Path, ...] = ()

    def current(self, key: str, value: object) -> bool:
        return all(path.is_file() for path in self.data) and json_matches(self.summary, key, value)

    def load(self) -> dict[str, object]:
        return read_json(self.summary)


GAUGE_RESULTS = ResultSet(GAUGE_STRESS_JSON, (GAUGE_STRESS_CSV,))
BENCHMARK_RESULTS = ResultSet(
    BENCHMARK_SUMMARY_JSON,
    (BENCHMARK_METRICS_CSV, REPRESENTATIVE_JSON),
)
REGULARIZATION_RESULTS = ResultSet(
    REGULARIZATION_SUMMARY_JSON,
    (REGULARIZATION_GRID_CSV, REGULARIZATION_SELECTED_CSV),
)
RESOURCE_RESULTS = ResultSet(INTERFACE_SUMMARY_JSON, (INTERFACE_RESOURCES_CSV,))
REGISTER_RESULTS = ResultSet(REGISTER_SUMMARY_JSON, (REGISTER_TASKS_CSV,))
ABLATION_OUTPUTS = ResultSet(
    ABLATION_SUMMARY_JSON,
    (ABLATION_FEATURES_CSV, ABLATION_GEOMETRY_CSV, ABLATION_COHERENCE_CSV),
)


def benchmark_checkpoint(task: int) -> Path:
    return BENCHMARK_CACHE / f"task_{task:03d}.json"


def regularization_checkpoint(task: int) -> Path:
    return REGULARIZATION_CACHE / f"task_{task:03d}.json"


def register_checkpoint(task: int) -> Path:
    return REGISTER_CACHE / f"task_{task:03d}.json"


def fingerprint(payload: Mapping[str, object], *, length: int = 16) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()[:length]


def source_digest(paths: Sequence[str | Path], *, length: int = 16) -> str:
    """Hash source paths and contents so cached results track implementations."""
    digest = hashlib.sha256()
    for path in sorted(Path(path).resolve() for path in paths):
        if not path.is_file():
            raise FileNotFoundError(path)
        try:
            label = path.relative_to(ROOT).as_posix()
        except ValueError:
            label = path.name
        digest.update(label.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()[:length]


def implementation_digest(*relative_paths: str, length: int = 16) -> str:
    """Hash scientific modules relative to ``src/qru_registerization``."""
    return source_digest([PACKAGE / path for path in relative_paths], length=length)


def write_json(path: str | Path, value: Mapping[str, object]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


def read_json(path: str | Path) -> dict[str, object]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path: str | Path, rows: Sequence[Mapping[str, object]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        output.write_text("", encoding="utf-8")
        return
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def json_matches(path: Path, key: str, value: object) -> bool:
    if not path.is_file():
        return False
    try:
        return read_json(path).get(key) == value
    except (OSError, json.JSONDecodeError):
        return False


def clear_cache(directory: Path, pattern: str = "*.json") -> None:
    if directory.is_dir():
        for path in directory.glob(pattern):
            path.unlink()


def parallel_map[T, R](
    worker: Callable[[T], R],
    arguments: Iterable[T],
    *,
    workers: int,
) -> Iterator[R]:
    """Map a picklable worker serially or with a process pool."""
    if workers <= 0:
        raise ValueError("workers must be positive")
    if workers == 1:
        yield from map(worker, arguments)
        return
    with ProcessPoolExecutor(max_workers=workers) as executor:
        yield from executor.map(worker, arguments)
