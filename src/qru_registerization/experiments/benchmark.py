from __future__ import annotations

from ..training import InterlacedGrid, interlaced_grid
from ..validation.protocol import (
    PROTOCOL_VERSION,
    THRESHOLDED_METHODS,
    ValidationConfig,
    config_fingerprint,
    train_task,
)
from ..validation.report import (
    apply_thresholds,
    build_summary,
    calibrate_threshold,
    flat_metrics,
    representative_index,
)
from .runtime import (
    BENCHMARK_CACHE,
    BENCHMARK_METRICS_CSV,
    BENCHMARK_RESULTS,
    BENCHMARK_SUMMARY_JSON,
    REPRESENTATIVE_JSON,
    benchmark_checkpoint,
    clear_cache,
    fingerprint,
    implementation_digest,
    json_matches,
    parallel_map,
    read_json,
    write_csv,
    write_json,
)


def _implementation_digest() -> str:
    return implementation_digest(
        "experiments/runtime.py",
        "qru.py",
        "quaternion_geometry.py",
        "readout_geometry.py",
        "gauge_regularization.py",
        "training.py",
        "validation/protocol.py",
        "validation/report.py",
        "experiments/benchmark.py",
    )


def benchmark_fingerprint(config: ValidationConfig) -> str:
    return fingerprint(
        {
            "protocol_version": PROTOCOL_VERSION,
            "configuration": config_fingerprint(config),
            "implementation_digest": _implementation_digest(),
        }
    )


def _record_is_current(path, current_fingerprint: str) -> bool:
    return json_matches(path, "benchmark_fingerprint", current_fingerprint)


def _outputs_are_current(config: ValidationConfig) -> bool:
    return BENCHMARK_RESULTS.current("fingerprint", benchmark_fingerprint(config))


def _worker(arguments: tuple[int, ValidationConfig, InterlacedGrid, str]):
    task, config, split, current_fingerprint = arguments
    record = train_task(task, config, split)
    record["benchmark_fingerprint"] = current_fingerprint
    record["implementation_digest"] = _implementation_digest()
    return task, record


def ensure_checkpoints(
    config: ValidationConfig, *, recompute: bool = False, workers: int = 1
) -> None:
    BENCHMARK_CACHE.mkdir(parents=True, exist_ok=True)
    if recompute:
        clear_cache(BENCHMARK_CACHE, "task_*.json")
    split = interlaced_grid(config.n_per_split)
    current_fingerprint = benchmark_fingerprint(config)
    pending = [
        task
        for task in range(config.n_tasks)
        if not _record_is_current(benchmark_checkpoint(task), current_fingerprint)
    ]
    arguments = [(task, config, split, current_fingerprint) for task in pending]
    for task, record in parallel_map(_worker, arguments, workers=workers):
        write_json(benchmark_checkpoint(task), record)


def _load_records(config: ValidationConfig) -> list[dict[str, object]]:
    records = []
    current_fingerprint = benchmark_fingerprint(config)
    for task in range(config.n_tasks):
        path = benchmark_checkpoint(task)
        if not _record_is_current(path, current_fingerprint):
            raise FileNotFoundError(f"missing or stale benchmark cache: {path.name}")
        records.append(read_json(path))
    return records


def _finalize(config: ValidationConfig) -> dict[str, object]:
    records = _load_records(config)
    thresholds = {
        method: calibrate_threshold(records, method, config) for method in THRESHOLDED_METHODS
    }
    apply_thresholds(records, thresholds)

    representative = records[representative_index(records)]
    metrics = [flat_metrics(record) for record in records]
    summary = build_summary(
        records,
        config,
        thresholds,
        representative_task=int(representative["task"]),
        candidates_count=sum(len(record["candidate_fits"]) for record in records),
    )
    summary["fingerprint"] = benchmark_fingerprint(config)
    summary["implementation_digest"] = _implementation_digest()

    write_csv(BENCHMARK_METRICS_CSV, metrics)
    write_json(REPRESENTATIVE_JSON, representative)
    write_json(BENCHMARK_SUMMARY_JSON, summary)
    return summary


def run(
    *,
    recompute: bool = False,
    config: ValidationConfig | None = None,
    workers: int = 1,
) -> dict[str, object]:
    config = ValidationConfig() if config is None else config
    if not recompute and _outputs_are_current(config):
        return read_json(BENCHMARK_SUMMARY_JSON)
    ensure_checkpoints(config, recompute=recompute, workers=workers)
    return _finalize(config)
