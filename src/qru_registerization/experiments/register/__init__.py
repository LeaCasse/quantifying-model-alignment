from __future__ import annotations

from ...validation.protocol import ValidationConfig
from ..benchmark import ensure_checkpoints
from ..resources import (
    DEFAULT_GAMMA,
    DEFAULT_PRECISIONS,
    build_resource_profile,
    load_profile,
)
from ..resources import run as run_resources
from ..runtime import (
    INTERFACE_RESOURCES_CSV,
    REGISTER_CACHE,
    REGISTER_RESULTS,
    REGISTER_SUMMARY_JSON,
    REGISTER_TASKS_CSV,
    json_matches,
    parallel_map,
    read_json,
    register_checkpoint,
    write_csv,
    write_json,
)
from .config import (
    RegisterConfig,
    experiment_fingerprint,
    selected_lambdas,
    validate,
)
from .evaluation import _decoded_values, _point_statistics, run_task
from .summary import build_summary

__all__ = [
    "RegisterConfig",
    "_decoded_values",
    "_point_statistics",
    "run",
]


def _resource_rows(config: RegisterConfig) -> list[dict[str, object]]:
    if config.precisions == DEFAULT_PRECISIONS and config.gamma == DEFAULT_GAMMA:
        run_resources()
        return [dict(row) for row in load_profile()]
    return build_resource_profile(config.precisions, gamma=config.gamma)


def run(
    *,
    recompute: bool = False,
    refit_benchmark: bool = False,
    workers: int = 1,
    config: RegisterConfig | None = None,
    validation_config: ValidationConfig | None = None,
) -> dict[str, object]:
    """Run or reuse the multi-task coherent-register experiment."""
    config = RegisterConfig() if config is None else config
    validation_config = ValidationConfig() if validation_config is None else validation_config
    validate(config, workers)
    resource_rows = _resource_rows(config)
    current_fingerprint = experiment_fingerprint(config, validation_config)

    outputs_current = INTERFACE_RESOURCES_CSV.is_file() and REGISTER_RESULTS.current(
        "fingerprint", current_fingerprint
    )
    if not recompute and outputs_current:
        return read_json(REGISTER_SUMMARY_JSON)

    lambdas = selected_lambdas(validation_config)
    ensure_checkpoints(
        validation_config,
        recompute=refit_benchmark,
        workers=workers,
    )
    REGISTER_CACHE.mkdir(parents=True, exist_ok=True)
    pending = [
        task
        for task in range(validation_config.n_tasks)
        if recompute
        or not json_matches(register_checkpoint(task), "fingerprint", current_fingerprint)
    ]
    arguments = [
        (task, lambdas[task], config, validation_config, current_fingerprint) for task in pending
    ]
    for task, record in parallel_map(run_task, arguments, workers=workers):
        write_json(register_checkpoint(task), record)

    records = [read_json(register_checkpoint(task)) for task in range(validation_config.n_tasks)]
    task_rows = [row for record in records for row in record["metrics"]]
    summary = build_summary(
        records,
        task_rows,
        resource_rows,
        config,
        validation_config,
        current_fingerprint,
    )
    write_csv(REGISTER_TASKS_CSV, task_rows)
    write_json(REGISTER_SUMMARY_JSON, summary)
    return summary
