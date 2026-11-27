from __future__ import annotations

from ...validation.protocol import ValidationConfig
from ..benchmark import ensure_checkpoints
from ..runtime import (
    REGULARIZATION_CACHE,
    REGULARIZATION_GRID_CSV,
    REGULARIZATION_RESULTS,
    REGULARIZATION_SELECTED_CSV,
    REGULARIZATION_SUMMARY_JSON,
    json_matches,
    parallel_map,
    read_json,
    regularization_checkpoint,
    write_csv,
    write_json,
)
from .config import (
    RegularizationConfig,
    optimization_fingerprint,
    result_fingerprint,
    validate,
)
from .summary import (
    build_summary,
    compact_candidate,
    compact_selected,
    flatten_candidate,
    selected_row,
)
from .task import run_task

__all__ = [
    "RegularizationConfig",
    "optimization_fingerprint",
    "result_fingerprint",
    "run",
]


def _outputs_are_current(
    config: RegularizationConfig,
    validation_config: ValidationConfig,
) -> bool:
    return REGULARIZATION_RESULTS.current(
        "fingerprint", result_fingerprint(config, validation_config)
    )


def run(
    *,
    recompute: bool = False,
    workers: int = 1,
    config: RegularizationConfig | None = None,
    validation_config: ValidationConfig | None = None,
) -> dict[str, object]:
    config = RegularizationConfig() if config is None else config
    validation_config = ValidationConfig() if validation_config is None else validation_config
    validate(config, workers)

    if not recompute and _outputs_are_current(config, validation_config):
        return read_json(REGULARIZATION_SUMMARY_JSON)

    ensure_checkpoints(validation_config, recompute=recompute, workers=workers)
    current_fingerprint = result_fingerprint(config, validation_config)
    REGULARIZATION_CACHE.mkdir(parents=True, exist_ok=True)
    pending = [
        task
        for task in range(validation_config.n_tasks)
        if recompute
        or not json_matches(regularization_checkpoint(task), "fingerprint", current_fingerprint)
    ]
    arguments = [(task, config, validation_config, recompute) for task in pending]
    for task, record in parallel_map(run_task, arguments, workers=workers):
        write_json(regularization_checkpoint(task), record)

    records = [
        read_json(regularization_checkpoint(task)) for task in range(validation_config.n_tasks)
    ]
    full_candidates = [
        flatten_candidate(record, candidate)
        for record in records
        for candidate in record["candidates"]
    ]
    full_selected = [selected_row(record) for record in records]
    summary = build_summary(records, full_selected, config, validation_config)
    write_csv(
        REGULARIZATION_GRID_CSV,
        [compact_candidate(row) for row in full_candidates],
    )
    write_csv(
        REGULARIZATION_SELECTED_CSV,
        [compact_selected(row) for row in full_selected],
    )
    write_json(REGULARIZATION_SUMMARY_JSON, summary)
    return summary
