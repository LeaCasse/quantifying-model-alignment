from __future__ import annotations

from functools import partial

from ..runtime import (
    ABLATION_COHERENCE_CSV,
    ABLATION_FEATURES_CSV,
    ABLATION_GEOMETRY_CSV,
    ABLATION_OUTPUTS,
    ABLATION_SUMMARY_JSON,
    parallel_map,
    read_json,
    write_csv,
    write_json,
)
from .coherence import interface_rows
from .config import AblationConfig, experiment_fingerprint, validate
from .feature import feature_task, target_values
from .geometry import geometry_task
from .summary import summarize

__all__ = ["AblationConfig", "interface_rows", "run", "target_values"]


def run(
    *,
    recompute: bool = False,
    workers: int = 1,
    config: AblationConfig | None = None,
) -> dict[str, object]:
    configuration = config or AblationConfig()
    validate(configuration, workers)
    current = experiment_fingerprint(configuration)
    if not recompute and ABLATION_OUTPUTS.current("fingerprint", current):
        return read_json(ABLATION_SUMMARY_JSON)

    feature_worker = partial(feature_task, config=configuration)
    feature_rows = [
        row
        for task_rows in parallel_map(feature_worker, range(configuration.n_tasks), workers=workers)
        for row in task_rows
    ]
    geometry_worker = partial(geometry_task, config=configuration)
    geometry_rows = [
        row
        for task_rows in parallel_map(
            geometry_worker, range(configuration.n_tasks), workers=workers
        )
        for row in task_rows
    ]
    coherence_rows = interface_rows(configuration)
    result = summarize(
        configuration,
        feature_rows,
        geometry_rows,
        coherence_rows,
        current,
    )
    write_csv(ABLATION_FEATURES_CSV, feature_rows)
    write_csv(ABLATION_GEOMETRY_CSV, geometry_rows)
    write_csv(ABLATION_COHERENCE_CSV, coherence_rows)
    write_json(ABLATION_SUMMARY_JSON, result)
    return result
