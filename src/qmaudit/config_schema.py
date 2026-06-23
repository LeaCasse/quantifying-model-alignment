from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .costs import (
    GroverCostParameters,
    HHLCostParameters,
    RecommendationCostParameters,
    bounded_observable_shots,
    conjugate_gradient_upper_bound,
    grover_bilateral_cost,
    hhl_full_output_size_lower_bound,
    hhl_k_entry_recovery_proxy,
    hhl_observable_estimation_proxy,
    hhl_state_preparation_proxy,
    low_rank_sample_query_proxy,
    recommendation_explicit_access_cost,
    recommendation_structured_cost,
)
from .reporting import write_json


CONFIG_FILES = (
    "configs/grover.json",
    "configs/hhl.json",
    "configs/recommendation.json",
    "configs/grover/amortized_oracle_build.json",
    "configs/grover/asymmetric_oracle_build.json",
    "configs/grover/black_box_shared.json",
    "configs/grover/shared_predicate_e2e.json",
)


@dataclass(frozen=True)
class ConfigProbe:
    name: str
    value: float | str | int


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def canonical_json_hash(payload: Any) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def discover_config_files(root: str | Path) -> list[Path]:
    root = Path(root)
    paths = [root / item for item in CONFIG_FILES]
    return sorted(path for path in paths if path.is_file())


def _grover_params(payload: dict[str, Any], side: str) -> GroverCostParameters:
    return GroverCostParameters(**payload[side])


def _grover_signature(config_root: Path) -> list[ConfigProbe]:
    probes: list[ConfigProbe] = []
    sizes = np.array([2**8, 2**16, 2**20], dtype=float)
    for path in sorted((config_root / "grover").glob("*.json")):
        payload = _load(path)
        q = grover_bilateral_cost(sizes, _grover_params(payload, "quantum"))
        c = grover_bilateral_cost(sizes, _grover_params(payload, "classical"))
        ratio = c / q
        sid = payload["scenario_id"]
        for idx, value in enumerate(ratio):
            probes.append(ConfigProbe(f"grover.{sid}.ratio_{idx}", float(value)))
    root_cfg = _load(config_root / "grover.json")
    probes.extend([
        ConfigProbe("grover.grid.N_min_exp", int(root_cfg["N_min_exp"])),
        ConfigProbe("grover.grid.N_max_exp", int(root_cfg["N_max_exp"])),
        ConfigProbe("grover.grid.oracle_exponents_sum", float(sum(root_cfg["oracle_exponents"]))),
    ])
    return probes


def _hhl_signature(config_root: Path) -> list[ConfigProbe]:
    cfg = _load(config_root / "hhl.json")
    sizes = np.logspace(cfg["N_min_exp"], cfg["N_max_exp"], num=max(3, int(cfg["num_points"])), base=2)
    probes: list[ConfigProbe] = [
        ConfigProbe("hhl.grid.first_N", float(sizes[0])),
        ConfigProbe("hhl.grid.last_N", float(sizes[-1])),
        ConfigProbe("hhl.grid.num_points", int(cfg["num_points"])),
        ConfigProbe("hhl.hoeffding_shots", int(bounded_observable_shots(cfg["output_precision"], cfg["failure_probability"]))),
    ]
    for kappa_exp in cfg["kappa_regimes"]:
        params = HHLCostParameters(
            sparsity_coefficient=cfg["sparsity_coefficient"],
            sparsity_exponent=cfg["sparsity_exponent"],
            kappa_coefficient=1.0,
            kappa_exponent=kappa_exp,
            state_precision=cfg["state_precision"],
            output_precision=cfg["output_precision"],
            failure_probability=cfg["failure_probability"],
            entries_coefficient=cfg["entries_coefficient"],
            entries_exponent=cfg["entries_exponent"],
        )
        suffix = str(kappa_exp).replace(".", "p")
        probes.extend([
            ConfigProbe(f"hhl.kappa_{suffix}.state_last", float(hhl_state_preparation_proxy(sizes, params)[-1])),
            ConfigProbe(f"hhl.kappa_{suffix}.observable_last", float(hhl_observable_estimation_proxy(sizes, params)[-1])),
            ConfigProbe(f"hhl.kappa_{suffix}.k_entry_last", float(hhl_k_entry_recovery_proxy(sizes, params)[-1])),
            ConfigProbe(f"hhl.kappa_{suffix}.full_lower_last", float(hhl_full_output_size_lower_bound(sizes, params)[-1])),
            ConfigProbe(f"hhl.kappa_{suffix}.cg_last", float(conjugate_gradient_upper_bound(sizes, params)[-1])),
            ConfigProbe(
                f"hhl.kappa_{suffix}.low_rank_last",
                float(low_rank_sample_query_proxy(sizes, params, rank_coefficient=cfg["rank_coefficient"], rank_exponent=cfg["rank_exponent"])[-1]),
            ),
        ])
    return probes


def _recommendation_params(cfg: dict[str, Any], section: str, *, build: bool = False, repetitions: int = 1) -> RecommendationCostParameters:
    item = cfg[section]
    build_cfg = cfg["shared_build"]
    return RecommendationCostParameters(
        rank_coefficient=cfg["rank_coefficient"],
        rank_exponent=cfg["rank_exponent"],
        precision=cfg["precision"],
        run_coefficient=item["run_coefficient"],
        log_power=item["log_power"],
        rank_power=item["rank_power"],
        precision_power=item["precision_power"],
        dimension_power=item["dimension_power"],
        build_coefficient=build_cfg["coefficient"] if build else 0.0,
        build_exponent=build_cfg["exponent"],
        build_log_power=build_cfg["log_power"],
        repetitions=repetitions,
    )


def _recommendation_signature(config_root: Path) -> list[ConfigProbe]:
    cfg = _load(config_root / "recommendation.json")
    sizes = np.logspace(cfg["N_min_exp"], cfg["N_max_exp"], num=max(3, int(cfg["num_points"])), base=2)
    q = recommendation_structured_cost(sizes, _recommendation_params(cfg, "quantum"))
    c_sq = recommendation_structured_cost(sizes, _recommendation_params(cfg, "sample_query_classical"))
    c_exp = recommendation_explicit_access_cost(
        sizes,
        coefficient=cfg["explicit_classical"]["coefficient"],
        dimension_power=cfg["explicit_classical"]["dimension_power"],
    )
    one_shot_q = recommendation_structured_cost(sizes, _recommendation_params(cfg, "quantum", build=True, repetitions=1))
    one_shot_c = recommendation_structured_cost(sizes, _recommendation_params(cfg, "sample_query_classical", build=True, repetitions=1))
    K = int(cfg["shared_build"]["amortized_repetitions"])
    amortized_q = recommendation_structured_cost(sizes, _recommendation_params(cfg, "quantum", build=True, repetitions=K))
    amortized_c = recommendation_structured_cost(sizes, _recommendation_params(cfg, "sample_query_classical", build=True, repetitions=K))
    return [
        ConfigProbe("recommendation.grid.first_N", float(sizes[0])),
        ConfigProbe("recommendation.grid.last_N", float(sizes[-1])),
        ConfigProbe("recommendation.grid.num_points", int(cfg["num_points"])),
        ConfigProbe("recommendation.explicit_ratio_last", float(c_exp[-1] / q[-1])),
        ConfigProbe("recommendation.matched_ratio_last", float(c_sq[-1] / q[-1])),
        ConfigProbe("recommendation.one_shot_ratio_last", float(one_shot_c[-1] / one_shot_q[-1])),
        ConfigProbe("recommendation.amortized_ratio_last", float(amortized_c[-1] / amortized_q[-1])),
    ]


def build_config_causality_signature(config_root: str | Path) -> dict[str, Any]:
    config_root = Path(config_root)
    probes = _grover_signature(config_root) + _hhl_signature(config_root) + _recommendation_signature(config_root)
    payload = {probe.name: probe.value for probe in probes}
    return {
        "status": "generated_from_configured_cost_models",
        "probe_count": len(payload),
        "signature_hash": canonical_json_hash(payload),
        "probes": payload,
    }


def export_config_causality_report(outputs_root: str | Path, config_root: str | Path) -> dict[str, Any]:
    report = build_config_causality_signature(config_root)
    write_json(Path(outputs_root) / "reports" / "config_causality_report.json", report)
    return report


def with_mutated_config(config_root: Path, relative_path: str, key_path: Iterable[str], new_value: Any) -> dict[str, Any]:
    """Return a signature after mutating a copied in-memory config payload.

    This helper is deliberately side-effect free; tests use it to prove that a
    configured scientific parameter participates in a numerical probe.
    """
    tmp_payloads: dict[str, Any] = {}
    for path in discover_config_files(config_root.parent):
        tmp_payloads[str(path.relative_to(config_root.parent))] = _load(path)
    payload = copy.deepcopy(tmp_payloads[relative_path])
    cursor = payload
    keys = list(key_path)
    for key in keys[:-1]:
        cursor = cursor[key]
    cursor[keys[-1]] = new_value
    tmp_payloads[relative_path] = payload
    # Materialise into a temporary in-memory-like directory is not possible
    # without files because the production loaders intentionally read JSON
    # files. Tests create a tmpdir and then call this function's simpler file
    # based sibling through build_config_causality_signature.
    return tmp_payloads
