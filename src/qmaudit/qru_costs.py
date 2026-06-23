from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class QRUCostParameters:
    n_train: int
    n_test: int
    parameters: int
    depth: int
    shots: int
    epochs: int
    batch_size: int
    gradient_evaluations_per_parameter: int = 2
    circuit_unit_cost: float = 1.0
    data_loading_cost: float = 0.0
    compile_cost: float = 0.0
    compile_amortization: int = 1

    def __post_init__(self) -> None:
        integer_fields = (self.n_train, self.n_test, self.parameters, self.depth, self.shots, self.epochs, self.batch_size, self.gradient_evaluations_per_parameter, self.compile_amortization)
        if any(value < 1 for value in integer_fields):
            raise ValueError("QRU integer cost parameters must be >= 1.")
        if any(not math.isfinite(value) or value < 0 for value in (self.circuit_unit_cost, self.data_loading_cost, self.compile_cost)):
            raise ValueError("QRU scalar costs must be finite and non-negative.")


def qru_inference_cost(p: QRUCostParameters) -> float:
    return p.n_test * p.shots * p.depth * p.circuit_unit_cost + p.data_loading_cost


def qru_parameter_shift_training_cost(p: QRUCostParameters) -> float:
    batches = math.ceil(p.n_train / p.batch_size)
    forward_factor = p.gradient_evaluations_per_parameter * p.parameters + 1
    compile_term = p.compile_cost / p.compile_amortization
    return p.epochs * batches * forward_factor * p.shots * p.depth * p.circuit_unit_cost + compile_term + p.data_loading_cost
