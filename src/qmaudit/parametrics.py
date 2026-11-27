from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ParameterScaling:
    parameter: str
    coefficient: float
    dimension_exponent: float
    normalization: str

    def __post_init__(self) -> None:
        if not self.parameter.strip() or not self.normalization.strip():
            raise ValueError("Parameter scaling names and normalizations must not be empty.")
        if not math.isfinite(self.coefficient) or self.coefficient <= 0:
            raise ValueError("Parameter scaling coefficients must be finite and positive.")
        if not math.isfinite(self.dimension_exponent):
            raise ValueError("Parameter scaling exponents must be finite.")

    def to_dict(self) -> dict[str, Any]:
        exponent = 0.0 if self.dimension_exponent == 0.0 else self.dimension_exponent
        left = self.parameter if self.parameter == "D" else f"{self.parameter}(D)"
        return {
            "parameter": self.parameter,
            "coefficient": self.coefficient,
            "dimension_exponent": exponent,
            "normalization": self.normalization,
            "scaling": f"{left}=Theta(D^{exponent})",
        }


@dataclass(frozen=True)
class ParametricRatioScope:
    dimension_variable: str
    scalings: tuple[ParameterScaling, ...]
    quantum_cost_powers: dict[str, float]
    classical_cost_powers: dict[str, float]
    quantum_log_power: float
    classical_log_power: float

    def __post_init__(self) -> None:
        names = [item.parameter for item in self.scalings]
        if len(names) != len(set(names)):
            raise ValueError("Parameter scalings must have unique names.")
        if set(self.quantum_cost_powers) != set(names):
            raise ValueError("Quantum cost powers must cover every declared parameter scaling.")
        if set(self.classical_cost_powers) != set(names):
            raise ValueError("Classical cost powers must cover every declared parameter scaling.")
        values = [
            *self.quantum_cost_powers.values(),
            *self.classical_cost_powers.values(),
            self.quantum_log_power,
            self.classical_log_power,
        ]
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("Parametric cost powers must be finite.")

    @property
    def effective_dimension_exponent(self) -> float:
        by_name = {item.parameter: item for item in self.scalings}
        return float(
            sum(
                (self.classical_cost_powers[name] - self.quantum_cost_powers[name])
                * by_name[name].dimension_exponent
                for name in by_name
            )
        )

    @property
    def log_exponent_gap(self) -> float:
        return float(self.classical_log_power - self.quantum_log_power)

    def power_gap(self, parameter: str) -> float:
        return float(self.classical_cost_powers[parameter] - self.quantum_cost_powers[parameter])

    @property
    def fixed_parameters(self) -> tuple[str, ...]:
        return tuple(
            item.parameter
            for item in self.scalings
            if item.parameter != self.dimension_variable and item.dimension_exponent == 0.0
        )

    @property
    def cancelled_varying_parameters(self) -> tuple[str, ...]:
        return tuple(
            item.parameter
            for item in self.scalings
            if item.parameter != self.dimension_variable
            and item.dimension_exponent != 0.0
            and self.power_gap(item.parameter) == 0.0
        )

    @property
    def uncancelled_varying_parameters(self) -> tuple[str, ...]:
        return tuple(
            item.parameter
            for item in self.scalings
            if item.parameter != self.dimension_variable
            and item.dimension_exponent != 0.0
            and self.power_gap(item.parameter) != 0.0
        )

    @property
    def dimension_only_claim_valid(self) -> bool:
        return not self.uncancelled_varying_parameters

    def to_dict(self) -> dict[str, Any]:
        q = self.quantum_cost_powers
        c = self.classical_cost_powers
        varied = [item.parameter for item in self.scalings if item.dimension_exponent != 0.0]
        return {
            "varied": varied,
            "fixed": list(self.fixed_parameters),
            "cancelled_varying": list(self.cancelled_varying_parameters),
            "uncancelled_varying": list(self.uncancelled_varying_parameters),
            "parameter_scalings": {item.parameter: item.to_dict() for item in self.scalings},
            "quantum_cost_powers": dict(q),
            "classical_cost_powers": dict(c),
            "effective_dimension_exponent": self.effective_dimension_exponent,
            "log_exponent_gap": self.log_exponent_gap,
            "dimension_only_claim_valid": self.dimension_only_claim_valid,
            "ratio_monomial": " * ".join(f"{name}^{c[name] - q[name]}" for name in q),
            "normalization_locked": all(item.normalization for item in self.scalings),
        }
