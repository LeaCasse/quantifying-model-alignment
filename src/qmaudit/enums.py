from __future__ import annotations

from enum import Enum


class OutputType(str, Enum):
    CLASSICAL_BIT = "classical_bit"
    CLASSICAL_INDEX = "classical_index"
    CLASSICAL_SCALAR = "classical_scalar"
    CLASSICAL_VECTOR = "classical_vector"
    QUANTUM_STATE = "quantum_state"
    SAMPLE = "sample"
    EXPECTATION_VALUE = "expectation_value"


class AccessType(str, Enum):
    EXPLICIT = "explicit"
    RANDOM_ACCESS = "random_access"
    SEQUENTIAL = "sequential"
    BLACK_BOX = "black_box"
    QUANTUM_ORACLE = "quantum_oracle"
    SAMPLE_QUERY = "sample_query"
    QRAM = "qram"


class ResourceType(str, Enum):
    QUERY = "query"
    GATE = "gate"
    DEPTH = "depth"
    MEMORY = "memory"
    SHOTS = "shots"
    PREPROCESSING = "preprocessing"
    WALL_TIME = "wall_time"
