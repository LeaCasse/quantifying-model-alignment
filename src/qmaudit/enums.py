from __future__ import annotations

from enum import StrEnum


class _StringEnum(StrEnum):
    @classmethod
    def coerce(cls, value):
        if isinstance(value, cls):
            return value
        if value is None:
            return value
        try:
            return cls(str(value))
        except ValueError as error:
            allowed = ", ".join(item.value for item in cls)
            raise ValueError(
                f"Invalid {cls.__name__} value {value!r}; expected one of: {allowed}."
            ) from error


class OutputType(_StringEnum):
    CLASSICAL_BIT = "classical_bit"
    CLASSICAL_INDEX = "classical_index"
    CLASSICAL_SCALAR = "classical_scalar"
    CLASSICAL_VECTOR = "classical_vector"
    CLASSICAL_VECTOR_K = "classical_vector_k"
    FULL_CLASSICAL_VECTOR = "full_classical_vector"
    QUANTUM_STATE = "quantum_state"
    SAMPLE = "sample"
    EXPECTATION_VALUE = "expectation_value"


class AccessType(_StringEnum):
    EXPLICIT = "explicit"
    RANDOM_ACCESS = "random_access"
    SEQUENTIAL = "sequential"
    BLACK_BOX = "black_box"
    QUANTUM_ORACLE = "quantum_oracle"
    SAMPLE_QUERY = "sample_query"
    QRAM = "qram"


class ResourceType(_StringEnum):
    ABSTRACT_COST = "abstract_cost"
    QUERY = "query"
    GATE = "gate"
    GATES_1Q = "gates_1q"
    GATES_2Q = "gates_2q"
    DEPTH = "depth"
    SHOTS = "shots"
    MEASUREMENTS = "measurements"
    MEMORY = "memory"
    PREPROCESSING = "preprocessing"
    DATA_STRUCTURE_BUILD = "data_structure_build"
    WALL_TIME = "wall_time"


class InputType(_StringEnum):
    PREDICATE = "predicate"
    GENERIC = "input"
    EXPLICIT_CLASSICAL = "explicit_classical"
    SPARSE_CLASSICAL = "sparse_classical"
    SPARSE_SPD_LINEAR_SYSTEM = "sparse_spd_linear_system"
    AMPLITUDE_ENCODED_STATE = "amplitude_encoded_state"
    BASIS_ENCODED_STATE = "basis_encoded_state"
    BLOCK_ENCODED_MATRIX = "block_encoded_matrix"
    SAMPLE_QUERY_STRUCTURE = "sample_query_structure"
    QRAM_LOADED_DATA = "qram_loaded_data"
    LOW_RANK_PREFERENCE_MATRIX = "low_rank_preference_matrix"
    QROM_LOOKUP_TABLE = "qrom_lookup_table"


class OracleType(_StringEnum):
    NONE = "none"
    BOOLEAN_PREDICATE = "boolean_predicate"
    REVERSIBLE_PREDICATE = "reversible_predicate"
    PHASE_ORACLE = "phase_oracle"
    PHASE_OR_PREDICATE_ORACLE = "phase_or_predicate_oracle"
    SPARSE_MATRIX_ORACLE = "sparse_matrix_oracle"
    BLOCK_ENCODING = "block_encoding"
    STATE_PREPARATION = "state_preparation"
    QRAM_QUERY = "qram_query"
    SAMPLE_QUERY_ORACLE = "sample_query_oracle"
    PARAMETERIZED_CIRCUIT = "parameterized_circuit"
    ROW_STATE_AND_NORM_ACCESS = "row_state_and_norm_access"


class AlignmentDimension(_StringEnum):
    INPUT = "input"
    ORACLE = "oracle"
    OUTPUT = "output"
    ACCESS = "access"
    PREPROCESSING = "preprocessing"
    RESOURCES = "resources"
    ACCURACY = "accuracy"
    FAILURE_PROBABILITY = "failure_probability"


class EvidenceType(_StringEnum):
    EXACT = "exact"
    UPPER_BOUND = "upper_bound"
    LOWER_BOUND = "lower_bound"
    STYLIZED_PROXY = "stylized_proxy"
    EMPIRICAL = "empirical"
    UNDEFINED = "undefined"


class RatioEvidence(_StringEnum):
    EXACT = "exact"
    UPPER_BOUND = "upper_bound"
    LOWER_BOUND = "lower_bound"
    STYLIZED_ESTIMATE = "stylized_estimate"
    EMPIRICAL_ESTIMATE = "empirical_estimate"
    INDETERMINATE = "indeterminate"
    UNDEFINED = "undefined"


class ClaimStatus(_StringEnum):
    CERTIFIED_EXACT = "CERTIFIED_EXACT"
    CERTIFIED_UPPER_BOUND = "CERTIFIED_UPPER_BOUND"
    CERTIFIED_LOWER_BOUND = "CERTIFIED_LOWER_BOUND"
    MODEL_EXACT_DECLARED_SET = "MODEL_EXACT_DECLARED_SET"
    THEOREM_CLASS = "THEOREM_CLASS"
    STYLIZED_SCENARIO = "STYLIZED_SCENARIO"
    EMPIRICAL_SCENARIO = "EMPIRICAL_SCENARIO"
    INDETERMINATE = "INDETERMINATE"
    UNDEFINED = "UNDEFINED"


class CertificationDirection(_StringEnum):
    QUANTUM_CERTIFIED = "quantum_certified"
    CLASSICAL_CERTIFIED = "classical_certified"
    INCONCLUSIVE = "inconclusive"
    UNDEFINED = "undefined"
    DECLARED_SCENARIO_ONLY = "declared_scenario_only"


class BaselineSetScope(_StringEnum):
    COMPLETE_UNDER_DECLARED_MODEL = "complete_under_declared_model"
    DECLARED_SUBSET = "declared_subset"
    EMPTY = "empty"


class ProblemSizeScope(_StringEnum):
    ANALYTIC = "analytic"
    FINITE_GRID = "finite_grid"


class ConversionKind(_StringEnum):
    MODEL = "model"
    RESOURCE_ACCOUNTING = "resource_accounting"


class ResourceComparisonMode(_StringEnum):
    SCALARIZED = "scalarized"
    PARETO = "pareto"


class ParetoRelation(_StringEnum):
    QUANTUM_DOMINATES = "quantum_dominates"
    CLASSICAL_DOMINATES = "classical_dominates"
    EQUAL = "equal"
    INCOMPARABLE = "incomparable"


class ProofLevel(_StringEnum):
    THEOREM_EXACT = "theorem_exact"
    MODEL_EXACT = "model_exact"
    CERTIFIED_BOUND = "certified_bound"
    STYLIZED = "stylized"
    EMPIRICAL = "empirical"
    QUALITATIVE_THEOREM = "qualitative_theorem"
    INDETERMINATE = "indeterminate"
    UNDEFINED = "undefined"
