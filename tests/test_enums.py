from qmaudit.enums import ClaimStatus, EvidenceType, InputType, OracleType


def test_scientific_enums_coerce_strings():
    assert InputType.coerce("sparse_spd_linear_system") is InputType.SPARSE_SPD_LINEAR_SYSTEM
    assert OracleType.coerce("sample_query_oracle") is OracleType.SAMPLE_QUERY_ORACLE
    assert ClaimStatus.coerce("STYLIZED_SCENARIO") is ClaimStatus.STYLIZED_SCENARIO
    assert EvidenceType.coerce("upper_bound") is EvidenceType.UPPER_BOUND
