from qmaudit.access_costs import access_model_cost_rows


def test_qram_rows_have_explicit_accounting_fields():
    rows = access_model_cost_rows()
    qram = next(row for row in rows if row["access_model_id"] == "idealized_qram_query")
    assert qram["evidence_type"] == "stylized_proxy"
    assert "query_cost" in qram
    assert "amortization_count" in qram
