from qmaudit.qru_costs import QRUCostParameters, qru_parameter_shift_training_cost


def test_parameter_count_is_not_total_training_cost():
    small = QRUCostParameters(n_train=100, n_test=10, parameters=4, depth=2, shots=100, epochs=2, batch_size=10)
    deep = QRUCostParameters(n_train=100, n_test=10, parameters=4, depth=10, shots=100, epochs=2, batch_size=10)
    assert qru_parameter_shift_training_cost(deep) > qru_parameter_shift_training_cost(small)
    assert qru_parameter_shift_training_cost(small) > small.parameters
