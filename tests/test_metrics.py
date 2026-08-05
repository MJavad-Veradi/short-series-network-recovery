import numpy as np

from stationary_graph_benchmark.metrics import bh_adjust, score_graph


def test_f1_is_zero_when_no_true_edge_is_selected():
    truth = np.eye(3) * 0.2
    truth[1, 0] = 0.1
    result = {
        "coefficients": np.zeros((3, 3)),
        "p_values": np.ones((3, 3)),
        "adjacency": np.zeros((3, 3), dtype=bool),
        "coefficient_is_effect": True,
    }
    score = score_graph(truth, result)
    assert score["f1"] == 0.0
    assert score["recall"] == 0.0
    assert score["signed_edge_recovery_unconditional"] == 0.0
    assert score["direction_recovery_unconditional"] == 0.0


def test_bh_adjustment_is_bounded_and_monotone():
    adjusted = bh_adjust(np.array([0.001, 0.02, 0.20, np.nan]))
    assert np.nanmin(adjusted) >= 0
    assert np.nanmax(adjusted) <= 1
    assert adjusted[0] <= adjusted[1] <= adjusted[2]
