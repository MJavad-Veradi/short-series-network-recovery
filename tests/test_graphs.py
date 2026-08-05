import numpy as np

from stationary_graph_benchmark.graphs import EDGE_STRENGTHS, GRAPH_EDGES, SELF_LAGS, build_graph_matrix, spectral_radius


def test_graph_bank_is_stable_and_has_six_cross_edges():
    for graph in GRAPH_EDGES:
        for edge_strength in EDGE_STRENGTHS.values():
            for self_lag in SELF_LAGS.values():
                matrix = build_graph_matrix(graph, edge_strength, self_lag)
                cross = matrix.copy()
                np.fill_diagonal(cross, 0)
                assert np.count_nonzero(cross) == 6
                assert spectral_radius(matrix) < 0.95
