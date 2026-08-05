import numpy as np
import pytest

from stationary_graph_benchmark.graphs import build_graph_matrix
from stationary_graph_benchmark.methods import fit_ordinary_var, fit_pcmci, fit_sparse_var, lagged_pairs, split_complete_runs
from stationary_graph_benchmark.simulation import simulate_latent


def test_ordinary_var_recovers_long_series_coefficients():
    truth = build_graph_matrix("feedback_cycle", 0.15, 0.20)
    values, _, _ = simulate_latent(10_000, truth, np.random.default_rng(4))
    lagged, current, _ = lagged_pairs(values)
    result = fit_ordinary_var(lagged, current)
    assert np.max(np.abs(result["coefficients"] - truth)) < 0.04


def test_sparse_var_keeps_a_strong_signal():
    truth = np.array([[0.30, 0.0], [0.45, 0.25]])
    values, _, _ = simulate_latent(4_000, truth, np.random.default_rng(5))
    lagged, current, _ = lagged_pairs(values)
    result = fit_sparse_var(
        lagged,
        current,
        alpha_grid=np.logspace(-3, -0.5, 14),
        stability_cutoff=0.60,
    )
    assert result["adjacency"][1, 0]
    assert result["coefficients"][1, 0] > 0


def test_complete_runs_do_not_join_across_missing_prompts():
    values = np.arange(18, dtype=float).reshape(9, 2)
    complete = np.array([True, True, True, False, True, True, True, True, False])
    runs = split_complete_runs(values, complete, minimum_length=3)
    assert [len(run) for run in runs.values()] == [3, 4]
    assert np.array_equal(runs[0][-1], values[2])
    assert np.array_equal(runs[1][0], values[4])


@pytest.mark.slow
def test_pcmci_returns_a_five_by_five_lag_matrix():
    pytest.importorskip("tigramite")
    truth = build_graph_matrix("feedback_cycle", 0.25, 0.20)
    values, _, _ = simulate_latent(800, truth, np.random.default_rng(8))
    result = fit_pcmci(values, np.ones(len(values), dtype=bool), ["a", "b", "c", "d", "e"])
    assert result["coefficients"].shape == (5, 5)
    assert result["p_values"].shape == (5, 5)
