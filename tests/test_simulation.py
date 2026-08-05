import numpy as np

from stationary_graph_benchmark.graphs import build_graph_matrix
from stationary_graph_benchmark.simulation import empirical_scale, make_profile_matrix, observe_series, simulate_latent, simulate_missingness


def test_empirical_scale_uses_only_observed_support_and_is_monotone():
    support = np.array([0, 0, 10, 20, 20, 50, 100], dtype=float)
    probabilities = np.linspace(0.01, 0.99, 100)
    mapped = empirical_scale(probabilities, support)
    assert set(np.unique(mapped)).issubset(set(support))
    assert np.all(np.diff(mapped) >= 0)


def test_profile_heterogeneity_changes_only_self_lags():
    base = build_graph_matrix("feedback_cycle", 0.15, 0.20)
    profile, radius = make_profile_matrix(base, self_multiplier=1.2)
    cross = ~np.eye(len(base), dtype=bool)
    assert np.allclose(profile[cross], base[cross])
    assert np.allclose(np.diag(profile), np.diag(base) * 1.2)
    assert radius < 0.95


def test_stationary_simulation_has_small_mean_and_expected_shape():
    matrix = build_graph_matrix("feedback_cycle", 0.15, 0.20)
    values, context, symptom_sd = simulate_latent(
        length=20_000,
        matrix=matrix,
        rng=np.random.default_rng(11),
        innovation_sd=0.70,
    )
    assert values.shape == (20_000, 5)
    assert context.shape == (20_000,)
    assert symptom_sd.shape == (5,)
    assert np.max(np.abs(values.mean(axis=0))) < 0.05


def test_missingness_matches_rate_and_contains_long_runs():
    rng = np.random.default_rng(9)
    mask = simulate_missingness(
        length=100_000,
        target_fraction=0.16,
        rng=rng,
        singleton_probability=0.80,
        mean_long_run=3.0,
    )
    assert abs(mask.mean() - 0.16) < 0.02
    padded = np.r_[False, mask, False]
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    stops = np.flatnonzero(padded[:-1] & ~padded[1:])
    runs = stops - starts
    assert np.mean(runs == 1) > 0.70
    assert runs.max() >= 4


def test_prompt_pattern_changes_positive_responses_before_mapping():
    latent = np.zeros((8, 5))
    symptom_sd = np.ones(5)
    slots = np.tile(np.arange(1, 5), 2)
    support = {
        ("p1", node): np.arange(101, dtype=float)
        for node in ["worried", "rumination", "down", "avoid_activity", "positive"]
    }
    frame = observe_series(
        latent,
        symptom_sd,
        slots,
        "p1",
        ["worried", "rumination", "down", "avoid_activity", "positive"],
        support,
        positive_pattern=np.array([-1.0, 0.0, 0.5, 0.5]),
        prompt_amplitude=0.5,
    )
    assert frame.loc[0, "positive"] < frame.loc[2, "positive"]
    assert frame["worried"].nunique() == 1
