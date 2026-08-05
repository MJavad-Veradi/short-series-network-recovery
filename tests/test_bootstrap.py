import numpy as np
import pandas as pd

from stationary_graph_benchmark.bootstrap import bootstrap_means


def test_bootstrap_keeps_undefined_metrics_missing():
    frame = pd.DataFrame({
        "method": ["pcmci"] * 4,
        "profile_id": ["p1", "p1", "p2", "p2"],
        "replicate": [0, 1, 0, 1],
        "f1": [0.1, 0.2, 0.3, 0.4],
        "coefficient_mae": [np.nan, np.nan, np.nan, np.nan],
    })
    result = bootstrap_means(
        frame,
        group_columns=["method"],
        metric_columns=["f1", "coefficient_mae"],
        n_bootstrap=20,
        seed=1,
    )
    undefined = result.loc[result["metric"].eq("coefficient_mae")].iloc[0]
    assert np.isnan(undefined["estimate"])
    assert undefined["bootstrap_replicates"] == 0


def test_bootstrap_is_reproducible():
    frame = pd.DataFrame({
        "method": ["var"] * 6,
        "profile_id": ["p1", "p1", "p1", "p2", "p2", "p2"],
        "replicate": [0, 1, 2, 0, 1, 2],
        "f1": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
    })
    first = bootstrap_means(frame, ["method"], ["f1"], n_bootstrap=50, seed=7)
    second = bootstrap_means(frame, ["method"], ["f1"], n_bootstrap=50, seed=7)
    assert first.equals(second)
