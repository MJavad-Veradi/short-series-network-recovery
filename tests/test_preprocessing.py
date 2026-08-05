from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stationary_graph_benchmark.preprocessing import prepare_fisher_data


@pytest.mark.integration
def test_raw_data_rebuilds_the_committed_observation_profiles(tmp_path):
    pytest.importorskip("pyarrow")
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "derived"
    prepare_fisher_data(
        root / "data/raw/fisher_2017_openesm.parquet",
        output,
    )

    comparisons = {
        "participant_windows.csv": 0.0,
        "profile_summary.csv": 1e-10,
        "prompt_effects.csv": 1e-8,
        "heterogeneity_multipliers.csv": 1e-12,
    }
    for filename, tolerance in comparisons.items():
        expected = pd.read_csv(root / "data/derived" / filename)
        actual = pd.read_csv(output / filename)
        assert list(expected.columns) == list(actual.columns)
        assert len(expected) == len(actual)
        for column in expected.columns:
            if pd.api.types.is_numeric_dtype(expected[column]):
                assert np.allclose(expected[column], actual[column], atol=tolerance, rtol=0, equal_nan=True)
            else:
                assert expected[column].astype(str).equals(actual[column].astype(str))

    assert (output / "prompt_grid.parquet").exists()
    assert (output / "response_support.parquet").exists()
    assert (output / "missingness.json").exists()
