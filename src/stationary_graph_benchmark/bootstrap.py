from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def column_means(matrix: np.ndarray) -> np.ndarray:
    """return column means and keep all-missing columns as nan."""
    matrix = np.asarray(matrix, dtype=float)
    finite = np.isfinite(matrix)
    counts = finite.sum(axis=0)
    totals = np.nansum(matrix, axis=0)
    means = np.full(matrix.shape[1], np.nan, dtype=float)
    np.divide(totals, counts, out=means, where=counts > 0)
    return means


def bootstrap_means(
    data: pd.DataFrame,
    group_columns: Sequence[str],
    metric_columns: Sequence[str],
    profile_column: str = "profile_id",
    replication_column: str = "replicate",
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> pd.DataFrame:
    """bootstrap profiles and replications while retaining the grouped design."""
    rng = np.random.default_rng(seed)
    cluster = (
        data.groupby(
            list(group_columns) + [profile_column, replication_column],
            as_index=False,
            dropna=False,
        )[list(metric_columns)]
        .mean()
    )
    output: list[dict[str, object]] = []

    grouped = cluster.groupby(list(group_columns), sort=False, dropna=False)
    for group_key, group_frame in grouped:
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        labels = dict(zip(group_columns, group_key))
        profiles = sorted(group_frame[profile_column].unique())
        profile_arrays = [
            group_frame.loc[group_frame[profile_column].eq(profile)]
            .sort_values(replication_column)[list(metric_columns)]
            .to_numpy(dtype=float)
            for profile in profiles
        ]
        observed = column_means(np.vstack(profile_arrays))
        draws = np.full((n_bootstrap, len(metric_columns)), np.nan)

        for draw_index in range(n_bootstrap):
            sampled_profiles = rng.integers(0, len(profile_arrays), size=len(profile_arrays))
            blocks = []
            for profile_index in sampled_profiles:
                array = profile_arrays[profile_index]
                sampled_replications = rng.integers(0, len(array), size=len(array))
                blocks.append(array[sampled_replications])
            draws[draw_index] = column_means(np.vstack(blocks))

        for metric_index, metric in enumerate(metric_columns):
            values = draws[:, metric_index]
            values = values[np.isfinite(values)]
            output.append({
                **labels,
                "metric": metric,
                "estimate": observed[metric_index],
                "bootstrap_ci_low": np.quantile(values, 0.025) if len(values) else np.nan,
                "bootstrap_ci_high": np.quantile(values, 0.975) if len(values) else np.nan,
                "bootstrap_se": np.std(values, ddof=1) if len(values) > 1 else np.nan,
                "bootstrap_replicates": len(values),
            })

    return pd.DataFrame(output)
