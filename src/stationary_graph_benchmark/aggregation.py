from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .bootstrap import bootstrap_means

METHOD_LABELS = {
    "latent_var": "Latent-data VAR upper bound",
    "ordinary_var": "Ordinary VAR",
    "sparse_var": "Sparse VAR",
    "pcmci": "PCMCI+",
}

CONDITION_LABELS = {
    "ideal": "Ideal latent",
    "measurement": "Measurement",
    "observation": "Observation",
    "context_observed": "Context observed",
    "context_hidden": "Context hidden",
}

PRIMARY_METRICS = [
    "f1",
    "recall",
    "false_positive_rate",
    "structural_hamming_distance",
    "selected_cross_edges",
    "signed_edge_recovery_unconditional",
    "direction_recovery_unconditional",
    "exact_cross_graph_recovery",
    "self_lag_recall",
    "cross_true_edge_mae",
    "null_edge_magnitude",
]

PAIR_METRICS = [
    "f1",
    "recall",
    "false_positive_rate",
    "structural_hamming_distance",
    "selected_cross_edges",
    "signed_edge_recovery_unconditional",
    "direction_recovery_unconditional",
    "exact_cross_graph_recovery",
    "cross_true_edge_mae",
    "null_edge_magnitude",
]

CONTRASTS = {
    "measurement_minus_ideal": ("measurement", "ideal"),
    "observation_minus_measurement": ("observation", "measurement"),
    "context_hidden_minus_context_observed": ("context_hidden", "context_observed"),
}


def sha256(path: str | Path) -> str:
    """return the sha256 digest of one file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_batches(batch_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """load every completed batch and validate row-level uniqueness."""
    batch_dir = Path(batch_dir)
    metric_paths = sorted(batch_dir.glob("batch_*_metrics.parquet"))
    edge_paths = sorted(batch_dir.glob("batch_*_edges.parquet"))
    metadata_paths = sorted(batch_dir.glob("batch_*_metadata.parquet"))
    status_paths = sorted(batch_dir.glob("batch_*_status.json"))

    if not metric_paths:
        raise FileNotFoundError(f"no benchmark batches found in {batch_dir}")
    if not (
        len(metric_paths)
        == len(edge_paths)
        == len(metadata_paths)
        == len(status_paths)
    ):
        raise ValueError("batch file counts do not agree")

    metrics = pd.concat([pd.read_parquet(path) for path in metric_paths], ignore_index=True)
    edges = pd.concat([pd.read_parquet(path) for path in edge_paths], ignore_index=True)
    metadata = pd.concat([pd.read_parquet(path) for path in metadata_paths], ignore_index=True)
    statuses = pd.DataFrame([
        json.loads(path.read_text(encoding="utf-8"))
        for path in status_paths
    ])

    fit_key = ["batch_id", "series_id", "method"]
    edge_key = ["batch_id", "series_id", "method", "predictor", "outcome"]
    series_key = ["batch_id", "series_id"]

    if metrics.duplicated(fit_key).any():
        raise ValueError("duplicate method fits found")
    if edges.duplicated(edge_key).any():
        raise ValueError("duplicate edge rows found")
    if metadata.duplicated(series_key).any():
        raise ValueError("duplicate series metadata found")
    if not edges.groupby(fit_key).size().eq(25).all():
        raise ValueError("each method fit must have 25 edge rows")
    if not statuses["complete"].all():
        raise ValueError("at least one batch is incomplete")

    denominator = 2 * metrics["tp"] + metrics["fp"] + metrics["fn"]
    expected_f1 = np.divide(
        2 * metrics["tp"],
        denominator,
        out=np.full(len(metrics), np.nan, dtype=float),
        where=denominator.to_numpy() > 0,
    )
    if not np.allclose(metrics["f1"], expected_f1, equal_nan=True):
        raise ValueError("stored f1 values do not agree with tp, fp, and fn")
    if metrics["f1"].isna().any():
        raise ValueError("f1 contains undefined values")

    return metrics, edges, metadata, statuses


def integrity_table(
    metrics: pd.DataFrame,
    edges: pd.DataFrame,
    metadata: pd.DataFrame,
    statuses: pd.DataFrame,
    expected_batches: int | None = None,
    expected_series: int | None = None,
    expected_fits: int | None = None,
) -> pd.DataFrame:
    """summarize the batch-level provenance checks."""
    checks = [
        {"criterion": "complete_batches", "value": int(statuses["complete"].sum()), "expected": expected_batches},
        {"criterion": "series", "value": int(len(metadata)), "expected": expected_series},
        {"criterion": "method_fits", "value": int(len(metrics)), "expected": expected_fits},
        {"criterion": "edge_rows", "value": int(len(edges)), "expected": None if expected_fits is None else expected_fits * 25},
        {"criterion": "fit_errors", "value": int(statuses["fit_errors"].sum()), "expected": 0},
        {"criterion": "maximum_spectral_radius", "value": float(metadata["spectral_radius"].max()), "expected": "< 0.95"},
    ]
    for row in checks:
        expected = row["expected"]
        if expected is None:
            row["passed"] = True
        elif isinstance(expected, str):
            row["passed"] = row["value"] < 0.95
        else:
            row["passed"] = row["value"] == expected
    return pd.DataFrame(checks)


def main_results(metrics: pd.DataFrame) -> pd.DataFrame:
    """aggregate the primary metrics by method and condition."""
    table = (
        metrics.groupby(["method", "condition"], as_index=False)
        .agg(
            fits=("series_id", "size"),
            f1=("f1", "mean"),
            recall=("recall", "mean"),
            false_positive_rate=("false_positive_rate", "mean"),
            structural_hamming_distance=("structural_hamming_distance", "mean"),
            selected_cross_edges=("selected_cross_edges", "mean"),
            signed_edge_recovery_unconditional=("signed_edge_recovery_unconditional", "mean"),
            direction_recovery_unconditional=("direction_recovery_unconditional", "mean"),
            conditional_sign_accuracy=("conditional_sign_accuracy", "mean"),
            conditional_direction_accuracy=("conditional_direction_accuracy", "mean"),
            exact_cross_graph_recovery=("exact_cross_graph_recovery", "mean"),
            self_lag_recall=("self_lag_recall", "mean"),
            cross_true_edge_mae=("cross_true_edge_mae", "mean"),
            null_edge_magnitude=("null_edge_magnitude", "mean"),
        )
    )
    table["method_label"] = table["method"].map(METHOD_LABELS)
    table["condition_label"] = table["condition"].map(CONDITION_LABELS)
    return table


def primary_bootstrap(metrics: pd.DataFrame, draws: int, seed: int) -> pd.DataFrame:
    """bootstrap method-by-condition means."""
    table = bootstrap_means(
        metrics,
        group_columns=["method", "condition"],
        metric_columns=PRIMARY_METRICS,
        n_bootstrap=draws,
        seed=seed,
    )
    table["method_label"] = table["method"].map(METHOD_LABELS)
    table["condition_label"] = table["condition"].map(CONDITION_LABELS)
    return table


def paired_differences(metrics: pd.DataFrame) -> pd.DataFrame:
    """calculate row-level paired condition differences."""
    pair_columns = [
        "base_design_id", "graph_name", "edge_strength_label", "persistence_label",
        "profile_id", "heterogeneity", "replicate", "method",
    ]
    parts = []

    available = set(metrics["condition"].unique())
    for contrast, (second, first) in CONTRASTS.items():
        if not {first, second}.issubset(available):
            continue
        subset = metrics.loc[
            metrics["condition"].isin([first, second]),
            pair_columns + ["condition"] + PAIR_METRICS,
        ]
        wide = subset.pivot(index=pair_columns, columns="condition", values=PAIR_METRICS)
        difference = pd.DataFrame(index=wide.index)
        for metric in PAIR_METRICS:
            difference[metric] = wide[(metric, second)] - wide[(metric, first)]
        difference = difference.reset_index()
        difference["contrast"] = contrast
        parts.append(difference)

    if not parts:
        return pd.DataFrame(columns=pair_columns + [*PAIR_METRICS, "contrast"])
    return pd.concat(parts, ignore_index=True)


def paired_bootstrap(differences: pd.DataFrame, draws: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """bootstrap the paired condition contrasts."""
    intervals = bootstrap_means(
        differences,
        group_columns=["method", "contrast"],
        metric_columns=PAIR_METRICS,
        n_bootstrap=draws,
        seed=seed,
    )
    intervals["method_label"] = intervals["method"].map(METHOD_LABELS)

    wide = intervals.pivot_table(
        index=["method", "method_label", "contrast"],
        columns="metric",
        values=["estimate", "bootstrap_ci_low", "bootstrap_ci_high"],
    )
    wide.columns = [f"{statistic}__{metric}" for statistic, metric in wide.columns]
    return intervals, wide.reset_index()


def factor_table(metrics: pd.DataFrame, factor: str) -> pd.DataFrame:
    """aggregate recovery by one design factor."""
    output_name = {
        "edge_strength_label": "edge_strength_label",
        "persistence_label": "persistence_label",
        "graph_name": "graph_name",
        "heterogeneity": "heterogeneity",
    }[factor]
    table = (
        metrics.groupby(["method", factor], as_index=False)
        .agg(
            f1=("f1", "mean"),
            recall=("recall", "mean"),
            false_positive_rate=("false_positive_rate", "mean"),
            structural_hamming_distance=("structural_hamming_distance", "mean"),
            exact_cross_graph_recovery=("exact_cross_graph_recovery", "mean"),
            self_lag_recall=("self_lag_recall", "mean"),
        )
    )
    table = table.rename(columns={factor: output_name})
    table["method_label"] = table["method"].map(METHOD_LABELS)
    return table


def bh_results(metrics: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    """aggregate the prespecified bh-fdr sensitivity analysis."""
    methods = ["ordinary_var", "pcmci"]
    fit_key = ["batch_id", "series_id", "method"]
    cross = edges.loc[~edges["is_self_lag"] & edges["method"].isin(methods)].copy()
    truth = cross["true_edge"].to_numpy(dtype=bool)
    predicted = cross["predicted_edge_bh_cross"].to_numpy(dtype=bool)
    cross["tp_bh"] = truth & predicted
    cross["fp_bh"] = ~truth & predicted
    cross["fn_bh"] = truth & ~predicted
    cross["tn_bh"] = ~truth & ~predicted
    cross["signed_bh"] = (
        truth
        & predicted
        & (
            np.sign(cross["estimated_value"].to_numpy())
            == np.sign(cross["true_coefficient"].to_numpy())
        )
    )

    counts = (
        cross.groupby(fit_key, as_index=False)
        .agg(
            tp_bh=("tp_bh", "sum"),
            fp_bh=("fp_bh", "sum"),
            fn_bh=("fn_bh", "sum"),
            tn_bh=("tn_bh", "sum"),
            signed_true_edges_recovered_bh=("signed_bh", "sum"),
            true_cross_edges_bh=("true_edge", "sum"),
        )
    )

    node_order = {
        node: index
        for index, node in enumerate(sorted(set(cross["predictor"]) | set(cross["outcome"])))
    }
    predictor_index = cross["predictor"].map(node_order)
    outcome_index = cross["outcome"].map(node_order)
    cross["unordered_pair"] = np.where(
        predictor_index < outcome_index,
        cross["predictor"] + "__" + cross["outcome"],
        cross["outcome"] + "__" + cross["predictor"],
    )
    cross["pair_decision_matches_truth"] = (
        cross["predicted_edge_bh_cross"] == cross["true_edge"]
    )
    pairs = (
        cross.groupby(fit_key + ["unordered_pair"], as_index=False)
        .agg(
            true_direction_count=("true_edge", "sum"),
            exact_pair_decision=("pair_decision_matches_truth", "all"),
        )
    )
    pairs["direction_informative"] = pairs["true_direction_count"].eq(1)
    pairs["direction_pair_correct"] = (
        pairs["direction_informative"] & pairs["exact_pair_decision"]
    )
    directions = (
        pairs.groupby(fit_key, as_index=False)
        .agg(
            directional_pairs_bh=("direction_informative", "sum"),
            directional_pairs_correct_bh=("direction_pair_correct", "sum"),
        )
    )

    bh = counts.merge(directions, on=fit_key, validate="one_to_one")
    denominator = 2 * bh["tp_bh"] + bh["fp_bh"] + bh["fn_bh"]
    bh["f1_bh"] = 2 * bh["tp_bh"] / denominator
    bh["recall_bh"] = bh["tp_bh"] / (bh["tp_bh"] + bh["fn_bh"])
    bh["false_positive_rate_bh"] = bh["fp_bh"] / (bh["fp_bh"] + bh["tn_bh"])
    bh["structural_hamming_distance_bh"] = bh["fp_bh"] + bh["fn_bh"]
    bh["selected_cross_edges_bh"] = bh["tp_bh"] + bh["fp_bh"]
    bh["signed_edge_recovery_unconditional_bh"] = (
        bh["signed_true_edges_recovered_bh"] / bh["true_cross_edges_bh"]
    )
    bh["direction_recovery_unconditional_bh"] = (
        bh["directional_pairs_correct_bh"] / bh["directional_pairs_bh"]
    )
    bh["exact_cross_graph_recovery_bh"] = (
        bh["fp_bh"].eq(0) & bh["fn_bh"].eq(0)
    ).astype(float)

    labels = metrics.loc[
        metrics["method"].isin(methods),
        [*fit_key, "condition"],
    ]
    bh = labels.merge(bh, on=fit_key, how="left", validate="one_to_one")
    summary = (
        bh.groupby(["method", "condition"], as_index=False)
        .agg(
            fits=("series_id", "size"),
            f1_bh=("f1_bh", "mean"),
            recall_bh=("recall_bh", "mean"),
            false_positive_rate_bh=("false_positive_rate_bh", "mean"),
            structural_hamming_distance_bh=("structural_hamming_distance_bh", "mean"),
            selected_cross_edges_bh=("selected_cross_edges_bh", "mean"),
            signed_edge_recovery_unconditional_bh=("signed_edge_recovery_unconditional_bh", "mean"),
            direction_recovery_unconditional_bh=("direction_recovery_unconditional_bh", "mean"),
            exact_cross_graph_recovery_bh=("exact_cross_graph_recovery_bh", "mean"),
        )
    )

    primary = main_results(metrics).loc[
        lambda frame: frame["method"].isin(methods),
        [
            "method", "condition", "f1", "recall", "false_positive_rate",
            "structural_hamming_distance", "selected_cross_edges", "exact_cross_graph_recovery",
        ],
    ]
    table = primary.merge(summary, on=["method", "condition"], validate="one_to_one")
    table["method_label"] = table["method"].map(METHOD_LABELS)
    table["condition_label"] = table["condition"].map(CONDITION_LABELS)
    table["f1_change_bh_minus_primary"] = table["f1_bh"] - table["f1"]
    table["false_positive_rate_change_bh_minus_primary"] = (
        table["false_positive_rate_bh"] - table["false_positive_rate"]
    )
    return table


def edge_selection_table(edges: pd.DataFrame) -> pd.DataFrame:
    """summarize selection frequency for every directed edge."""
    table = (
        edges.groupby(
            [
                "method", "condition", "graph_name", "edge_strength_label",
                "persistence_label", "heterogeneity", "predictor", "outcome",
                "is_self_lag", "true_edge", "true_coefficient",
            ],
            as_index=False,
        )
        .agg(
            primary_selection_frequency=("predicted_edge", "mean"),
            bh_selection_frequency=("predicted_edge_bh_cross", "mean"),
            mean_estimated_value=("estimated_value", "mean"),
            median_estimated_value=("estimated_value", "median"),
            fits=("series_id", "size"),
        )
    )
    table["method_label"] = table["method"].map(METHOD_LABELS)
    table["condition_label"] = table["condition"].map(CONDITION_LABELS)
    return table


def summarize_benchmark(
    batch_dir: str | Path,
    output_dir: str | Path,
    bootstrap_draws: int = 1000,
    bootstrap_seed: int = 20500804,
    expected_batches: int | None = None,
    expected_series: int | None = None,
    expected_fits: int | None = None,
) -> dict[str, Path]:
    """produce every final table from the raw benchmark batches."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    metrics, edges, metadata, statuses = load_batches(batch_dir)

    integrity = integrity_table(
        metrics, edges, metadata, statuses,
        expected_batches=expected_batches,
        expected_series=expected_series,
        expected_fits=expected_fits,
    )
    if not integrity["passed"].all():
        raise ValueError("benchmark integrity checks failed")

    main = main_results(metrics)
    intervals = primary_bootstrap(metrics, bootstrap_draws, bootstrap_seed)
    differences = paired_differences(metrics)
    contrast_intervals, contrasts = paired_bootstrap(
        differences,
        bootstrap_draws,
        bootstrap_seed + 1,
    )
    fdr = bh_results(metrics, edges)
    edge_strength = factor_table(metrics, "edge_strength_label")
    persistence = factor_table(metrics, "persistence_label")
    topology = factor_table(metrics, "graph_name")
    heterogeneity = factor_table(metrics, "heterogeneity")
    edge_selection = edge_selection_table(edges)

    tables = {
        "integrity": integrity,
        "main_results": main,
        "bootstrap_intervals": intervals,
        "paired_contrast_intervals": contrast_intervals,
        "paired_contrasts": contrasts,
        "fdr_sensitivity": fdr,
        "edge_strength": edge_strength,
        "persistence": persistence,
        "graph_topology": topology,
        "dynamic_heterogeneity": heterogeneity,
        "edge_selection_frequencies": edge_selection,
    }
    paths: dict[str, Path] = {}
    for name, table in tables.items():
        path = output / f"{name}.csv"
        table.to_csv(path, index=False)
        paths[name] = path

    manifest = {
        "source_batch_dir": str(Path(batch_dir)),
        "batch_files": int(len(statuses)),
        "series": int(len(metadata)),
        "method_fits": int(len(metrics)),
        "edge_rows": int(len(edges)),
        "bootstrap_draws": int(bootstrap_draws),
        "bootstrap_seed": int(bootstrap_seed),
        "tables": {name: {"path": path.name, "sha256": sha256(path)} for name, path in paths.items()},
    }
    manifest_path = output / "provenance.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    paths["provenance"] = manifest_path
    return paths


def compare_result_tables(
    generated_dir: str | Path,
    reference_dir: str | Path,
    tolerance: float = 1e-10,
) -> pd.DataFrame:
    """compare generated tables with the included reference tables."""
    generated_dir = Path(generated_dir)
    reference_dir = Path(reference_dir)
    rows = []

    for reference_path in sorted(reference_dir.glob("*.csv")):
        generated_path = generated_dir / reference_path.name
        if not generated_path.exists():
            rows.append({"table": reference_path.name, "passed": False, "reason": "missing"})
            continue

        reference = pd.read_csv(reference_path)
        generated = pd.read_csv(generated_path)
        same_columns = list(reference.columns) == list(generated.columns)
        same_rows = len(reference) == len(generated)
        passed = same_columns and same_rows
        maximum_difference = np.nan

        if passed:
            for column in reference.columns:
                if pd.api.types.is_numeric_dtype(reference[column]):
                    difference = np.abs(reference[column].to_numpy(dtype=float) - generated[column].to_numpy(dtype=float))
                    finite = difference[np.isfinite(difference)]
                    column_maximum = float(finite.max()) if len(finite) else 0.0
                    maximum_difference = column_maximum if np.isnan(maximum_difference) else max(maximum_difference, column_maximum)
                    if column_maximum > tolerance:
                        passed = False
                else:
                    if not reference[column].fillna("<nan>").equals(generated[column].fillna("<nan>")):
                        passed = False

        rows.append({
            "table": reference_path.name,
            "passed": passed,
            "same_columns": same_columns,
            "same_rows": same_rows,
            "maximum_numeric_difference": maximum_difference,
        })

    return pd.DataFrame(rows)
