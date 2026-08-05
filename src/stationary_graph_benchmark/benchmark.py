from __future__ import annotations

import hashlib
import json
import os
import time
import traceback
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from .graphs import NODES, build_graph_matrix
from .methods import fit_method
from .metrics import edge_results, score_graph
from .simulation import load_observation_inputs, simulate_profile_series

METHODS = ("latent_var", "ordinary_var", "sparse_var", "pcmci")
FULL_SEED = 20400804


def atomic_write_json(data: Mapping[str, object], path: str | Path) -> None:
    """write json through a temporary file."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".temporary")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def atomic_write_csv(frame: pd.DataFrame, path: str | Path) -> None:
    """write csv through a temporary file."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".temporary")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def atomic_write_parquet(frame: pd.DataFrame, path: str | Path) -> None:
    """write parquet through a temporary file."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".temporary")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def batch_paths(batch_dir: str | Path, batch_id: int) -> dict[str, Path]:
    """return the output paths for one design cell."""
    prefix = Path(batch_dir) / f"batch_{batch_id:03d}"
    return {
        "metrics": Path(str(prefix) + "_metrics.parquet"),
        "edges": Path(str(prefix) + "_edges.parquet"),
        "metadata": Path(str(prefix) + "_metadata.parquet"),
        "errors": Path(str(prefix) + "_errors.csv"),
        "status": Path(str(prefix) + "_status.json"),
    }


def read_batch_status(batch_dir: str | Path, batch_id: int) -> dict[str, object] | None:
    """read a batch status file when it exists."""
    path = batch_paths(batch_dir, batch_id)["status"]
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def batch_is_complete(
    batch_dir: str | Path,
    batch_id: int,
    run_signature: str | None = None,
) -> bool:
    """check that every file for a compatible completed batch is present."""
    paths = batch_paths(batch_dir, batch_id)
    status = read_batch_status(batch_dir, batch_id)
    signature_matches = bool(
        status
        and (run_signature is None or status.get("run_signature") == run_signature)
    )
    return bool(
        status
        and signature_matches
        and status.get("complete", False)
        and paths["metrics"].exists()
        and paths["edges"].exists()
        and paths["metadata"].exists()
        and paths["errors"].exists()
    )


def make_run_signature(
    model: Mapping[str, object],
    benchmark: Mapping[str, object],
    methods: Sequence[str],
    graphs: Sequence[str] | None,
    edge_strength_labels: Sequence[str] | None,
    persistence_labels: Sequence[str] | None,
    conditions: Sequence[str] | None,
    heterogeneity_levels: Sequence[str] | None,
    replications_per_profile: int | None,
) -> str:
    """hash the settings that define one benchmark output directory."""
    payload = {
        "model": model,
        "benchmark": benchmark,
        "methods": list(methods),
        "graphs": None if graphs is None else list(graphs),
        "edge_strength_labels": None if edge_strength_labels is None else list(edge_strength_labels),
        "persistence_labels": None if persistence_labels is None else list(persistence_labels),
        "conditions": None if conditions is None else list(conditions),
        "heterogeneity_levels": None if heterogeneity_levels is None else list(heterogeneity_levels),
        "replications_per_profile": replications_per_profile,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_benchmark_manifest(
    profiles: pd.DataFrame,
    benchmark: Mapping[str, object],
    full_seed: int = FULL_SEED,
    graphs: Sequence[str] | None = None,
    edge_strength_labels: Sequence[str] | None = None,
    persistence_labels: Sequence[str] | None = None,
    conditions: Sequence[str] | None = None,
    heterogeneity_levels: Sequence[str] | None = None,
    replications_per_profile: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """build the paired design-cell and series manifests."""
    graph_names = list(graphs or benchmark["graphs"])
    edge_labels = list(edge_strength_labels or benchmark["edge_strengths"].keys())
    persistence = list(persistence_labels or benchmark["self_lags"].keys())
    conditions = list(conditions or benchmark["conditions"])
    heterogeneity_levels = list(heterogeneity_levels or benchmark["heterogeneity"]["levels"])
    replications = int(replications_per_profile or benchmark["replications_per_profile"])

    batch_rows: list[dict[str, object]] = []
    series_rows: list[dict[str, object]] = []
    batch_id = 0
    base_design_id = 0

    for graph_name in graph_names:
        for edge_label in edge_labels:
            for persistence_label in persistence:
                base_design_id += 1

                for condition in conditions:
                    for heterogeneity in heterogeneity_levels:
                        batch_id += 1
                        batch_rows.append({
                            "batch_id": batch_id,
                            "base_design_id": base_design_id,
                            "graph_name": graph_name,
                            "edge_strength_label": edge_label,
                            "persistence_label": persistence_label,
                            "condition": condition,
                            "heterogeneity": heterogeneity,
                        })

                        for replicate in range(replications):
                            for profile_position, profile_id in enumerate(profiles["id"]):
                                stream_base = (
                                    full_seed
                                    + base_design_id * 10_000_000
                                    + replicate * 10_000
                                    + profile_position * 100
                                )
                                latent_family = (
                                    "context"
                                    if condition in {"context_observed", "context_hidden"}
                                    else "no_context"
                                )
                                latent_seed = stream_base + (50_000_000 if latent_family == "context" else 0) + 1
                                missing_seed = stream_base + 90_000_000 + 2
                                series_rows.append({
                                    "batch_id": batch_id,
                                    "base_design_id": base_design_id,
                                    "series_id": f"batch{batch_id:03d}_rep{replicate:02d}_{profile_id}",
                                    "graph_name": graph_name,
                                    "edge_strength_label": edge_label,
                                    "persistence_label": persistence_label,
                                    "condition": condition,
                                    "heterogeneity": heterogeneity,
                                    "replicate": replicate,
                                    "profile_id": profile_id,
                                    "latent_family": latent_family,
                                    "latent_seed": latent_seed,
                                    "missing_seed": missing_seed,
                                })

    return pd.DataFrame(batch_rows), pd.DataFrame(series_rows)


def run_benchmark(
    model: Mapping[str, object],
    benchmark: Mapping[str, object],
    derived_dir: str | Path,
    output_dir: str | Path,
    methods: Sequence[str] = METHODS,
    batch_ids: Iterable[int] | None = None,
    stop_on_error: bool = True,
    graphs: Sequence[str] | None = None,
    edge_strength_labels: Sequence[str] | None = None,
    persistence_labels: Sequence[str] | None = None,
    conditions: Sequence[str] | None = None,
    heterogeneity_levels: Sequence[str] | None = None,
    replications_per_profile: int | None = None,
) -> pd.DataFrame:
    """run the restartable benchmark and return the batch status table."""
    output = Path(output_dir)
    batch_dir = output / "batches"
    batch_dir.mkdir(parents=True, exist_ok=True)

    observation = load_observation_inputs(derived_dir, NODES)
    profiles = observation["profiles"]
    batch_manifest, full_manifest = build_benchmark_manifest(
        profiles=profiles,
        benchmark=benchmark,
        graphs=graphs,
        edge_strength_labels=edge_strength_labels,
        persistence_labels=persistence_labels,
        conditions=conditions,
        heterogeneity_levels=heterogeneity_levels,
        replications_per_profile=replications_per_profile,
        full_seed=int(benchmark.get("seeds", {}).get("simulation", FULL_SEED)),
    )
    batch_manifest.to_csv(output / "batch_manifest.csv", index=False)
    full_manifest.to_parquet(output / "series_manifest.parquet", index=False)

    run_signature = make_run_signature(
        model,
        benchmark,
        methods,
        graphs,
        edge_strength_labels,
        persistence_labels,
        conditions,
        heterogeneity_levels,
        replications_per_profile,
    )
    (output / "run_signature.txt").write_text(run_signature + "\n", encoding="utf-8")

    selected_ids = list(batch_ids or batch_manifest["batch_id"])
    error_columns = [
        "batch_id", "series_id", "profile_id", "condition", "heterogeneity",
        "replicate", "method", "runtime_seconds", "error_type", "error_message",
        "traceback",
    ]

    for batch_id in selected_ids:
        batch_id = int(batch_id)
        if batch_is_complete(batch_dir, batch_id, run_signature=run_signature):
            continue

        definition = batch_manifest.loc[batch_manifest["batch_id"].eq(batch_id)].iloc[0]
        series_manifest = full_manifest.loc[full_manifest["batch_id"].eq(batch_id)]
        edge_strength = float(benchmark["edge_strengths"][definition["edge_strength_label"]])
        self_lag = float(benchmark["self_lags"][definition["persistence_label"]])
        base_matrix = build_graph_matrix(definition["graph_name"], edge_strength, self_lag)

        metric_rows: list[dict[str, object]] = []
        edge_frames: list[pd.DataFrame] = []
        metadata_rows: list[dict[str, object]] = []
        error_rows: list[dict[str, object]] = []
        started = time.perf_counter()

        for row in series_manifest.itertuples(index=False):
            series, metadata = simulate_profile_series(
                profile_id=row.profile_id,
                condition=row.condition,
                heterogeneity=row.heterogeneity,
                base_matrix=base_matrix,
                latent_seed=int(row.latent_seed),
                missing_seed=int(row.missing_seed),
                model=model,
                profiles=profiles,
                empirical_support=observation["support"],
                positive_pattern=observation["positive_pattern"],
                multipliers=observation["multipliers"],
                missingness=observation["missingness"],
                nodes=NODES,
            )

            metadata_rows.append({
                "batch_id": batch_id,
                "base_design_id": row.base_design_id,
                "series_id": row.series_id,
                "graph_name": row.graph_name,
                "edge_strength_label": row.edge_strength_label,
                "persistence_label": row.persistence_label,
                "profile_id": row.profile_id,
                "condition": row.condition,
                "heterogeneity": row.heterogeneity,
                "replicate": row.replicate,
                "n_time_points": len(series),
                "n_complete": int(series["complete"].sum()),
                "missing_fraction": float(series["missing"].mean()),
                "spectral_radius": metadata["spectral_radius"],
                "self_lag_multiplier": metadata["self_lag_multiplier"],
                "context_loading_multiplier": metadata["context_loading_multiplier"],
                "latent_seed": row.latent_seed,
                "missing_seed": row.missing_seed,
            })

            for method in methods:
                fit_started = time.perf_counter()
                try:
                    result = fit_method(method, series, metadata, NODES)
                    score = score_graph(metadata["true_matrix"], result)
                    metric_rows.append({
                        "batch_id": batch_id,
                        "base_design_id": row.base_design_id,
                        "series_id": row.series_id,
                        "graph_name": row.graph_name,
                        "edge_strength_label": row.edge_strength_label,
                        "persistence_label": row.persistence_label,
                        "profile_id": row.profile_id,
                        "condition": row.condition,
                        "heterogeneity": row.heterogeneity,
                        "replicate": row.replicate,
                        "method": method,
                        "n_time_points": len(series),
                        "n_complete": int(series["complete"].sum()),
                        "n_transitions": int(result["n_transitions"]),
                        "n_segments": result.get("n_segments", np.nan),
                        "runtime_seconds": time.perf_counter() - fit_started,
                        **score,
                    })
                    edge_frame = edge_results(metadata["true_matrix"], result, NODES)
                    for column, value in {
                        "batch_id": batch_id,
                        "base_design_id": row.base_design_id,
                        "series_id": row.series_id,
                        "graph_name": row.graph_name,
                        "edge_strength_label": row.edge_strength_label,
                        "persistence_label": row.persistence_label,
                        "profile_id": row.profile_id,
                        "condition": row.condition,
                        "heterogeneity": row.heterogeneity,
                        "replicate": row.replicate,
                        "method": method,
                    }.items():
                        edge_frame[column] = value
                    edge_frames.append(edge_frame)
                except Exception as error:
                    error_rows.append({
                        "batch_id": batch_id,
                        "series_id": row.series_id,
                        "profile_id": row.profile_id,
                        "condition": row.condition,
                        "heterogeneity": row.heterogeneity,
                        "replicate": row.replicate,
                        "method": method,
                        "runtime_seconds": time.perf_counter() - fit_started,
                        "error_type": type(error).__name__,
                        "error_message": str(error),
                        "traceback": traceback.format_exc(),
                    })

        metrics = pd.DataFrame(metric_rows)
        edges = pd.concat(edge_frames, ignore_index=True) if edge_frames else pd.DataFrame()
        metadata_frame = pd.DataFrame(metadata_rows)
        errors = pd.DataFrame(error_rows, columns=error_columns)
        paths = batch_paths(batch_dir, batch_id)
        atomic_write_parquet(metrics, paths["metrics"])
        atomic_write_parquet(edges, paths["edges"])
        atomic_write_parquet(metadata_frame, paths["metadata"])
        atomic_write_csv(errors, paths["errors"])

        expected_series = len(series_manifest)
        expected_fits = expected_series * len(methods)
        complete = bool(
            len(errors) == 0
            and len(metrics) == expected_fits
            and len(metadata_frame) == expected_series
            and len(edges) == expected_fits * len(NODES) ** 2
        )
        status = {
            **definition.to_dict(),
            "run_signature": run_signature,
            "methods": list(methods),
            "expected_series": expected_series,
            "generated_series": len(metadata_frame),
            "expected_fits": expected_fits,
            "successful_fits": len(metrics),
            "fit_errors": len(errors),
            "edge_rows": len(edges),
            "runtime_seconds": time.perf_counter() - started,
            "complete": complete,
        }
        atomic_write_json(status, paths["status"])

        if stop_on_error and not complete:
            raise RuntimeError(f"batch {batch_id} did not complete cleanly")

    statuses = []
    for batch_id in batch_manifest["batch_id"]:
        status = read_batch_status(batch_dir, int(batch_id))
        if status is not None:
            statuses.append(status)
    status_frame = pd.DataFrame(statuses).sort_values("batch_id") if statuses else pd.DataFrame()
    status_frame.to_csv(output / "batch_status.csv", index=False)
    return status_frame
