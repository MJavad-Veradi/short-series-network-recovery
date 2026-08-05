import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stationary_graph_benchmark.aggregation import summarize_benchmark
from stationary_graph_benchmark.benchmark import batch_is_complete, batch_paths, build_benchmark_manifest, run_benchmark


def small_design():
    return {
        "graphs": ["feedback_cycle"],
        "edge_strengths": {"moderate": 0.15},
        "self_lags": {"low": 0.20},
        "conditions": ["ideal", "measurement", "observation"],
        "heterogeneity": {"levels": ["homogeneous"]},
        "replications_per_profile": 2,
    }


def test_manifest_preserves_the_paired_random_streams():
    profiles = pd.DataFrame({"id": ["P001", "P002"]})
    design = {
        **small_design(),
        "conditions": ["ideal", "measurement", "observation", "context_observed", "context_hidden"],
        "heterogeneity": {"levels": ["homogeneous", "moderate"]},
    }
    _batches, manifest = build_benchmark_manifest(profiles, design)

    key = ["base_design_id", "profile_id", "replicate", "heterogeneity"]
    no_context = manifest.loc[manifest["condition"].isin(["ideal", "measurement", "observation"])]
    assert no_context.groupby(key)["latent_seed"].nunique().eq(1).all()

    context = manifest.loc[manifest["condition"].isin(["context_observed", "context_hidden"])]
    assert context.groupby(key)["latent_seed"].nunique().eq(1).all()
    assert context.groupby(key)["missing_seed"].nunique().eq(1).all()


def test_batch_completion_requires_every_output_file(tmp_path):
    paths = batch_paths(tmp_path, 1)
    for key, path in paths.items():
        if key == "status":
            path.write_text(json.dumps({"complete": True}), encoding="utf-8")
        else:
            path.write_text("x", encoding="utf-8")
    assert batch_is_complete(tmp_path, 1)
    paths["edges"].unlink()
    assert not batch_is_complete(tmp_path, 1)


def write_small_observation_inputs(path: Path):
    pytest.importorskip("pyarrow")
    path.mkdir(parents=True)
    profiles = pd.DataFrame({
        "id": ["P001", "P002"],
        "n_grid_steps": [100, 110],
        "missing_fraction": [0.10, 0.15],
        "first_slot": [1, 2],
        "last_slot": [4, 4],
    })
    profiles.to_csv(path / "profile_summary.csv", index=False)
    pd.DataFrame({
        "item": ["positive"] * 4,
        "slot_definition": ["reconstructed"] * 4,
        "slot": [1, 2, 3, 4],
        "predicted_deviation_from_person_mean": [-2.5, 0.2, 1.2, 1.1],
    }).to_csv(path / "prompt_effects.csv", index=False)
    support = []
    for profile_id in profiles["id"]:
        for item in ["worried", "rumination", "down", "avoid_activity", "positive"]:
            for rank, value in enumerate(np.arange(0, 101, 5)):
                support.append({"profile_id": profile_id, "item": item, "rank": rank, "value": value})
    pd.DataFrame(support).to_parquet(path / "response_support.parquet", index=False)
    pd.DataFrame({
        "profile_id": profiles["id"],
        "self_lag_multiplier": [1.0, 1.1],
        "context_loading_multiplier": [1.0, 0.9],
    }).to_csv(path / "heterogeneity_multipliers.csv", index=False)
    (path / "missingness.json").write_text(json.dumps({
        "singleton_probability": 0.80,
        "mean_long_run": 3.0,
    }), encoding="utf-8")


@pytest.mark.integration
def test_small_benchmark_runs_and_aggregates_end_to_end(tmp_path):
    pytest.importorskip("pyarrow")
    derived = tmp_path / "derived"
    write_small_observation_inputs(derived)
    model = {
        "innovation_sd": 0.70,
        "prompt_latent_amplitude": 0.24,
        "context": {
            "phi": 0.95,
            "loading_scale": 0.35,
            "avoidance_ratio": 0.40,
            "positive_ratio": 0.80,
        },
    }
    design = small_design()
    output = tmp_path / "benchmark"

    first = run_benchmark(
        model,
        design,
        derived,
        output,
        methods=["ordinary_var"],
    )
    assert len(first) == 3
    assert first["complete"].all()

    mtimes = {
        path: path.stat().st_mtime_ns
        for path in (output / "batches").glob("*")
    }
    second = run_benchmark(
        model,
        design,
        derived,
        output,
        methods=["ordinary_var"],
    )
    assert len(second) == 3
    assert all(path.stat().st_mtime_ns == value for path, value in mtimes.items())

    tables = tmp_path / "tables"
    summarize_benchmark(
        output / "batches",
        tables,
        bootstrap_draws=20,
        bootstrap_seed=3,
        expected_batches=3,
        expected_series=12,
        expected_fits=12,
    )
    main = pd.read_csv(tables / "main_results.csv")
    assert len(main) == 3
    assert main["f1"].notna().all()
    assert (tables / "provenance.json").exists()
