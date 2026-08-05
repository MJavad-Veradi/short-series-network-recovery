from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.optimize import linear_sum_assignment

PAPER_ITEMS = (
    "down", "hopeless", "anhedonia", "guilty", "worried", "restless",
    "irritable", "difficulty_concentrating", "muscle_tension", "fatigue",
    "positive", "energetic", "enthusiastic", "content", "angry", "afraid",
    "rumination", "avoid_people", "avoid_activity", "procrastination",
    "reassure",
)

CORE = ("worried", "rumination", "down", "avoid_activity", "positive")


def circular_minute_distance(a: float | np.ndarray, b: float | np.ndarray) -> np.ndarray:
    """return circular distance on a 24-hour clock."""
    difference = np.abs(np.asarray(a) - np.asarray(b))
    return np.minimum(difference, 1440 - difference)


def prepare_rows(raw: pd.DataFrame) -> pd.DataFrame:
    """validate the raw file and add timing and completion fields."""
    required = {"id", "start", "finish", "day", *PAPER_ITEMS}
    missing = sorted(required.difference(raw.columns))
    if missing:
        raise ValueError(f"missing required columns: {missing}")

    frame = raw.copy()
    frame["id"] = frame["id"].astype("string").str.upper()
    frame["start_dt"] = pd.to_datetime(frame["start"], utc=True, errors="coerce")
    frame["finish_dt"] = pd.to_datetime(frame["finish"], utc=True, errors="coerce")
    frame["n_paper_items"] = frame[list(PAPER_ITEMS)].notna().sum(axis=1)
    frame["complete"] = frame["n_paper_items"].eq(len(PAPER_ITEMS))
    frame["duration_minutes"] = (
        frame["finish_dt"] - frame["start_dt"]
    ).dt.total_seconds() / 60
    frame = frame.sort_values(["id", "day", "start_dt"], kind="stable").reset_index(drop=True)
    frame["row_slot"] = frame.groupby(["id", "day"], sort=False).cumcount() + 1
    frame["minute_of_day"] = (
        frame["start_dt"].dt.hour * 60
        + frame["start_dt"].dt.minute
        + frame["start_dt"].dt.second / 60
    )
    return frame


def reconstruct_prompt_slots(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """assign each represented row to one of four daily prompt slots."""
    anchor_keys: list[tuple[str, int]] = []
    for (participant, day), part in frame.groupby(["id", "day"], sort=False):
        part = part.sort_values("start_dt")
        if len(part) != 4:
            continue
        gaps = part["start_dt"].diff().dt.total_seconds().div(3600).dropna()
        if len(gaps) == 3 and gaps.between(2, 6).all():
            anchor_keys.append((participant, day))

    anchor_set = set(anchor_keys)
    marked = frame.copy()
    marked["anchor_day"] = [
        (participant, day) in anchor_set
        for participant, day in zip(marked["id"], marked["day"])
    ]
    anchor = marked.loc[marked["anchor_day"]].copy()
    global_centers = (
        anchor.groupby("row_slot")["minute_of_day"]
        .median()
        .reindex([1, 2, 3, 4])
        .to_numpy(dtype=float)
    )
    if np.isnan(global_centers).any():
        raise ValueError("could not reconstruct all four prompt centers")

    participant_centers: dict[str, np.ndarray] = {}
    for participant in marked["id"].unique():
        part = anchor.loc[anchor["id"].eq(participant)]
        if part["day"].nunique() >= 5:
            centers = (
                part.groupby("row_slot")["minute_of_day"]
                .median()
                .reindex([1, 2, 3, 4])
                .to_numpy(dtype=float)
            )
            if not np.isnan(centers).any():
                participant_centers[participant] = centers
                continue
        participant_centers[participant] = global_centers.copy()

    assignments: list[dict[str, object]] = []
    for (participant, _day), part in marked.groupby(["id", "day"], sort=False):
        part = part.sort_values("start_dt").copy()
        if len(part) > 4:
            for index in part.index:
                assignments.append({
                    "index": index,
                    "reconstructed_slot": np.nan,
                    "slot_distance_minutes": np.nan,
                    "slot_assignment_ambiguous": True,
                })
            continue

        centers = participant_centers[participant]
        cost = np.vstack([
            circular_minute_distance(minute, centers)
            for minute in part["minute_of_day"].to_numpy()
        ])
        row_positions, center_positions = linear_sum_assignment(cost)
        assigned = {
            row_position: (center_position + 1, cost[row_position, center_position])
            for row_position, center_position in zip(row_positions, center_positions)
        }

        for local_position, index in enumerate(part.index):
            slot, distance = assigned[local_position]
            assignments.append({
                "index": index,
                "reconstructed_slot": int(slot),
                "slot_distance_minutes": float(distance),
                "slot_assignment_ambiguous": False,
            })

    assignment_frame = pd.DataFrame(assignments).set_index("index")
    marked = marked.join(assignment_frame)
    marked["reconstructed_slot"] = marked["reconstructed_slot"].astype("Int64")

    usable = marked.loc[
        ~marked["slot_assignment_ambiguous"]
        & marked["reconstructed_slot"].notna()
    ].copy()
    usable["reconstructed_slot"] = usable["reconstructed_slot"].astype("int64")

    duplicate_cells = (
        usable.groupby(["id", "day", "reconstructed_slot"])
        .size()
        .reset_index(name="n")
    )
    duplicate_cells = duplicate_cells.loc[duplicate_cells["n"].gt(1)]

    if not duplicate_cells.empty:
        duplicate_keys = set(zip(
            duplicate_cells["id"],
            duplicate_cells["day"],
            duplicate_cells["reconstructed_slot"],
        ))
        usable = usable.loc[[
            (participant, day, slot) not in duplicate_keys
            for participant, day, slot in zip(
                usable["id"], usable["day"], usable["reconstructed_slot"]
            )
        ]].copy()

    centers = pd.DataFrame([
        {
            "id": participant,
            "slot": slot,
            "minute_of_day": float(values[slot - 1]),
        }
        for participant, values in participant_centers.items()
        for slot in range(1, 5)
    ])
    return usable, centers


def build_prompt_grid(usable: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """build the conservative at-risk prompt grid."""
    window_rows: list[dict[str, object]] = []
    for participant, part in usable.groupby("id"):
        part = part.sort_values(["day", "reconstructed_slot"])
        first_row = part.iloc[0]
        last_row = part.iloc[-1]
        window_rows.append({
            "id": participant,
            "first_day": int(first_row["day"]),
            "first_slot": int(first_row["reconstructed_slot"]),
            "last_day": int(last_row["day"]),
            "last_slot": int(last_row["reconstructed_slot"]),
        })
    windows = pd.DataFrame(window_rows).sort_values("id").reset_index(drop=True)

    grid_parts = []
    for row in windows.itertuples(index=False):
        rows = []
        for day in range(row.first_day, row.last_day + 1):
            first_slot = row.first_slot if day == row.first_day else 1
            last_slot = row.last_slot if day == row.last_day else 4
            for slot in range(first_slot, last_slot + 1):
                rows.append({"id": row.id, "day": day, "slot": slot})
        grid_parts.append(pd.DataFrame(rows))
    grid = pd.concat(grid_parts, ignore_index=True)

    observed = usable[
        ["id", "day", "reconstructed_slot", "start_dt", "finish_dt", "complete", *CORE]
    ].copy()
    observed = observed.rename(columns={"reconstructed_slot": "slot"})
    observed["row_present"] = True
    grid = grid.merge(observed, on=["id", "day", "slot"], how="left", validate="one_to_one")
    grid["row_present"] = grid["row_present"].fillna(False).astype(bool)
    grid["complete"] = grid["complete"].fillna(False).astype(bool)
    grid["represented_nonresponse"] = grid["row_present"] & ~grid["complete"]
    grid["absent_prompt_record"] = ~grid["row_present"]
    grid["missing"] = ~grid["complete"]
    grid = grid.sort_values(["id", "day", "slot"], kind="stable").reset_index(drop=True)
    grid["grid_index"] = grid.groupby("id").cumcount()
    return grid, windows


def missing_run_table(grid: pd.DataFrame) -> pd.DataFrame:
    """return one row per assessment-level missing run."""
    rows: list[dict[str, object]] = []

    for participant, part in grid.groupby("id", sort=False):
        part = part.sort_values("grid_index").reset_index(drop=True)
        values = part["missing"].to_numpy(dtype=bool)
        start: int | None = None

        for index, value in enumerate(values):
            if value and start is None:
                start = index
            if start is not None and (not value or index == len(values) - 1):
                end = index if value and index == len(values) - 1 else index - 1
                rows.append({
                    "id": participant,
                    "run_start_day": int(part.loc[start, "day"]),
                    "run_start_slot": int(part.loc[start, "slot"]),
                    "run_end_day": int(part.loc[end, "day"]),
                    "run_end_slot": int(part.loc[end, "slot"]),
                    "run_length_prompts": end - start + 1,
                    "end_of_observation_window": end == len(part) - 1,
                    "contains_absent_prompt_record": bool(
                        part.loc[start:end, "absent_prompt_record"].any()
                    ),
                    "contains_represented_nonresponse": bool(
                        part.loc[start:end, "represented_nonresponse"].any()
                    ),
                })
                start = None

    return pd.DataFrame(rows)


def estimate_prompt_effects(usable: pd.DataFrame) -> pd.DataFrame:
    """estimate participant-centered prompt-position means."""
    complete = usable.loc[usable["complete"]].copy()
    for item in CORE:
        complete[f"{item}_wc"] = complete[item] - complete.groupby("id")[item].transform("mean")

    complete["day_c"] = complete["day"] - complete.groupby("id")["day"].transform("mean")
    day_sd = complete.groupby("id")["day"].transform("std").replace(0, np.nan)
    complete["day_z"] = complete["day_c"] / day_sd
    rows: list[dict[str, object]] = []

    for item in CORE:
        for slot_variable, label in [
            ("row_slot", "row_order"),
            ("reconstructed_slot", "reconstructed"),
        ]:
            model_data = complete.loc[complete[slot_variable].isin([1, 2, 3, 4])].copy()
            model = smf.ols(
                f"{item}_wc ~ C({slot_variable}) + day_z",
                data=model_data,
            ).fit(cov_type="cluster", cov_kwds={"groups": model_data["id"]})
            prediction_frame = pd.DataFrame({slot_variable: [1, 2, 3, 4], "day_z": [0, 0, 0, 0]})
            predicted = model.predict(prediction_frame)

            for slot, value in zip([1, 2, 3, 4], predicted):
                rows.append({
                    "item": item,
                    "slot_definition": label,
                    "slot": slot,
                    "predicted_deviation_from_person_mean": float(value),
                })

    return pd.DataFrame(rows)


def profile_summary(grid: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """summarize the observation profile used by each participant."""
    rows: list[dict[str, object]] = []

    for participant, part in grid.groupby("id", sort=True):
        complete = part.loc[part["complete"]]
        window = windows.loc[windows["id"].eq(participant)].iloc[0]
        row: dict[str, object] = {
            "id": participant,
            "n_grid_steps": len(part),
            "missing_fraction": float(part["missing"].mean()),
            "first_slot": int(window["first_slot"]),
            "last_slot": int(window["last_slot"]),
        }

        for item in CORE:
            values = complete[item].dropna().to_numpy(dtype=float)
            row[f"{item}_mean"] = float(np.mean(values))
            row[f"{item}_sd"] = float(np.std(values, ddof=1))
            row[f"{item}_p0"] = float(np.mean(values == 0))
            row[f"{item}_p100"] = float(np.mean(values == 100))
            row[f"{item}_p_mult5"] = float(np.mean(np.mod(values, 5) == 0))
            row[f"{item}_p_mult10"] = float(np.mean(np.mod(values, 10) == 0))

        rows.append(row)

    return pd.DataFrame(rows)


def response_support(grid: pd.DataFrame) -> pd.DataFrame:
    """return sorted participant-variable response values."""
    rows: list[dict[str, object]] = []
    complete = grid.loc[grid["complete"]]

    for participant, part in complete.groupby("id", sort=True):
        for item in CORE:
            values = np.sort(part[item].dropna().to_numpy(dtype=float))
            rows.extend({
                "profile_id": participant,
                "item": item,
                "rank": rank,
                "value": float(value),
            } for rank, value in enumerate(values))

    return pd.DataFrame(rows)


def make_heterogeneity_multipliers(
    profile_ids: list[str],
    seed: int = 20301004,
    sigma: float = 0.18,
    lower: float = 0.75,
    upper: float = 1.25,
) -> pd.DataFrame:
    """draw the fixed profile multipliers used in the sensitivity analysis."""
    rng = np.random.default_rng(seed)
    rows = []

    for profile_id in profile_ids:
        self_lag = np.exp(rng.normal(-0.5 * sigma**2, sigma))
        context = np.exp(rng.normal(-0.5 * sigma**2, sigma))
        rows.append({
            "profile_id": profile_id,
            "self_lag_multiplier": float(np.clip(self_lag, lower, upper)),
            "context_loading_multiplier": float(np.clip(context, lower, upper)),
        })

    return pd.DataFrame(rows)


def prepare_fisher_data(
    raw_path: str | Path,
    output_dir: str | Path,
    heterogeneity_seed: int = 20301004,
    heterogeneity_sigma: float = 0.18,
    heterogeneity_clip: tuple[float, float] = (0.75, 1.25),
) -> dict[str, Path]:
    """regenerate every derived input used by the benchmark."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    raw = pd.read_parquet(raw_path)
    prepared = prepare_rows(raw)
    usable, centers = reconstruct_prompt_slots(prepared)
    grid, windows = build_prompt_grid(usable)
    runs = missing_run_table(grid)
    prompt_effects = estimate_prompt_effects(usable)
    profiles = profile_summary(grid, windows)
    support = response_support(grid)
    multipliers = make_heterogeneity_multipliers(
        profiles["id"].tolist(),
        seed=heterogeneity_seed,
        sigma=heterogeneity_sigma,
        lower=heterogeneity_clip[0],
        upper=heterogeneity_clip[1],
    )

    singleton_probability = float(runs["run_length_prompts"].eq(1).mean())
    long_runs = runs.loc[runs["run_length_prompts"].ge(2), "run_length_prompts"]
    mean_long_run = float(long_runs.mean())
    missingness = {
        "grid_cells": int(len(grid)),
        "complete_cells": int(grid["complete"].sum()),
        "missing_fraction": float(grid["missing"].mean()),
        "missing_runs": int(len(runs)),
        "singleton_probability": singleton_probability,
        "mean_long_run": mean_long_run,
    }

    paths = {
        "participant_windows": output / "participant_windows.csv",
        "profile_summary": output / "profile_summary.csv",
        "prompt_effects": output / "prompt_effects.csv",
        "prompt_grid": output / "prompt_grid.parquet",
        "response_support": output / "response_support.parquet",
        "missing_runs": output / "missing_runs.csv",
        "missingness": output / "missingness.json",
        "schedule_centers": output / "schedule_centers.csv",
        "heterogeneity_multipliers": output / "heterogeneity_multipliers.csv",
    }

    windows.to_csv(paths["participant_windows"], index=False)
    profiles.to_csv(paths["profile_summary"], index=False)
    prompt_effects.to_csv(paths["prompt_effects"], index=False)
    grid.to_parquet(paths["prompt_grid"], index=False)
    support.to_parquet(paths["response_support"], index=False)
    runs.to_csv(paths["missing_runs"], index=False)
    centers.to_csv(paths["schedule_centers"], index=False)
    multipliers.to_csv(paths["heterogeneity_multipliers"], index=False)
    paths["missingness"].write_text(json.dumps(missingness, indent=2), encoding="utf-8")

    return paths
