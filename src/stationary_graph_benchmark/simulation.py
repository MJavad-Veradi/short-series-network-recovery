from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import solve_discrete_lyapunov


def empirical_scale(probabilities: np.ndarray, support: np.ndarray) -> np.ndarray:
    """map probabilities to the observed values in an empirical distribution."""
    probabilities = np.clip(np.asarray(probabilities, dtype=float), 1e-12, 1 - 1e-12)
    support = np.asarray(support, dtype=float)
    indices = np.ceil(probabilities * len(support)).astype(int) - 1
    indices = np.clip(indices, 0, len(support) - 1)
    return support[indices]


def make_profile_matrix(
    base_matrix: np.ndarray,
    self_multiplier: float = 1.0,
    stability_limit: float = 0.95,
) -> tuple[np.ndarray, float]:
    """apply a profile multiplier to the diagonal and check stability."""
    matrix = np.asarray(base_matrix, dtype=float).copy()
    np.fill_diagonal(matrix, np.diag(base_matrix) * self_multiplier)
    radius = float(np.max(np.abs(np.linalg.eigvals(matrix))))

    if radius >= stability_limit:
        raise ValueError(f"unstable profile matrix: spectral radius={radius:.4f}")

    return matrix, radius


def make_context_loadings(
    scale: float,
    avoidance_ratio: float,
    positive_ratio: float,
    multiplier: float = 1.0,
) -> np.ndarray:
    """return the five context loadings."""
    direction = np.array([1.0, 1.0, 1.0, avoidance_ratio, -positive_ratio])
    return scale * multiplier * direction


def solve_stationary_covariance(
    matrix: np.ndarray,
    innovation_sd: float,
    context_phi: float = 0.0,
    loadings: np.ndarray | None = None,
) -> np.ndarray:
    """solve the stationary covariance for symptoms and optional context."""
    matrix = np.asarray(matrix, dtype=float)
    node_count = matrix.shape[0]

    if loadings is None or context_phi == 0.0 or np.allclose(loadings, 0):
        symptom_covariance = solve_discrete_lyapunov(
            matrix,
            innovation_sd**2 * np.eye(node_count),
        )
        covariance = np.zeros((node_count + 1, node_count + 1))
        covariance[:node_count, :node_count] = symptom_covariance
        covariance[-1, -1] = 1.0
        return covariance

    loadings = np.asarray(loadings, dtype=float)
    context_innovation_variance = 1 - context_phi**2

    transition = np.zeros((node_count + 1, node_count + 1))
    transition[:node_count, :node_count] = matrix
    transition[:node_count, -1] = loadings * context_phi
    transition[-1, -1] = context_phi

    innovations = np.zeros((node_count + 1, node_count + 1))
    innovations[:node_count, :node_count] = (
        innovation_sd**2 * np.eye(node_count)
        + np.outer(loadings, loadings) * context_innovation_variance
    )
    innovations[:node_count, -1] = loadings * context_innovation_variance
    innovations[-1, :node_count] = loadings * context_innovation_variance
    innovations[-1, -1] = context_innovation_variance

    return solve_discrete_lyapunov(transition, innovations)


def simulate_latent(
    length: int,
    matrix: np.ndarray,
    rng: np.random.Generator,
    innovation_sd: float = 0.70,
    context_phi: float = 0.0,
    loadings: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """simulate a stationary symptom series and its context."""
    node_count = matrix.shape[0]
    active_loadings = np.zeros(node_count) if loadings is None else np.asarray(loadings, dtype=float)
    covariance = solve_stationary_covariance(
        matrix,
        innovation_sd,
        context_phi=context_phi,
        loadings=active_loadings,
    )
    initial = rng.multivariate_normal(np.zeros(node_count + 1), covariance)

    symptoms = np.zeros((length, node_count), dtype=float)
    context = np.zeros(length, dtype=float)
    symptoms[0] = initial[:node_count]
    context[0] = initial[-1]
    context_sd = math.sqrt(max(1 - context_phi**2, 1e-12))

    for time_index in range(1, length):
        if context_phi != 0.0:
            context[time_index] = (
                context_phi * context[time_index - 1]
                + rng.normal(0, context_sd)
            )
        symptoms[time_index] = (
            matrix @ symptoms[time_index - 1]
            + active_loadings * context[time_index]
            + rng.normal(0, innovation_sd, size=node_count)
        )

    symptom_sd = np.sqrt(np.diag(covariance)[:node_count])
    return symptoms, context, symptom_sd


def simulate_missingness(
    length: int,
    target_fraction: float,
    rng: np.random.Generator,
    singleton_probability: float,
    mean_long_run: float,
) -> np.ndarray:
    """simulate assessment-level missingness with singleton and long runs."""
    target_fraction = float(np.clip(target_fraction, 1e-5, 0.95))
    expected_run = singleton_probability + (1 - singleton_probability) * mean_long_run
    start_probability = target_fraction / (expected_run * (1 - target_fraction))
    start_probability = float(np.clip(start_probability, 0, 1))
    geometric_probability = 1 / (mean_long_run - 1)

    mask = np.zeros(length, dtype=bool)
    time_index = 0
    force_observed = False

    while time_index < length:
        if force_observed:
            time_index += 1
            force_observed = False
            continue

        if rng.random() < start_probability:
            if rng.random() < singleton_probability:
                run_length = 1
            else:
                run_length = 1 + int(rng.geometric(geometric_probability))
            stop = min(length, time_index + run_length)
            mask[time_index:stop] = True
            time_index = stop
            force_observed = time_index < length
        else:
            time_index += 1

    return mask


def make_prompt_index(first_slot: int, length: int) -> tuple[np.ndarray, np.ndarray]:
    """return four-slot prompt positions and zero-based days."""
    positions = np.arange(length) + first_slot - 1
    slots = (positions % 4 + 1).astype(int)
    days = (positions // 4).astype(int)
    return slots, days


def observe_series(
    latent: np.ndarray,
    symptom_sd: np.ndarray,
    slots: np.ndarray,
    profile_id: str,
    nodes: Sequence[str],
    empirical_support: Mapping[tuple[str, str], np.ndarray],
    positive_pattern: np.ndarray | None = None,
    prompt_amplitude: float = 0.0,
) -> pd.DataFrame:
    """map latent states to participant-specific observed responses."""
    frame = pd.DataFrame(index=np.arange(len(latent)))

    for node_index, node in enumerate(nodes):
        standardized = latent[:, node_index] / symptom_sd[node_index]
        if node == "positive" and positive_pattern is not None:
            standardized = standardized + prompt_amplitude * positive_pattern[slots - 1]
        frame[node] = empirical_scale(
            stats.norm.cdf(standardized),
            empirical_support[(profile_id, node)],
        )

    return frame


def load_observation_inputs(
    derived_dir: str | Path,
    nodes: Sequence[str],
) -> dict[str, object]:
    """load the prepared observation inputs."""
    derived = Path(derived_dir)
    profiles = pd.read_csv(derived / "profile_summary.csv")
    prompt_effects = pd.read_csv(derived / "prompt_effects.csv")
    support_frame = pd.read_parquet(derived / "response_support.parquet")
    multipliers = pd.read_csv(derived / "heterogeneity_multipliers.csv")
    missingness = json.loads((derived / "missingness.json").read_text(encoding="utf-8"))

    support = {
        (profile_id, item): part.sort_values("rank")["value"].to_numpy(dtype=float)
        for (profile_id, item), part in support_frame.groupby(["profile_id", "item"])
    }

    positive = (
        prompt_effects.loc[
            prompt_effects["item"].eq("positive")
            & prompt_effects["slot_definition"].eq("reconstructed")
        ]
        .set_index("slot")["predicted_deviation_from_person_mean"]
        .reindex([1, 2, 3, 4])
        .to_numpy(dtype=float)
    )
    positive = positive - positive.mean()
    positive_pattern = positive / (positive.max() - positive.min())

    missing_support = [
        key for key in support
        if key[1] in nodes
    ]
    if len(missing_support) != len(profiles) * len(nodes):
        raise ValueError("response support is incomplete")

    return {
        "profiles": profiles,
        "support": support,
        "positive_pattern": positive_pattern,
        "multipliers": multipliers,
        "missingness": missingness,
    }


def simulate_profile_series(
    profile_id: str,
    condition: str,
    heterogeneity: str,
    base_matrix: np.ndarray,
    latent_seed: int,
    missing_seed: int,
    model: Mapping[str, object],
    profiles: pd.DataFrame,
    empirical_support: Mapping[tuple[str, str], np.ndarray],
    positive_pattern: np.ndarray,
    multipliers: pd.DataFrame,
    missingness: Mapping[str, float],
    nodes: Sequence[str],
) -> tuple[pd.DataFrame, dict[str, object]]:
    """simulate one profile under one observation condition."""
    profile = profiles.loc[profiles["id"].eq(profile_id)].iloc[0]
    multiplier_row = multipliers.loc[multipliers["profile_id"].eq(profile_id)].iloc[0]

    self_multiplier = (
        1.0
        if heterogeneity == "homogeneous"
        else float(multiplier_row["self_lag_multiplier"])
    )
    context_multiplier = (
        1.0
        if heterogeneity == "homogeneous"
        else float(multiplier_row["context_loading_multiplier"])
    )

    matrix, radius = make_profile_matrix(base_matrix, self_multiplier=self_multiplier)
    context_config = model["context"]
    loadings = make_context_loadings(
        scale=float(context_config["loading_scale"]),
        avoidance_ratio=float(context_config["avoidance_ratio"]),
        positive_ratio=float(context_config["positive_ratio"]),
        multiplier=context_multiplier,
    )

    context_present = condition in {"context_observed", "context_hidden"}
    measurement_present = condition != "ideal"
    prompt_present = condition in {"observation", "context_observed", "context_hidden"}
    missing_present = condition in {"observation", "context_observed", "context_hidden"}

    length = int(profile["n_grid_steps"])
    slots, days = make_prompt_index(int(profile["first_slot"]), length)
    latent_rng = np.random.default_rng(latent_seed)
    missing_rng = np.random.default_rng(missing_seed)

    latent, context, symptom_sd = simulate_latent(
        length=length,
        matrix=matrix,
        rng=latent_rng,
        innovation_sd=float(model["innovation_sd"]),
        context_phi=float(context_config["phi"]) if context_present else 0.0,
        loadings=loadings if context_present else np.zeros(len(nodes)),
    )

    frame = pd.DataFrame({
        "profile_id": profile_id,
        "time_index": np.arange(length),
        "day": days,
        "slot": slots,
        "condition": condition,
        "heterogeneity": heterogeneity,
        "slow_context": context,
    })

    observed = None
    if measurement_present:
        observed = observe_series(
            latent=latent,
            symptom_sd=symptom_sd,
            slots=slots,
            profile_id=profile_id,
            nodes=nodes,
            empirical_support=empirical_support,
            positive_pattern=positive_pattern if prompt_present else None,
            prompt_amplitude=float(model["prompt_latent_amplitude"]),
        )

    for node_index, node in enumerate(nodes):
        frame[f"latent_{node}"] = latent[:, node_index]
        frame[node] = latent[:, node_index] if observed is None else observed[node].to_numpy()

    if missing_present:
        mask = simulate_missingness(
            length=length,
            target_fraction=float(profile["missing_fraction"]),
            rng=missing_rng,
            singleton_probability=float(missingness["singleton_probability"]),
            mean_long_run=float(missingness["mean_long_run"]),
        )
    else:
        mask = np.zeros(length, dtype=bool)

    frame["missing"] = mask
    frame["complete"] = ~mask
    frame.loc[mask, list(nodes)] = np.nan

    metadata = {
        "true_matrix": matrix,
        "context_present": context_present,
        "spectral_radius": radius,
        "self_lag_multiplier": self_multiplier,
        "context_loading_multiplier": context_multiplier,
    }
    return frame, metadata
