from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy import stats
from sklearn.linear_model import Lasso
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler


def lagged_pairs(
    values: np.ndarray,
    current_context: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """return adjacent complete lagged pairs."""
    values = np.asarray(values, dtype=float)
    previous = values[:-1]
    current = values[1:]
    valid = np.isfinite(previous).all(axis=1) & np.isfinite(current).all(axis=1)

    context = None
    if current_context is not None:
        context_values = np.asarray(current_context, dtype=float)[1:]
        valid &= np.isfinite(context_values)
        context = context_values[valid]

    return previous[valid], current[valid], context


def fit_ordinary_var(
    lagged: np.ndarray,
    current: np.ndarray,
    current_context: np.ndarray | None = None,
    alpha: float = 0.05,
) -> dict[str, np.ndarray | int | bool]:
    """fit one multivariate lag-1 ordinary least squares model."""
    sample_size = len(lagged)
    node_count = lagged.shape[1]

    if sample_size <= node_count + 4:
        raise ValueError(f"too few adjacent transitions: {sample_size}")

    parts = [np.ones((sample_size, 1)), lagged]
    if current_context is not None:
        parts.append(np.asarray(current_context)[:, None])
    design = np.column_stack(parts)

    if np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError("rank-deficient var design")

    coefficients, *_ = np.linalg.lstsq(design, current, rcond=None)
    residuals = current - design @ coefficients
    degrees_freedom = sample_size - design.shape[1]
    sigma2 = np.sum(residuals**2, axis=0) / degrees_freedom
    inverse_xtx = np.linalg.inv(design.T @ design)
    lag_coefficients = coefficients[1 : 1 + node_count, :].T
    p_values = np.full_like(lag_coefficients, np.nan, dtype=float)
    predictor_variances = np.diag(inverse_xtx)[1 : 1 + node_count]

    for outcome_index in range(node_count):
        standard_errors = np.sqrt(predictor_variances * sigma2[outcome_index])
        t_values = lag_coefficients[outcome_index] / standard_errors
        p_values[outcome_index] = 2 * stats.t.sf(np.abs(t_values), df=degrees_freedom)

    return {
        "coefficients": lag_coefficients,
        "p_values": p_values,
        "adjacency": p_values < alpha,
        "n_transitions": sample_size,
        "coefficient_is_effect": True,
    }


def residualize_context(values: np.ndarray, context: np.ndarray) -> np.ndarray:
    """remove a linear current-context mean from one or more variables."""
    design = np.column_stack([np.ones(len(context)), np.asarray(context, dtype=float)])
    coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
    return values - design @ coefficients


def fit_sparse_var(
    lagged: np.ndarray,
    current: np.ndarray,
    current_context: np.ndarray | None = None,
    alpha_grid: np.ndarray | None = None,
    stability_cutoff: float = 0.60,
) -> dict[str, np.ndarray | int | bool]:
    """fit a blocked one-standard-error lasso with a fold-stability filter."""
    sample_size = len(lagged)
    if sample_size < 40:
        raise ValueError(f"too few adjacent transitions: {sample_size}")

    if alpha_grid is None:
        alpha_grid = np.logspace(-3.0, -0.2, 24)

    lagged_work = np.asarray(lagged, dtype=float)
    current_work = np.asarray(current, dtype=float)
    if current_context is not None:
        lagged_work = residualize_context(lagged_work, current_context)
        current_work = residualize_context(current_work, current_context)

    lag_scaler = StandardScaler()
    current_scaler = StandardScaler()
    lagged_scaled = lag_scaler.fit_transform(lagged_work)
    current_scaled = current_scaler.fit_transform(current_work)

    split_count = min(5, max(3, sample_size // 25))
    split_indices = list(TimeSeriesSplit(n_splits=split_count).split(lagged_scaled))
    node_count = lagged.shape[1]
    coefficients = np.zeros((node_count, node_count), dtype=float)
    adjacency = np.zeros((node_count, node_count), dtype=bool)
    selection_frequency = np.zeros((node_count, node_count), dtype=float)
    selected_alpha = np.zeros(node_count, dtype=float)

    for outcome_index in range(node_count):
        outcome = current_scaled[:, outcome_index]
        fold_errors = []

        for alpha in alpha_grid:
            errors = []
            for train, test in split_indices:
                model = Lasso(alpha=float(alpha), max_iter=20_000, tol=1e-6)
                model.fit(lagged_scaled[train], outcome[train])
                prediction = model.predict(lagged_scaled[test])
                errors.append(np.mean((outcome[test] - prediction) ** 2))
            fold_errors.append(errors)

        fold_errors = np.asarray(fold_errors, dtype=float)
        mean_error = fold_errors.mean(axis=1)
        standard_error = fold_errors.std(axis=1, ddof=1) / math.sqrt(fold_errors.shape[1])
        minimum = int(np.argmin(mean_error))
        eligible = np.where(mean_error <= mean_error[minimum] + standard_error[minimum])[0]
        alpha = float(alpha_grid[int(eligible[-1])])
        selected_alpha[outcome_index] = alpha

        full_model = Lasso(alpha=alpha, max_iter=20_000, tol=1e-6)
        full_model.fit(lagged_scaled, outcome)
        fold_selected = []

        for train, _ in split_indices:
            model = Lasso(alpha=alpha, max_iter=20_000, tol=1e-6)
            model.fit(lagged_scaled[train], outcome[train])
            fold_selected.append(np.abs(model.coef_) > 1e-10)

        frequency = np.mean(np.vstack(fold_selected), axis=0)
        stable = (frequency >= stability_cutoff) & (np.abs(full_model.coef_) > 1e-10)
        unscaled = full_model.coef_ * current_scaler.scale_[outcome_index] / lag_scaler.scale_

        selection_frequency[outcome_index] = frequency
        adjacency[outcome_index] = stable
        coefficients[outcome_index] = np.where(stable, unscaled, 0.0)

    return {
        "coefficients": coefficients,
        "p_values": np.full_like(coefficients, np.nan),
        "adjacency": adjacency,
        "n_transitions": sample_size,
        "selected_alpha": selected_alpha,
        "selection_frequency": selection_frequency,
        "coefficient_is_effect": True,
    }


def split_complete_runs(
    values: np.ndarray,
    complete: np.ndarray,
    minimum_length: int = 4,
) -> dict[int, np.ndarray]:
    """split a series into contiguous complete runs."""
    values = np.asarray(values, dtype=float)
    complete = np.asarray(complete, dtype=bool)
    runs: dict[int, np.ndarray] = {}
    start: int | None = None

    for index, valid in enumerate(complete):
        if valid and start is None:
            start = index
        reaches_end = valid and index == len(complete) - 1
        if start is not None and (not valid or reaches_end):
            stop = index + 1 if reaches_end else index
            segment = values[start:stop]
            if len(segment) >= minimum_length:
                runs[len(runs)] = segment
            start = None

    if not runs:
        raise ValueError(f"no complete run of length {minimum_length}")

    return runs


def fit_pcmci(
    values: np.ndarray,
    complete: np.ndarray,
    variable_names: Sequence[str],
    alpha: float = 0.05,
    target_count: int | None = None,
) -> dict[str, np.ndarray | int | bool]:
    """fit pcmci+ to contiguous complete runs."""
    from tigramite import data_processing as pp
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.pcmci import PCMCI

    runs = split_complete_runs(values, complete)
    dataframe = pp.DataFrame(data=runs, analysis_mode="multiple", var_names=list(variable_names))
    pcmci = PCMCI(dataframe=dataframe, cond_ind_test=ParCorr(significance="analytic"), verbosity=0)
    result = pcmci.run_pcmciplus(tau_min=0, tau_max=1, pc_alpha=alpha, fdr_method="none")
    target_count = len(variable_names) if target_count is None else target_count
    p_values = np.asarray(result["p_matrix"], dtype=float)[:target_count, :target_count, 1].T
    values_matrix = np.asarray(result["val_matrix"], dtype=float)[:target_count, :target_count, 1].T
    transition_count = sum(max(len(run) - 1, 0) for run in runs.values())

    return {
        "coefficients": values_matrix,
        "p_values": p_values,
        "adjacency": p_values < alpha,
        "n_transitions": int(transition_count),
        "n_segments": len(runs),
        "coefficient_is_effect": False,
    }


def fit_method(
    method: str,
    series,
    metadata: dict[str, object],
    nodes: Sequence[str],
    alpha: float = 0.05,
) -> dict[str, object]:
    """fit one benchmark method to one simulated series."""
    context_observed = series["condition"].iloc[0] == "context_observed"

    if method == "latent_var":
        values = series[[f"latent_{node}" for node in nodes]].to_numpy(dtype=float)
        context = series["slow_context"].to_numpy(dtype=float) if metadata["context_present"] else None
        lagged, current, current_context = lagged_pairs(values, context)
        return fit_ordinary_var(lagged, current, current_context, alpha=alpha)

    if method == "ordinary_var":
        values = series[list(nodes)].to_numpy(dtype=float)
        context = series["slow_context"].to_numpy(dtype=float) if context_observed else None
        lagged, current, current_context = lagged_pairs(values, context)
        return fit_ordinary_var(lagged, current, current_context, alpha=alpha)

    if method == "sparse_var":
        values = series[list(nodes)].to_numpy(dtype=float)
        context = series["slow_context"].to_numpy(dtype=float) if context_observed else None
        lagged, current, current_context = lagged_pairs(values, context)
        return fit_sparse_var(lagged, current, current_context)

    if method == "pcmci":
        variable_names = list(nodes)
        values = series[variable_names].to_numpy(dtype=float)
        if context_observed:
            variable_names = [*variable_names, "slow_context"]
            values = series[variable_names].to_numpy(dtype=float)
        return fit_pcmci(
            values,
            series["complete"].to_numpy(dtype=bool),
            variable_names,
            alpha=alpha,
            target_count=len(nodes),
        )

    raise KeyError(f"unknown method: {method}")
