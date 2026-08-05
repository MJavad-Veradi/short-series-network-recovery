from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def safe_divide(numerator: float, denominator: float) -> float:
    """divide when the denominator is positive."""
    return float(numerator / denominator) if denominator > 0 else np.nan


def bh_adjust(p_values: np.ndarray) -> np.ndarray:
    """return benjamini-hochberg adjusted p-values."""
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full_like(p_values, np.nan)
    finite = np.isfinite(p_values)
    values = p_values[finite]

    if len(values) == 0:
        return adjusted

    order = np.argsort(values)
    ordered = values[order]
    count = len(ordered)
    raw = ordered * count / np.arange(1, count + 1)
    monotone = np.minimum.accumulate(raw[::-1])[::-1]
    restored = np.empty_like(monotone)
    restored[order] = np.clip(monotone, 0, 1)
    adjusted[finite] = restored
    return adjusted


def direction_scores(truth_edges: np.ndarray, predicted: np.ndarray) -> tuple[float, float]:
    """return conditional and unconditional direction accuracy."""
    attempted = 0
    correct = 0
    informative = 0
    complete_correct = 0

    for first in range(len(truth_edges)):
        for second in range(first + 1, len(truth_edges)):
            truth_first_to_second = bool(truth_edges[second, first])
            truth_second_to_first = bool(truth_edges[first, second])
            if truth_first_to_second == truth_second_to_first:
                continue

            informative += 1
            predicted_first_to_second = bool(predicted[second, first])
            predicted_second_to_first = bool(predicted[first, second])

            if predicted_first_to_second or predicted_second_to_first:
                attempted += 1
                if (
                    predicted_first_to_second == truth_first_to_second
                    and predicted_second_to_first == truth_second_to_first
                ):
                    correct += 1

            if (
                predicted_first_to_second == truth_first_to_second
                and predicted_second_to_first == truth_second_to_first
            ):
                complete_correct += 1

    conditional = safe_divide(correct, attempted)
    unconditional = safe_divide(complete_correct, informative)
    return conditional, unconditional


def score_graph(truth: np.ndarray, result: dict[str, object]) -> dict[str, float | int]:
    """score directed cross-edges and self-lags separately."""
    truth = np.asarray(truth, dtype=float)
    truth_edges = np.abs(truth) > 0
    predicted = np.asarray(result["adjacency"], dtype=bool)
    estimates = np.asarray(result["coefficients"], dtype=float)
    diagonal = np.eye(len(truth), dtype=bool)
    cross = ~diagonal

    true_cross = truth_edges[cross]
    predicted_cross = predicted[cross]
    true_positive = int(np.sum(true_cross & predicted_cross))
    false_positive = int(np.sum(~true_cross & predicted_cross))
    false_negative = int(np.sum(true_cross & ~predicted_cross))
    true_negative = int(np.sum(~true_cross & ~predicted_cross))
    f1_denominator = 2 * true_positive + false_positive + false_negative

    detected_true = truth_edges & predicted & cross
    sign_accuracy = (
        float(np.mean(np.sign(estimates[detected_true]) == np.sign(truth[detected_true])))
        if detected_true.any()
        else np.nan
    )
    signed_recovery = float(
        np.sum(
            truth_edges
            & predicted
            & cross
            & (np.sign(estimates) == np.sign(truth))
        )
        / np.sum(truth_edges & cross)
    )
    conditional_direction, unconditional_direction = direction_scores(truth_edges, predicted)

    coefficient_is_effect = bool(result.get("coefficient_is_effect", True))
    true_edge_mask = truth_edges & cross
    null_edge_mask = ~truth_edges & cross

    return {
        "tp": true_positive,
        "fp": false_positive,
        "fn": false_negative,
        "tn": true_negative,
        "precision": safe_divide(true_positive, true_positive + false_positive),
        "recall": safe_divide(true_positive, true_positive + false_negative),
        "f1": safe_divide(2 * true_positive, f1_denominator),
        "false_positive_rate": safe_divide(false_positive, false_positive + true_negative),
        "structural_hamming_distance": false_positive + false_negative,
        "selected_cross_edges": true_positive + false_positive,
        "exact_cross_graph_recovery": float(false_positive == 0 and false_negative == 0),
        "conditional_sign_accuracy": sign_accuracy,
        "signed_edge_recovery_unconditional": signed_recovery,
        "conditional_direction_accuracy": conditional_direction,
        "direction_recovery_unconditional": unconditional_direction,
        "cross_true_edge_mae": (
            float(np.mean(np.abs(estimates[true_edge_mask] - truth[true_edge_mask])))
            if coefficient_is_effect
            else np.nan
        ),
        "null_edge_magnitude": (
            float(np.mean(np.abs(estimates[null_edge_mask])))
            if coefficient_is_effect
            else np.nan
        ),
        "self_lag_recall": float(np.mean(np.diag(predicted))),
        "self_lag_mae": (
            float(np.mean(np.abs(np.diag(estimates) - np.diag(truth))))
            if coefficient_is_effect
            else np.nan
        ),
    }


def edge_results(
    truth: np.ndarray,
    result: dict[str, object],
    nodes: Sequence[str],
) -> pd.DataFrame:
    """return one row per directed edge."""
    rows: list[dict[str, object]] = []
    selection_frequency = result.get("selection_frequency")

    for outcome_index, outcome in enumerate(nodes):
        for predictor_index, predictor in enumerate(nodes):
            rows.append({
                "predictor": predictor,
                "outcome": outcome,
                "is_self_lag": predictor == outcome,
                "true_coefficient": truth[outcome_index, predictor_index],
                "true_edge": bool(abs(truth[outcome_index, predictor_index]) > 0),
                "estimated_value": result["coefficients"][outcome_index, predictor_index],
                "p_value": result["p_values"][outcome_index, predictor_index],
                "predicted_edge": bool(result["adjacency"][outcome_index, predictor_index]),
                "coefficient_is_effect": bool(result.get("coefficient_is_effect", True)),
                "selection_frequency": (
                    selection_frequency[outcome_index, predictor_index]
                    if selection_frequency is not None
                    else np.nan
                ),
            })

    frame = pd.DataFrame(rows)
    frame["p_value_bh_cross"] = np.nan
    frame["predicted_edge_bh_cross"] = False
    cross = ~frame["is_self_lag"]
    adjusted = bh_adjust(frame.loc[cross, "p_value"].to_numpy())
    frame.loc[cross, "p_value_bh_cross"] = adjusted
    frame.loc[cross, "predicted_edge_bh_cross"] = adjusted < 0.05
    return frame
