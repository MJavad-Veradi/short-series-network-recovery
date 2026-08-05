from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

NODES = ("worried", "rumination", "down", "avoid_activity", "positive")

GRAPH_EDGES = {
    "feedback_cycle": [
        ("worried", "avoid_activity", 1),
        ("rumination", "worried", 1),
        ("down", "rumination", 1),
        ("avoid_activity", "down", 1),
        ("down", "positive", -1),
        ("positive", "down", -1),
    ],
    "driver_hub": [
        ("rumination", "worried", 1),
        ("down", "worried", 1),
        ("avoid_activity", "worried", 1),
        ("down", "positive", -1),
        ("avoid_activity", "down", 1),
        ("positive", "down", -1),
    ],
    "feedforward_reciprocal": [
        ("rumination", "worried", 1),
        ("down", "rumination", 1),
        ("avoid_activity", "down", 1),
        ("avoid_activity", "worried", 1),
        ("down", "positive", -1),
        ("positive", "down", -1),
    ],
}

EDGE_STRENGTHS = {"weak": 0.08, "moderate": 0.15}
SELF_LAGS = {"low": 0.20, "high": 0.45}


def build_graph_matrix(
    graph: str,
    edge_strength: float,
    self_lag: float,
    nodes: Sequence[str] = NODES,
) -> np.ndarray:
    """build a lag-1 matrix with rows as outcomes and columns as predictors."""
    if graph not in GRAPH_EDGES:
        raise KeyError(f"unknown graph: {graph}")

    index = {node: position for position, node in enumerate(nodes)}
    matrix = np.zeros((len(nodes), len(nodes)), dtype=float)
    np.fill_diagonal(matrix, self_lag)

    for outcome, predictor, sign in GRAPH_EDGES[graph]:
        matrix[index[outcome], index[predictor]] = sign * edge_strength

    return matrix


def spectral_radius(matrix: np.ndarray) -> float:
    """return the largest absolute eigenvalue."""
    return float(np.max(np.abs(np.linalg.eigvals(matrix))))


def graph_table() -> pd.DataFrame:
    """return the frozen graph bank in long form."""
    rows: list[dict[str, object]] = []

    for graph in GRAPH_EDGES:
        for edge_label, edge_strength in EDGE_STRENGTHS.items():
            for persistence_label, self_lag in SELF_LAGS.items():
                matrix = build_graph_matrix(graph, edge_strength, self_lag)
                radius = spectral_radius(matrix)

                for outcome_index, outcome in enumerate(NODES):
                    for predictor_index, predictor in enumerate(NODES):
                        rows.append({
                            "graph_name": graph,
                            "edge_strength_label": edge_label,
                            "edge_strength": edge_strength,
                            "persistence_label": persistence_label,
                            "self_lag": self_lag,
                            "spectral_radius": radius,
                            "predictor": predictor,
                            "outcome": outcome,
                            "coefficient": matrix[outcome_index, predictor_index],
                        })

    return pd.DataFrame(rows)
