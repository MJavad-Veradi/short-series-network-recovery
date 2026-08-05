"""stationary lagged-graph recovery benchmark."""

from .aggregation import compare_result_tables, summarize_benchmark
from .benchmark import build_benchmark_manifest, run_benchmark
from .figures import make_figures
from .graphs import EDGE_STRENGTHS, GRAPH_EDGES, NODES, SELF_LAGS, build_graph_matrix
from .preprocessing import prepare_fisher_data

__all__ = [
    "EDGE_STRENGTHS",
    "GRAPH_EDGES",
    "NODES",
    "SELF_LAGS",
    "build_benchmark_manifest",
    "build_graph_matrix",
    "compare_result_tables",
    "make_figures",
    "prepare_fisher_data",
    "run_benchmark",
    "summarize_benchmark",
]
