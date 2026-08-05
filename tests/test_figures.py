from pathlib import Path

from stationary_graph_benchmark.figures import make_figures


def test_all_reference_figures_are_regenerated(tmp_path):
    root = Path(__file__).resolve().parents[1]
    paths = make_figures(root / "results/reference/tables", tmp_path)
    assert {path.name for path in paths} == {
        "recovery_by_condition.png",
        "edge_strength.png",
        "hidden_context_tradeoff.png",
    }
    assert all(path.exists() and path.stat().st_size > 0 for path in paths)
