from __future__ import annotations

import argparse
from pathlib import Path

from stationary_graph_benchmark.aggregation import summarize_benchmark
from stationary_graph_benchmark.config import read_json


def main() -> None:
    parser = argparse.ArgumentParser(description="aggregate raw benchmark batches into final tables")
    parser.add_argument("--batches", type=Path, default=Path("work/full_benchmark/batches"))
    parser.add_argument("--output", type=Path, default=Path("work/results/tables"))
    parser.add_argument("--design", type=Path, default=Path("config/benchmark.json"))
    parser.add_argument("--bootstrap-draws", type=int)
    parser.add_argument("--bootstrap-seed", type=int)
    parser.add_argument("--full", action="store_true", help="enforce the complete 24,000-series design")
    args = parser.parse_args()

    design = read_json(args.design)
    paths = summarize_benchmark(
        batch_dir=args.batches,
        output_dir=args.output,
        bootstrap_draws=int(args.bootstrap_draws or design["bootstrap"]["replications"]),
        bootstrap_seed=int(args.bootstrap_seed or design["seeds"]["bootstrap"]),
        expected_batches=120 if args.full else None,
        expected_series=int(design["series"]) if args.full else None,
        expected_fits=int(design["series"]) * len(design["methods"]) if args.full else None,
    )
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
