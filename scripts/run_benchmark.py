from __future__ import annotations

import argparse
from pathlib import Path

from stationary_graph_benchmark.benchmark import run_benchmark
from stationary_graph_benchmark.config import read_json


def main() -> None:
    parser = argparse.ArgumentParser(description="run the stationary graph-recovery benchmark")
    parser.add_argument("--model", type=Path, default=Path("config/model.json"))
    parser.add_argument("--design", type=Path, default=Path("config/benchmark.json"))
    parser.add_argument("--derived", type=Path, default=Path("data/derived"))
    parser.add_argument("--output", type=Path, default=Path("work/full_benchmark"))
    parser.add_argument("--batch", type=int, action="append", help="run one or more batch ids")
    args = parser.parse_args()

    status = run_benchmark(
        model=read_json(args.model),
        benchmark=read_json(args.design),
        derived_dir=args.derived,
        output_dir=args.output,
        batch_ids=args.batch,
    )
    print(status.tail())


if __name__ == "__main__":
    main()
