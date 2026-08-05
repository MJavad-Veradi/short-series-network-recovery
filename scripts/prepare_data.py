from __future__ import annotations

import argparse
from pathlib import Path

from stationary_graph_benchmark.config import read_json
from stationary_graph_benchmark.preprocessing import prepare_fisher_data


def main() -> None:
    parser = argparse.ArgumentParser(description="regenerate the Fisher-derived observation inputs")
    parser.add_argument("--raw", type=Path, default=Path("data/raw/fisher_2017_openesm.parquet"))
    parser.add_argument("--output", type=Path, default=Path("data/derived"))
    parser.add_argument("--design", type=Path, default=Path("config/benchmark.json"))
    args = parser.parse_args()

    design = read_json(args.design)
    paths = prepare_fisher_data(
        args.raw,
        args.output,
        heterogeneity_seed=int(design["seeds"]["heterogeneity"]),
        heterogeneity_sigma=float(design["heterogeneity"]["sigma"]),
        heterogeneity_clip=tuple(design["heterogeneity"]["clip"]),
    )
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
