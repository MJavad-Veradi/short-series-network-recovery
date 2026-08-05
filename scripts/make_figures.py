from __future__ import annotations

import argparse
from pathlib import Path

from stationary_graph_benchmark.figures import make_figures


def main() -> None:
    parser = argparse.ArgumentParser(description="regenerate the repository figures")
    parser.add_argument("--tables", type=Path, default=Path("results/reference/tables"))
    parser.add_argument("--output", type=Path, default=Path("results/figures"))
    args = parser.parse_args()

    for path in make_figures(args.tables, args.output):
        print(path)


if __name__ == "__main__":
    main()
