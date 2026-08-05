from __future__ import annotations

import argparse
from pathlib import Path

from stationary_graph_benchmark.aggregation import compare_result_tables


def main() -> None:
    parser = argparse.ArgumentParser(description="compare a reproduced analysis with the reference tables")
    parser.add_argument("--generated", type=Path, default=Path("work/results/tables"))
    parser.add_argument("--reference", type=Path, default=Path("results/reference/tables"))
    parser.add_argument("--tolerance", type=float, default=1e-10)
    args = parser.parse_args()

    report = compare_result_tables(args.generated, args.reference, tolerance=args.tolerance)
    print(report.to_string(index=False))
    if not report["passed"].all():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
