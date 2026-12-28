"""Run stages 1 and 2 from a terminal: ``python -m supply_chain.datasets.cli <file>``."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from supply_chain.core.exceptions import DataError
from supply_chain.data.ingestion import load_transactions
from supply_chain.datasets.demand import build_demand_table, save_demand


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the daily demand table.")
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/processed/demand.parquet"))
    args = parser.parse_args(argv)
    try:
        result = build_demand_table(load_transactions(args.path).frame)
    except DataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    save_demand(result.demand, args.out)
    for rule, count in result.excluded.items():
        print(f"removed, {rule}: {count:,}")
    print(f"products: {result.demand['stock_code'].nunique():,}")
    print(f"rows: {len(result.demand):,}")
    print(f"days without sales: {(result.demand['units'] == 0).mean():.1%}")
    print(f"saved to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
