"""Run stage 1 from a terminal: ``python -m supply_chain.data.cli <file>``."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from supply_chain.core.exceptions import DataError
from supply_chain.data.ingestion import load_transactions


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate an Online Retail II file.")
    parser.add_argument("path", type=Path)
    args = parser.parse_args(argv)
    try:
        result = load_transactions(args.path)
    except DataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"rows: {len(result.frame):,}")
    print(f"overlap rows dropped: {result.overlap_rows_dropped:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
