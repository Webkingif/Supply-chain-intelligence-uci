"""Run stage 3 on step 2's saved table: ``python -m supply_chain.evaluation.cli``."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from supply_chain.core.exceptions import DataError
from supply_chain.datasets.demand import load_demand
from supply_chain.evaluation.backtest import run_backtest, score
from supply_chain.forecasting.models import MODELS


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare the forecasting models on past dates.")
    parser.add_argument("path", type=Path, nargs="?", default=Path("data/processed/demand.parquet"))
    args = parser.parse_args(argv)
    try:
        results = run_backtest(load_demand(args.path), MODELS)
    except DataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print("cutoffs:", ", ".join(str(c.date()) for c in results["cutoff"].unique()))
    print(f"predictions per model: {len(results) // len(MODELS):,}")
    print(score(results).to_string(index=False, float_format="{:.3f}".format))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
