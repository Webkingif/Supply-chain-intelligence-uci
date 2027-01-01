"""Run stages 4 to 6 on step 2's saved table: ``python -m supply_chain.simulation.cli``."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from supply_chain.core.exceptions import SupplyChainError
from supply_chain.datasets.demand import load_demand
from supply_chain.inventory.policy import demand_stats
from supply_chain.inventory.scenario import make_scenario
from supply_chain.simulation.what_if import CASES, run_case


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Simulate the plans under different conditions.")
    parser.add_argument("path", type=Path, nargs="?", default=Path("data/processed/demand.parquet"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/simulation.csv"))
    args = parser.parse_args(argv)
    try:
        demand = load_demand(args.path)
        stats = demand_stats(demand, as_of=demand["date"].max())
        scenario = make_scenario(stats)
        results = pd.DataFrame([run_case(scenario, stats, case) for case in CASES])
    except SupplyChainError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out, index=False)
    print("SIMULATED, on INVENTED stock, delivery times and costs (see scenario.py).")
    print("Share of customer demand met over 28 days:\n")
    print(results.to_string(index=False, float_format="{:.1%}".format))
    print("\norder_everything ignores the budget and storage limits.")
    print(f"saved to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
