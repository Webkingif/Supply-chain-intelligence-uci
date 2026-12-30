"""Run stage 4 on step 2's saved table: ``python -m supply_chain.inventory.cli``."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from supply_chain.core.exceptions import DataError
from supply_chain.datasets.demand import load_demand
from supply_chain.inventory.policy import demand_stats, recommend_orders
from supply_chain.inventory.scenario import make_scenario


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Recommend an order for each product.")
    parser.add_argument("path", type=Path, nargs="?", default=Path("data/processed/demand.parquet"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/orders.csv"))
    args = parser.parse_args(argv)
    try:
        demand = load_demand(args.path)
        stats = demand_stats(demand, as_of=demand["date"].max())
        scenario = make_scenario(stats)
    except DataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    orders = recommend_orders(scenario, stats)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    orders.to_csv(args.out, index=False)
    space = ((orders["position"] + orders["order"]) * orders["unit_volume"]).sum()
    print("Stock, delivery times and costs are INVENTED (see scenario.py).")
    print(f"products to order: {(orders['order'] > 0).sum()} of {len(orders)}")
    print(f"may run out before a delivery: {orders['may_run_out'].sum()}")
    print(f"cost: {orders['order_value'].sum():,.2f} GBP (budget {scenario.budget:,.2f})")
    print(f"storage needed: {space:,.0f} (capacity {scenario.storage_capacity:,.0f})")
    print(f"saved to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
