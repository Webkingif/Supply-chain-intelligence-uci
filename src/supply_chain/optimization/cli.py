"""Run stages 4 and 5 on step 2's saved table: ``python -m supply_chain.optimization.cli``."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from supply_chain.core.exceptions import SupplyChainError
from supply_chain.datasets.demand import load_demand
from supply_chain.inventory.policy import demand_stats, recommend_orders
from supply_chain.inventory.scenario import make_scenario
from supply_chain.optimization.plan import broken_limits, plan_cost, to_products
from supply_chain.optimization.solver import optimize


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Choose the best orders within the limits.")
    parser.add_argument("path", type=Path, nargs="?", default=Path("data/processed/demand.parquet"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/plan.csv"))
    args = parser.parse_args(argv)
    try:
        demand = load_demand(args.path)
        stats = demand_stats(demand, as_of=demand["date"].max())
        scenario = make_scenario(stats)
        orders = recommend_orders(scenario, stats)
        products = to_products(orders)
        limits = (scenario.budget, scenario.storage_capacity)
        best = optimize(products, *limits)
    except SupplyChainError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    full = {p.stock_code: p.full_order for p in products}
    print("Stock, delivery times and costs are INVENTED (see scenario.py).")
    for name, plan in (("order everything (step 4)", full), ("optimized (step 5)", best)):
        spend = sum(p.unit_cost * plan[p.stock_code] for p in products)
        print(f"\n{name}")
        print(f"  products ordered: {sum(units > 0 for units in plan.values())}")
        print(f"  spend: {spend:,.2f} GBP (budget {scenario.budget:,.2f})")
        print(f"  plan cost: {plan_cost(products, plan):,.2f} GBP")
        print(f"  limits broken: {', '.join(broken_limits(products, plan, *limits)) or 'none'}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    orders.assign(optimized_order=orders["stock_code"].map(best)).to_csv(args.out, index=False)
    print(f"\nsaved to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
