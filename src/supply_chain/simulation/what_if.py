"""What if things change? Redo steps 4 to 6 in a changed world. Already written.

The plans are made again for every case, because in real life you would re-plan too.
"""

from dataclasses import dataclass, replace
from typing import Final

import pandas as pd

from supply_chain.core.exceptions import NoPlanError
from supply_chain.inventory.policy import recommend_orders
from supply_chain.inventory.scenario import Scenario
from supply_chain.optimization.plan import to_products
from supply_chain.optimization.solver import optimize
from supply_chain.simulation.engine import simulate_plan


@dataclass(frozen=True)
class Case:
    """Each number multiplies the normal situation: demand=1.2 means 20% more demand."""

    name: str
    demand: float = 1.0
    lead_time: float = 1.0
    budget: float = 1.0
    storage: float = 1.0


CASES: Final = (
    Case("normal"),
    Case("demand +20%", demand=1.2),
    Case("demand -20%", demand=0.8),
    Case("deliveries take twice as long", lead_time=2.0),
    Case("half the budget", budget=0.5),
    Case("double the budget", budget=2.0),
    Case("30% less storage", storage=0.7),
)


def apply_case(
    scenario: Scenario, stats: pd.DataFrame, case: Case
) -> tuple[Scenario, pd.DataFrame]:
    """Return changed copies; the originals stay as they are."""
    items = scenario.items.assign(
        lead_time=(scenario.items["lead_time"] * case.lead_time).round().astype("int64"),
        lead_time_std=scenario.items["lead_time_std"] * case.lead_time,
    )
    changed = replace(
        scenario,
        items=items,
        budget=scenario.budget * case.budget,
        storage_capacity=scenario.storage_capacity * case.storage,
    )
    return changed, stats.assign(
        mean_daily=stats["mean_daily"] * case.demand, std_daily=stats["std_daily"] * case.demand
    )


def run_case(scenario: Scenario, stats: pd.DataFrame, case: Case) -> dict[str, object]:
    """Fill rates of both plans in one case. Missing if no plan fits the limits."""
    scenario, stats = apply_case(scenario, stats, case)
    orders = recommend_orders(scenario, stats)
    products = to_products(orders)
    everything = simulate_plan(orders, {p.stock_code: p.full_order for p in products})
    row: dict[str, object] = {"case": case.name, "order_everything": everything.fill_rate}
    try:
        best = simulate_plan(orders, optimize(products, scenario.budget, scenario.storage_capacity))
    except NoPlanError:
        return row | {"optimized": None, "optimized_bad_luck": None}
    return row | {"optimized": best.fill_rate, "optimized_bad_luck": best.bad_luck_fill_rate}
