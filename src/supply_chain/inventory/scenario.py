"""INVENTED stock, supplier and cost data. Already written; nothing to do here.

The real dataset only records sales. It has no stock levels, delivery times or costs, so this file
makes them up: random numbers within sensible ranges, sized to each product's real demand and
price. The same seed always gives the same numbers.

So every result from stage 4 onwards shows how the method works. None of it is a real saving.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from supply_chain.core.exceptions import DataError

REVIEW_PERIOD_DAYS = 7
SERVICE_LEVEL = 0.95


@dataclass(frozen=True)
class Scenario:
    """The invented facts.

    items: one row per product:
        stock_code, on_hand and on_order (units), lead_time and lead_time_std (days from ordering
        to delivery), review_period (days between orders), service_level (chance of not running
        out), unit_cost, order_cost (per order) and shortage_cost (per unit short) in GBP,
        holding_rate (yearly cost of keeping stock, as a share of unit_cost), moq (smallest order
        allowed), pack_size, unit_volume (storage space per unit).
    budget: GBP available for this round of orders.
    storage_capacity: total storage space.
    """

    items: pd.DataFrame
    budget: float
    storage_capacity: float


def make_scenario(stats: pd.DataFrame, products: int = 50, seed: int = 42) -> Scenario:
    """Invent facts for the ``products`` with the highest mean_daily in ``demand_stats``' output."""
    ranked = stats.sort_values(["mean_daily", "stock_code"], ascending=[False, True])
    chosen = ranked.head(products)
    chosen = chosen[(chosen["mean_daily"] > 0) & (chosen["median_price"] > 0)]
    if chosen.empty:
        raise DataError("No product has both recent sales and a price.")
    chosen = chosen.sort_values("stock_code", ignore_index=True)

    # The order of these random draws matters: changing it changes every number after it.
    rng = np.random.default_rng(seed)
    rows = []
    for code, mean, price in zip(
        chosen["stock_code"], chosen["mean_daily"], chosen["median_price"], strict=True
    ):
        lead_time = int(rng.integers(5, 22))
        on_hand = round(mean * rng.uniform(3, 25))
        on_order = round(mean * lead_time * 0.5) if rng.random() < 0.3 else 0
        rng.integers(0, 3)  # reserved for choosing a supplier; not used yet
        rows.append(
            {
                "stock_code": code,
                "on_hand": on_hand,
                "on_order": on_order,
                "lead_time": lead_time,
                "lead_time_std": round(lead_time * 0.2, 3),
                "review_period": REVIEW_PERIOD_DAYS,
                "service_level": SERVICE_LEVEL,
                "unit_cost": round(price * 0.6, 4),
                "order_cost": 25.0,
                "shortage_cost": round(price * 0.5, 4),
                "holding_rate": 0.25,
                "moq": round(mean * rng.uniform(0, 7)),
                "pack_size": int(rng.choice([1, 6, 12, 24])),
                "unit_volume": round(rng.uniform(0.5, 3), 3),
            }
        )
    items = pd.DataFrame(rows)
    weekly_cost = (items["unit_cost"] * chosen["mean_daily"]).sum() * REVIEW_PERIOD_DAYS
    monthly_volume = (items["unit_volume"] * chosen["mean_daily"]).sum() * 30
    return Scenario(
        items=items,
        budget=round(float(weekly_cost), 2),
        storage_capacity=round(float(monthly_volume), 2),
    )
