"""Stage 5a: judge a plan, whoever made it.

A plan says how many units to order of each product: ``{"10001": 23, "10003": 0}``.

Fill in the two functions marked TODO: ``pytest -k plan_cost`` and ``pytest -k broken_limits``.
They use plain arithmetic and know nothing about the optimizer, so they can check its answer.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

Plan = Mapping[str, int]


@dataclass(frozen=True)
class Product:
    """What the optimizer needs to know about one product. Money is in GBP."""

    stock_code: str
    position: int  # units we have or are already waiting for
    gap: float  # units we want on top of that
    full_order: int  # stage 4's order: the gap rounded up to an allowed order
    moq: int
    pack_size: int
    unit_cost: float
    unit_volume: float
    order_cost: float  # fee for ordering this product at all, whatever the amount
    holding_cost: float  # per unit ordered, for keeping it until the next order
    shortage_cost: float  # per unit of the gap we do not order


def to_products(orders: pd.DataFrame) -> list[Product]:
    """Turn stage 4's table into products. Already written."""
    yearly = orders["unit_cost"] * orders["holding_rate"]
    table = orders.assign(
        full_order=orders["order"], holding_cost=yearly * orders["review_period"] / 365
    )
    columns = list(Product.__dataclass_fields__)
    rows = table[columns].to_dict(orient="records")
    return [Product(**{str(name): value for name, value in row.items()}) for row in rows]


def plan_cost(products: Sequence[Product], plan: Plan) -> float:
    """What a plan costs us, in GBP. Lower is better.

    TODO 1. Add up, over all products:
    - order_cost, but only if anything is ordered
    - holding_cost for each unit ordered
    - shortage_cost for each unit of the gap that is not ordered (never below 0 units)

    The price of the goods is *not* included: we get that back when they sell. It is limited by
    the budget instead.
    """
    raise NotImplementedError("TODO 1: plan_cost")


def broken_limits(
    products: Sequence[Product], plan: Plan, budget: float, storage_capacity: float
) -> list[str]:
    """Which shared limits a plan breaks: "budget", "storage", both (in that order) or neither.

    TODO 2
    - budget: units ordered * unit_cost, over all products, may not exceed ``budget``.
    - storage: (position + units ordered) * unit_volume, over all products, may not exceed
      ``storage_capacity``. Stock we already have takes up space too.
    - Computers round decimals, so allow being over by 0.000001 (1e-6).
    """
    raise NotImplementedError("TODO 2: broken_limits")
