"""Stage 5a: judge a plan, whoever made it.

A plan says how many units to order of each product: ``{"10001": 23, "10003": 0}``.

``plan_cost`` and ``broken_limits`` use plain arithmetic and know nothing about the optimizer, so
they can check its answer.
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
    """Turn stage 4's table into products."""
    yearly = orders["unit_cost"] * orders["holding_rate"]
    table = orders.assign(
        full_order=orders["order"], holding_cost=yearly * orders["review_period"] / 365
    )
    columns = list(Product.__dataclass_fields__)
    rows = table[columns].to_dict(orient="records")
    return [Product(**{str(name): value for name, value in row.items()}) for row in rows]


def plan_cost(products: Sequence[Product], plan: Plan) -> float:
    """What a plan costs us, in GBP. Lower is better."""

    total_cost = 0.0

    for product in products:
        quantity = plan.get(product.stock_code, 0)

        # Fixed ordering fee: charged only when we order something.
        if quantity > 0:
            total_cost += product.order_cost

        # Holding cost for every unit ordered.
        total_cost += quantity * product.holding_cost

        # Shortage cost for the part of the gap we did not order.
        shortage = max(0, product.gap - quantity)
        total_cost += shortage * product.shortage_cost

    return total_cost


def broken_limits(
    products: Sequence[Product],
    plan: Plan,
    budget: float,
    storage_capacity: float,
) -> list[str]:
    """Which shared limits a plan breaks."""

    total_spending = 0.0
    total_storage = 0.0

    for product in products:
        quantity = plan.get(product.stock_code, 0)

        total_spending += quantity * product.unit_cost

        total_storage += (product.position + quantity) * product.unit_volume

    broken = []

    tolerance = 1e-6

    if total_spending > budget + tolerance:
        broken.append("budget")

    if total_storage > storage_capacity + tolerance:
        broken.append("storage")

    return broken
