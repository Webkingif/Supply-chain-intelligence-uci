"""Stage 4: how much of each product should we order today?

    demand_stats -> target_stock (uses demand_spread) -> round_order

``recommend_orders`` ties these together.

The idea: we can order once every ``review_period`` days, and an order takes ``lead_time`` days to
arrive. So today's order must last until the *next* one arrives: review_period + lead_time days.
Order enough to cover normal demand for that long, plus a cushion for bad luck.
"""

import math
from statistics import NormalDist

import pandas as pd

from supply_chain.inventory.scenario import Scenario


def demand_stats(demand: pd.DataFrame, as_of: pd.Timestamp, window: int = 91) -> pd.DataFrame:
    """Each product's recent demand. Returns stock_code, mean_daily, std_daily, median_price."""

    as_of = pd.Timestamp(as_of).normalize()
    start_date = as_of - pd.Timedelta(days=window - 1)

    recent = demand.loc[(demand["date"] >= start_date) & (demand["date"] <= as_of)]

    stats = (
        recent.groupby("stock_code")
        .agg(
            mean_daily=("units", "mean"),
            std_daily=("units", lambda values: values.std(ddof=0)),
            median_price=("price", "median"),
        )
        .reset_index()
    )

    return stats


def demand_spread(days: float, mean_daily: float, std_daily: float, lead_time_std: float) -> float:
    """How far total demand over days typically strays from its average, in units."""

    return math.sqrt(days * std_daily**2 + mean_daily**2 * lead_time_std**2)


def target_stock(
    mean_daily: float,
    std_daily: float,
    lead_time: float,
    lead_time_std: float,
    review_period: float,
    service_level: float,
) -> float:
    """The stock level to order up to, in units."""

    days = review_period + lead_time

    expected_demand = mean_daily * days

    spread = demand_spread(
        days,
        mean_daily,
        std_daily,
        lead_time_std,
    )

    z = NormalDist().inv_cdf(service_level)

    safety_stock = z * spread

    return expected_demand + safety_stock


def round_order(needed: float, moq: int, pack_size: int) -> int:
    """Turn the units needed into an order the supplier accepts."""

    if needed <= 0:
        return 0

    minimum_order = max(needed, moq)

    return math.ceil(minimum_order / pack_size) * pack_size


def recommend_orders(scenario: Scenario, stats: pd.DataFrame) -> pd.DataFrame:
    """Work out an order for every product in the scenario. This is what later stages call.

    Returns the scenario's items plus:
        mean_daily, std_daily
        position        units we have or are already waiting for
        target          units we want
        gap             target - position, never below 0
        order           gap rounded to an allowed order
        order_value     what the order costs, in GBP
        may_run_out     True if stock on hand will not last until a delivery ordered today
    """
    out = scenario.items.merge(
        stats[["stock_code", "mean_daily", "std_daily"]],
        on="stock_code",
        how="left",
        validate="one_to_one",
    )
    out["position"] = out["on_hand"] + out["on_order"]
    # Same order as target_stock's arguments.
    inputs = ["mean_daily", "std_daily", "lead_time", "lead_time_std"]
    inputs += ["review_period", "service_level"]
    out["target"] = [target_stock(*row) for row in out[inputs].to_numpy(dtype=float)]
    out["gap"] = (out["target"] - out["position"]).clip(lower=0)
    out["order"] = [
        round_order(gap, moq, pack)
        for gap, moq, pack in zip(out["gap"], out["moq"], out["pack_size"], strict=True)
    ]
    out["order_value"] = out["order"] * out["unit_cost"]
    out["may_run_out"] = out["on_hand"] < out["mean_daily"] * out["lead_time"]
    return out
