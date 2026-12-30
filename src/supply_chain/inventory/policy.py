"""Stage 4: how much of each product should we order today?

    demand_stats -> target_stock (uses demand_spread) -> round_order

``recommend_orders`` ties these together and is already written. Fill in the four functions
marked TODO, in order: ``pytest -k stats``, ``pytest -k spread``, ``pytest -k target`` and
``pytest -k round_order``.

The idea: we can order once every ``review_period`` days, and an order takes ``lead_time`` days to
arrive. So today's order must last until the *next* one arrives: review_period + lead_time days.
Order enough to cover normal demand for that long, plus a cushion for bad luck.
"""

import math  # noqa: F401  (needed by TODOs 2 and 4)
from statistics import NormalDist  # noqa: F401  (needed by TODO 3)

import pandas as pd

from supply_chain.inventory.scenario import Scenario


def demand_stats(demand: pd.DataFrame, as_of: pd.Timestamp, window: int = 91) -> pd.DataFrame:
    """Each product's recent demand. Returns stock_code, mean_daily, std_daily, median_price.

    TODO 1
    - Use the ``window`` days ending on as_of: as_of itself counts, later days do not.
    - mean_daily is the average of units, std_daily its standard deviation. Include *every* day,
      closed ones too: here we count how fast stock runs down per calendar day.
    - Use ``ddof=0`` for the standard deviation (pandas uses 1 unless told otherwise).
    - median_price is the median of price; missing prices are skipped automatically.
    """
    raise NotImplementedError("TODO 1: demand_stats")


def demand_spread(days: float, mean_daily: float, std_daily: float, lead_time_std: float) -> float:
    """How far total demand over ``days`` typically strays from its average, in units.

    TODO 2
        square root of (days * std_daily^2 + mean_daily^2 * lead_time_std^2)

    The first part is demand going up and down. The second is deliveries arriving early or late.
    """
    raise NotImplementedError("TODO 2: demand_spread")


def target_stock(
    mean_daily: float,
    std_daily: float,
    lead_time: float,
    lead_time_std: float,
    review_period: float,
    service_level: float,
) -> float:
    """The stock level to order up to, in units.

    TODO 3
    - days to cover = review_period + lead_time
    - expected demand = mean_daily * days to cover
    - cushion (called safety stock) = z * demand_spread over those days
    - z says how careful to be. ``NormalDist().inv_cdf(service_level)`` gives it: 0 for a 50%
      chance of not running out, about 1.64 for 95%.
    - Return expected demand + cushion.
    """
    raise NotImplementedError("TODO 3: target_stock")


def round_order(needed: float, moq: int, pack_size: int) -> int:
    """Turn the units needed into an order the supplier accepts.

    TODO 4
    - If needed is 0 or less, order 0. The minimum does not force an order.
    - Otherwise order at least ``moq``, rounded *up* to whole packs of ``pack_size``.
    """
    raise NotImplementedError("TODO 4: round_order")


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
