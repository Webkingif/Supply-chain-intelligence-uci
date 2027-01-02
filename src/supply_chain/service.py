"""Stage 7b: the two questions people can ask, answered with everything built so far.

    product_forecast   how much of this product will we sell?
    order_plan         what should we order with this much money and space?

The API and the dashboard both call these functions. Neither does any calculation itself, so they
can never disagree.

Fill in the two functions marked TODO: ``pytest -k product_forecast`` and ``pytest -k order_plan``.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import pandas as pd

from supply_chain.datasets.demand import load_demand
from supply_chain.forecasting.boosting import gradient_boosting
from supply_chain.forecasting.models import MODELS, Model
from supply_chain.inventory.policy import demand_stats, recommend_orders
from supply_chain.inventory.scenario import Scenario, make_scenario
from supply_chain.optimization.plan import Product, to_products

DEFAULT_DEMAND: Final = Path("data/processed/demand.parquet")

ModelName = Literal["moving_average", "gradient_boosting", "naive", "seasonal_naive"]
ALL_MODELS: Final[dict[str, Model]] = MODELS | {"gradient_boosting": gradient_boosting}


@dataclass(frozen=True)
class Planner:
    """Everything needed to answer questions. Loaded once, then only read."""

    demand: pd.DataFrame  # step 2's table, only for the products we plan for
    scenario: Scenario
    orders: pd.DataFrame  # step 4's table
    products: list[Product]


@dataclass(frozen=True)
class OrderPlan:
    """A plan and how good it is. Money is in GBP."""

    orders: pd.DataFrame  # columns stock_code, units, cost, may_run_out
    spend: float
    plan_cost: float
    fill_rate: float  # simulated share of customer demand met


def load_planner(path: Path) -> Planner:
    """Read step 2's table and prepare the rest. Already written."""
    demand = load_demand(path)
    stats = demand_stats(demand, as_of=demand["date"].max())
    scenario = make_scenario(stats)
    orders = recommend_orders(scenario, stats)
    planned = demand[demand["stock_code"].isin(orders["stock_code"])]
    return Planner(planned, scenario, orders, to_products(orders))


def product_forecast(
    planner: Planner, stock_code: str, model: ModelName, days: int
) -> pd.DataFrame:
    """Expected sales of one product for the ``days`` days after the data ends.

    Returns columns date and units, one row per day, numbered from 0.

    TODO 1
    - If stock_code is not in ``planner.orders``, raise ``UnknownProductError`` with a message that
      contains the code.
    - Call step 3's ``forecast`` with ``planner.demand``, the function for this model from
      ``ALL_MODELS``, and the last date in the data as the cutoff.
    - Pick this product's column and turn it into the two-column table.
    """
    raise NotImplementedError("TODO 1: product_forecast")


def order_plan(planner: Planner, budget: float, storage_capacity: float) -> OrderPlan:
    """The best orders within these limits, and how well they would work.

    TODO 2. Each part is a function you have already written or used:
    - the plan            ``optimize``, step 5
    - what it costs us    ``plan_cost``, step 5
    - demand met          ``simulate_plan``, step 6, with its default settings
    Then build the orders table: only products that are ordered (units above 0), most expensive
    first, numbered from 0. ``cost`` is units * unit_cost, and ``spend`` is the sum of ``cost``.
    Tip: start from ``planner.orders`` and use ``.map(plan)`` on its stock_code column.
    """
    raise NotImplementedError("TODO 2: order_plan")
