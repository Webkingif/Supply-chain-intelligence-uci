"""Step 7b checklist, part 1. These fail until the TODOs in service.py are done."""

from typing import get_args

import pandas as pd
import pytest

from supply_chain.core.exceptions import NoPlanError, UnknownProductError
from supply_chain.forecasting.models import MODELS, forecast
from supply_chain.optimization.plan import broken_limits, plan_cost
from supply_chain.service import ALL_MODELS, ModelName, Planner, order_plan, product_forecast
from supply_chain.simulation.engine import simulate_plan


def test_every_model_name_has_a_model() -> None:
    assert set(get_args(ModelName)) == set(ALL_MODELS)


# --- TODO 1


def test_product_forecast_matches_step_3(planner: Planner) -> None:
    out = product_forecast(planner, "B2", "seasonal_naive", days=10)
    last = planner.demand["date"].max()
    expected = forecast(planner.demand, MODELS["seasonal_naive"], last, 10)["B2"]
    assert list(out.columns) == ["date", "units"]
    assert out.index.tolist() == list(range(10))
    assert out["date"].tolist() == list(pd.date_range(last + pd.Timedelta(days=1), periods=10))
    assert out["units"].tolist() == expected.tolist()


def test_product_forecast_uses_the_chosen_model(planner: Planner) -> None:
    average = product_forecast(planner, "A1", "moving_average", days=14)
    learned = product_forecast(planner, "A1", "gradient_boosting", days=14)
    assert average["units"].nunique() == 2  # the average, and 0 on closed Saturdays
    assert learned["units"].nunique() > 2


def test_product_forecast_names_an_unknown_product(planner: Planner) -> None:
    with pytest.raises(UnknownProductError, match="NOPE"):
        product_forecast(planner, "NOPE", "naive", days=7)


# --- TODO 2


def test_order_plan_reports_the_same_numbers_as_steps_5_and_6(planner: Planner) -> None:
    budget, storage = planner.scenario.budget, planner.scenario.storage_capacity
    out = order_plan(planner, budget, storage)
    units = dict.fromkeys(planner.orders["stock_code"], 0)
    units |= dict(zip(out.orders["stock_code"], out.orders["units"], strict=True))
    assert broken_limits(planner.products, units, budget, storage) == []
    assert out.plan_cost == pytest.approx(plan_cost(planner.products, units))
    assert out.fill_rate == pytest.approx(simulate_plan(planner.orders, units).fill_rate)
    assert out.spend == pytest.approx(out.orders["cost"].sum())


def test_order_plan_table_shows_only_what_is_ordered_most_expensive_first(planner: Planner) -> None:
    out = order_plan(planner, 1e9, 1e9).orders
    assert list(out.columns) == ["stock_code", "units", "cost", "may_run_out"]
    assert len(out) > 1
    assert out.index.tolist() == list(range(len(out)))
    assert (out["units"] > 0).all()
    assert out["cost"].is_monotonic_decreasing
    facts = planner.orders.set_index("stock_code").loc[out["stock_code"]]
    assert out["cost"].tolist() == pytest.approx(
        (out["units"].values * facts["unit_cost"]).tolist()
    )
    assert out["may_run_out"].tolist() == facts["may_run_out"].tolist()


def test_order_plan_without_money_orders_nothing(planner: Planner) -> None:
    out = order_plan(planner, 0, 1e9)
    assert len(out.orders) == 0
    assert out.spend == 0
    assert 0 < out.fill_rate < 1  # customers can still buy what is already in stock


def test_order_plan_passes_on_that_nothing_fits(planner: Planner) -> None:
    with pytest.raises(NoPlanError):
        order_plan(planner, 1000, storage_capacity=0)
