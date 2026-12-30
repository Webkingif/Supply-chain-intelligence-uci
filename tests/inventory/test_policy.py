"""Step 4 checklist. These fail until the TODOs in policy.py are done."""

from pathlib import Path

import pandas as pd
import pytest

from supply_chain.data.ingestion import load_transactions
from supply_chain.datasets.demand import build_demand_table
from supply_chain.inventory.policy import (
    demand_spread,
    demand_stats,
    recommend_orders,
    round_order,
    target_stock,
)
from supply_chain.inventory.scenario import make_scenario

SAMPLE = Path(__file__).parents[1] / "fixtures" / "sample.csv"


# --- TODO 1


def test_stats_use_every_day_in_the_window_and_nothing_else() -> None:
    demand = pd.DataFrame(
        {
            "stock_code": ["A"] * 6 + ["B"],
            "date": pd.to_datetime([f"2010-01-0{d}" for d in (1, 2, 3, 4, 5, 6, 5)]),
            "units": [900, 4, 0, 0, 8, 900, 7],
            "price": [9.0, 2.0, None, None, 3.0, 9.0, 1.5],
            "is_trading_day": [True, True, False, True, True, True, True],
        }
    )
    out = demand_stats(demand, as_of=pd.Timestamp("2010-01-05"), window=4)
    assert list(out.columns) == ["stock_code", "mean_daily", "std_daily", "median_price"]
    assert out["stock_code"].tolist() == ["A", "B"]
    assert out["mean_daily"].tolist() == [3, 7]  # (4 + 0 + 0 + 8) / 4
    assert out["std_daily"].tolist() == pytest.approx([11**0.5, 0])
    assert out["median_price"].tolist() == [2.5, 1.5]


# --- TODO 2


def test_spread_with_on_time_deliveries_grows_with_the_square_root_of_days() -> None:
    assert demand_spread(days=4, mean_daily=10, std_daily=3, lead_time_std=0) == pytest.approx(6)


def test_spread_includes_late_deliveries() -> None:
    # sqrt(4 * 3^2 + 4^2 * 2^2) = sqrt(36 + 64)
    assert demand_spread(days=4, mean_daily=4, std_daily=3, lead_time_std=2) == pytest.approx(10)


# --- TODO 3


def test_target_has_no_cushion_at_a_50_percent_service_level() -> None:
    target = target_stock(
        mean_daily=2,
        std_daily=5,
        lead_time=3,
        lead_time_std=1,
        review_period=7,
        service_level=0.5,
    )
    assert target == pytest.approx(20)


def test_target_matches_the_worked_example() -> None:
    """Product 10001: 1.8 * 13 = 23.4 expected, plus a cushion of about 21.6."""
    target = target_stock(
        mean_daily=1.8,
        std_daily=3.6,
        lead_time=6,
        lead_time_std=1.2,
        review_period=7,
        service_level=0.95,
    )
    assert target == pytest.approx(45.0438, abs=0.001)


# --- TODO 4


@pytest.mark.parametrize(
    ("needed", "moq", "pack_size", "expected"),
    [
        (0, 10, 6, 0),  # nothing needed, so the minimum does not matter
        (-5, 10, 6, 0),
        (22.04, 0, 1, 23),  # up, never down
        (24, 0, 12, 24),  # already whole packs
        (25, 0, 12, 36),
        (3, 15, 1, 15),  # raised to the minimum
        (3, 15, 6, 18),  # the minimum itself is not a whole number of packs
    ],
)
def test_round_order(needed: float, moq: int, pack_size: int, expected: int) -> None:
    result = round_order(needed, moq, pack_size)
    assert result == expected
    assert isinstance(result, int)


# --- everything together


def test_recommend_orders_on_the_sample_file() -> None:
    demand = build_demand_table(load_transactions(SAMPLE).frame).demand
    stats = demand_stats(demand, as_of=demand["date"].max())
    scenario = make_scenario(stats)
    orders = recommend_orders(scenario, stats)
    assert orders.set_index("stock_code")["order"].to_dict() == {
        "10001": 23,
        "10002A": 15,
        "10003": 60,
    }
    assert orders["order_value"].sum() == pytest.approx(76.35)
    assert scenario.budget == pytest.approx(65.52)  # too little: that is step 5's problem
