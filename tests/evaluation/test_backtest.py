"""Step 3b checklist. These fail until the TODOs in backtest.py are done."""

import math

import pandas as pd
import pytest

from supply_chain.evaluation.backtest import (
    rolling_cutoffs,
    run_backtest,
    score,
    top_products,
    wape,
)
from supply_chain.forecasting.models import MODELS, History


def sales(*rows: tuple[str, str, int]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["stock_code", "date", "units"])
    return frame.assign(date=pd.to_datetime(frame["date"]))


# --- TODO 5


def test_wape_ignores_the_direction_of_a_miss() -> None:
    assert wape(pd.Series([10, 0, 10]), pd.Series([7.0, 3.0, 14.0])) == pytest.approx(0.5)


def test_wape_is_not_a_number_when_nothing_sold() -> None:
    assert math.isnan(wape(pd.Series([0, 0]), pd.Series([1.0, 0.0])))


# --- TODO 6


def test_cutoffs_are_oldest_first_and_leave_room_to_check() -> None:
    out = rolling_cutoffs(pd.Timestamp("2010-03-31"), horizon=10, count=3, step=7)
    assert out == [pd.Timestamp(d) for d in ("2010-03-07", "2010-03-14", "2010-03-21")]


# --- TODO 7


def test_top_products_ignores_later_sales_and_breaks_ties_by_code() -> None:
    demand = sales(
        ("C", "2010-01-01", 5),
        ("B", "2010-01-02", 5),
        ("A", "2010-01-01", 1),
        ("D", "2010-01-01", 3),
        ("D", "2010-01-02", 3),
        ("A", "2010-01-03", 999),
    )
    assert top_products(demand, 3, until=pd.Timestamp("2010-01-02")) == ["D", "B", "C"]


# --- everything together


def steady_demand() -> pd.DataFrame:
    """Two products that sell the same amount every day, so any sensible model is perfect."""
    days = pd.date_range("2010-01-01", periods=60)
    parts = [
        pd.DataFrame({"stock_code": code, "date": days, "units": units, "is_trading_day": True})
        for code, units in (("A", 4), ("B", 6))
    ]
    return pd.concat(parts, ignore_index=True)


def test_run_backtest_is_perfect_on_steady_demand() -> None:
    results = run_backtest(steady_demand(), MODELS, horizon=7, count=2, step=7)
    assert len(results) == 3 * 2 * 7 * 2  # models x cutoffs x days x products
    scores = score(results)
    assert set(scores["model"]) == set(MODELS)
    assert scores["product_wape"].tolist() == [0, 0, 0]


def test_run_backtest_misses_can_cancel_out_in_the_total() -> None:
    def swapped(history: History, days: pd.DatetimeIndex) -> pd.DataFrame:
        return pd.DataFrame({"A": 6.0, "B": 4.0}, index=days)

    scores = score(run_backtest(steady_demand(), {"swapped": swapped}, horizon=7, count=1))
    assert scores.loc[0, "product_wape"] == pytest.approx(0.4)
    assert scores.loc[0, "total_wape"] == 0
