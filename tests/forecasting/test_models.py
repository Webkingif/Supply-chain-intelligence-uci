"""Step 3a checklist. These fail until the TODOs in models.py are done."""

import pandas as pd
import pytest

from supply_chain.core.exceptions import DataError
from supply_chain.forecasting.models import (
    MODELS,
    History,
    forecast,
    make_history,
    moving_average,
    naive,
    seasonal_naive,
)

NEXT_TWO_DAYS = pd.date_range("2010-01-11", periods=2)


def small_history() -> History:
    """Friday 1 to Sunday 10 January 2010. The shop is closed on Saturday 2 and 9, and on 10."""
    days = pd.date_range("2010-01-01", "2010-01-10")
    missing = float("nan")
    units = pd.DataFrame(
        {
            "A": [1.0, 0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 0.0, 0.0],
            "B": [missing] * 5 + [10.0, 0.0, 2.0, 0.0, 0.0],
        },
        index=days,
    )
    return History(units=units, is_open=pd.Series(~days.day.isin([2, 9, 10]), index=days))


def demand_table(days: int = 60) -> pd.DataFrame:
    """Two products from Friday 1 January 2010, closed on Saturdays. B starts on day 11."""
    dates = pd.date_range("2010-01-01", periods=days)
    parts = []
    for code, start in (("A", 0), ("B", 10)):
        part = pd.DataFrame({"stock_code": code, "date": dates[start:]})
        part["is_trading_day"] = part["date"].dt.day_of_week != 5
        part["units"] = (part["date"].dt.day % 7).where(part["is_trading_day"], 0)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


# --- TODO 1


def test_history_shape_and_missing_days_before_first_sale() -> None:
    history = make_history(demand_table(), pd.Timestamp("2010-01-12"))
    assert list(history.units.columns) == ["A", "B"]
    assert history.units.index.tolist() == pd.date_range("2010-01-01", "2010-01-12").tolist()
    assert history.units["B"].isna().sum() == 10
    assert history.units.loc["2010-01-05", "A"] == 5
    assert history.is_open.index.equals(history.units.index)
    assert history.is_open[~history.is_open].index.day.tolist() == [2, 9]


def test_history_leaves_out_products_that_start_after_the_cutoff() -> None:
    history = make_history(demand_table(), pd.Timestamp("2010-01-05"))
    assert list(history.units.columns) == ["A"]


def test_history_before_any_data_is_a_clear_error() -> None:
    with pytest.raises(DataError):
        make_history(demand_table(), pd.Timestamp("2009-01-01"))


# --- TODO 2


def test_naive_repeats_the_last_open_day() -> None:
    out = naive(small_history(), NEXT_TWO_DAYS)
    assert out.index.equals(NEXT_TWO_DAYS)
    assert out["A"].tolist() == [7, 7]
    assert out["B"].tolist() == [2, 2]


# --- TODO 3


def test_moving_average_uses_open_days_only() -> None:
    out = moving_average(small_history(), NEXT_TWO_DAYS, window=4)
    assert out.index.equals(NEXT_TWO_DAYS)
    assert out["A"].tolist() == [5.5, 5.5]  # (4 + 5 + 6 + 7) / 4
    assert out["B"].tolist() == [4, 4]  # only three open days so far: (10 + 0 + 2) / 3


# --- TODO 4


def test_seasonal_looks_back_whole_weeks() -> None:
    days = pd.date_range("2010-01-11", periods=9)
    out = seasonal_naive(small_history(), days)
    assert out.index.equals(days)
    # Mon 11 -> Mon 4, ..., Sat 16 -> Sat 9 (closed), Sun 17 -> Sun 10 (closed), Mon 18 -> Mon 4
    assert out["A"].tolist() == [3, 4, 5, 6, 7, 0, 0, 3, 4]


def test_seasonal_falls_back_to_naive_when_a_product_is_too_new() -> None:
    out = seasonal_naive(small_history(), pd.date_range("2010-01-11", periods=4))
    assert out["B"].tolist() == [2, 2, 10, 0]  # Mon and Tue: B was not on sale a week earlier


# --- everything together


@pytest.mark.parametrize("name", list(MODELS))
def test_forecast_is_zero_on_saturdays_and_never_missing(name: str) -> None:
    out = forecast(demand_table(), MODELS[name], pd.Timestamp("2010-02-10"), horizon=14)
    assert out.shape == (14, 2)
    assert out.notna().all().all()
    assert (out[out.index.day_of_week == 5] == 0).all().all()


@pytest.mark.parametrize("name", list(MODELS))
def test_forecast_does_not_change_when_the_future_does(name: str) -> None:
    demand = demand_table()
    cutoff = pd.Timestamp("2010-02-10")
    changed = demand.assign(units=demand["units"].where(demand["date"] <= cutoff, 999))
    pd.testing.assert_frame_equal(
        forecast(demand, MODELS[name], cutoff, horizon=7),
        forecast(changed, MODELS[name], cutoff, horizon=7),
    )
