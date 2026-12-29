"""Stage 3a: three simple forecasts.

They are deliberately basic. A clever model later on is only worth having if it beats them.

``forecast`` ties everything together and is already written. Fill in the four functions marked
TODO, in order: ``pytest -k history``, ``pytest -k naive_repeats``, ``pytest -k moving`` and
``pytest -k seasonal``.

Models never see the demand table, only a ``History`` that stops at the cutoff (the last day we
pretend to know). That makes it hard to peek at the future by accident.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import pandas as pd


@dataclass(frozen=True)
class History:
    """What was known at the cutoff.

    units: one row per day (every calendar day, the last one is the cutoff), one column per
        product. Missing before a product's first sale.
    is_open: True on days the shop was open; same days as ``units``.
    """

    units: pd.DataFrame
    is_open: pd.Series


#: A model takes the history and the days to predict. It returns one row per day to predict and
#: one column per product, in the same column order as ``history.units``.
Model = Callable[[History, pd.DatetimeIndex], pd.DataFrame]


def make_history(demand: pd.DataFrame, cutoff: pd.Timestamp) -> History:
    """Reshape the demand table into a ``History``, using only rows up to and including cutoff.

    TODO 1
    - Drop later rows *first*, before doing anything else.
    - Raise ``DataError`` (import it from supply_chain.core.exceptions) if nothing is left.
    - ``pivot`` turns the long table into one column per product.
    - is_open comes from is_trading_day. Every product has the same value on a given day.
    """
    raise NotImplementedError("TODO 1: make_history")


def naive(history: History, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Predict that every day will be like the last open day.

    TODO 2
    - For each product take the units on the most recent *open* day. A closed day's 0 says
      nothing about demand.
    - Repeat that value for all ``days``.
    """
    raise NotImplementedError("TODO 2: naive")


def moving_average(history: History, days: pd.DatetimeIndex, window: int = 28) -> pd.DataFrame:
    """Predict the average of the last ``window`` open days.

    TODO 3
    - Use open days only, as in ``naive``. Zeros on open days do count.
    - A product on sale for fewer than ``window`` open days uses the ones it has.
    """
    raise NotImplementedError("TODO 3: moving_average")


def seasonal_naive(history: History, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Predict that each day will be like the same weekday in the last known week.

    TODO 4
    - For each day, step back 7 days at a time until you reach a day at or before the cutoff.
      So days 1-7 look back one week, days 8-14 two weeks, and so on.
    - If the shop was closed on that day, this gives 0, which is what we want here.
    - If a product has no value for that day (not on sale yet), use ``naive``'s value instead.
    """
    raise NotImplementedError("TODO 4: seasonal_naive")


#: The models to compare, by name.
MODELS: Final[dict[str, Model]] = {
    "naive": naive,
    "moving_average": moving_average,
    "seasonal_naive": seasonal_naive,
}


def usually_closed_weekdays(history: History) -> set[int]:
    """Weekdays (Monday = 0) open on under 10% of their dates in the last year. Here: Saturday."""
    last_year = history.is_open.iloc[-364:]
    share_open = last_year.groupby(pd.DatetimeIndex(last_year.index).day_of_week).mean()
    return set(share_open.index[share_open < 0.1])


def forecast(
    demand: pd.DataFrame, model: Model, cutoff: pd.Timestamp, horizon: int
) -> pd.DataFrame:
    """Predict the ``horizon`` days after cutoff. This is what later stages call.

    Predictions are set to 0 on weekdays the shop is usually closed, whatever the model says.
    """
    history = make_history(demand, cutoff)
    days = pd.date_range(cutoff + pd.Timedelta(days=1), periods=horizon)
    predicted = model(history, days)
    predicted.loc[days.day_of_week.isin(list(usually_closed_weekdays(history)))] = 0.0
    return predicted
