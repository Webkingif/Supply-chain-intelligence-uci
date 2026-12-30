"""Stage 3a: three simple forecasts.

They are deliberately basic. A clever model later on is only worth having if it beats them.

``forecast`` ties everything together.

Models never see the demand table, only a ``History`` that stops at the cutoff (the last day we
pretend to know). That makes it hard to peek at the future by accident.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import pandas as pd

from supply_chain.core.exceptions import DataError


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
    """Reshape the demand table into a History using only rows up to cutoff."""

    # 1. Remove future observations first.
    historical = demand.loc[demand["date"] <= cutoff].copy()

    # 2. Check that historical data exists.
    if historical.empty:
        raise DataError(f"No demand history available on or before {cutoff}.")

    # 3. Convert the long table into a wide table.
    units = historical.pivot(
        index="date",
        columns="stock_code",
        values="units",
    )

    # 4. Sort dates chronologically.
    units = units.sort_index()

    # 5. Extract whether the shop was open on each date.
    is_open = (
        historical[["date", "is_trading_day"]]
        .drop_duplicates(subset="date")
        .set_index("date")["is_trading_day"]
        .reindex(units.index)
        .astype(bool)
    )

    return History(
        units=units,
        is_open=is_open,
    )


def naive(history: History, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Predict that every day will be like the last open day."""

    # 1. Select only days when the shop was open.
    open_history = history.units.loc[history.is_open]

    # 2. Get the most recent available observation for each product.
    last_values = open_history.ffill().iloc[-1]

    # 3. Products without an available observation receive zero.
    last_values = last_values.fillna(0.0)

    # 4. Repeat the values for every forecast day.
    predictions = pd.DataFrame(
        [last_values.to_numpy()] * len(days),
        index=days,
        columns=history.units.columns,
    )

    return predictions.astype("float64")


def moving_average(
    history: History,
    days: pd.DatetimeIndex,
    window: int = 28,
) -> pd.DataFrame:
    """Predict the average of the last window open days."""

    # 1. Keep only days when the shop was open.
    open_history = history.units.loc[history.is_open]

    # 2. Select the most recent window open days.
    recent_history = open_history.tail(window)

    # 3. Calculate the average demand for each product.
    average_values = recent_history.mean()

    # 4. Products without available observations receive zero.
    average_values = average_values.fillna(0.0)

    # 5. Repeat the average for every forecast day.
    predictions = pd.DataFrame(
        [average_values.to_numpy()] * len(days),
        index=days,
        columns=history.units.columns,
    )

    return predictions.astype("float64")


def seasonal_naive(
    history: History,
    days: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Predict that each day will be like the same weekday in the last known week."""

    # 1. Calculate the naive forecast as a fallback.
    fallback = naive(history, days)

    predictions = []

    # 2. Process each forecast date.
    for day in days:
        # Number of days between the cutoff and forecast date.
        days_ahead = (day - history.units.index[-1]).days

        # Days 1-7 look back 7 days.
        # Days 8-14 look back 14 days, etc.
        weeks_back = (days_ahead + 6) // 7

        reference_day = day - pd.Timedelta(days=7 * weeks_back)

        # 3. If the reference date is outside our history,
        # use the naive forecast.
        if reference_day not in history.units.index:
            predictions.append(fallback.loc[day])
            continue

        # 4. If the shop was closed on the reference day,
        # predict zero demand for every product.
        if not history.is_open.loc[reference_day]:
            predictions.append(
                pd.Series(
                    0.0,
                    index=history.units.columns,
                )
            )
            continue

        # 5. Otherwise, use demand from the reference day.
        reference_values = history.units.loc[reference_day]

        # 6. If a product did not yet exist on that date,
        # fall back to its naive forecast.
        reference_values = reference_values.fillna(fallback.loc[day])

        predictions.append(reference_values)

    # 7. Combine all predictions into a DataFrame.
    result = pd.DataFrame(
        predictions,
        index=days,
        columns=history.units.columns,
    )

    return result.astype("float64")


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
