"""Stage 7a: a machine learning forecast, called gradient boosting.

It learns from examples: "when recent sales looked like this, the product went on to sell that".
Every training example stands on some past day, its *origin*. Its features only use data up to the
origin, which ``cut_history`` guarantees; its answer is what really sold afterwards.
"""

from typing import Final

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from supply_chain.forecasting.models import History, moving_average

PRODUCT_FEATURES: Final = [
    "mean_7",
    "mean_28",
    "mean_91",
    "share_sold",
    "std_28",
    "last",
    "age",
]

DAY_FEATURES: Final = [
    "weekday_mean",
    "days_ahead",
    "weekday",
    "month",
    "day",
]

FEATURES: Final = [*PRODUCT_FEATURES, *DAY_FEATURES]

ORIGIN_STEP = 7
LOOKBACK = 364
MIN_HISTORY = 28


def cut_history(history: History, day: pd.Timestamp) -> History:
    """Return historical data available up to and including a given day."""

    units = history.units.loc[:day].dropna(axis="columns", how="all")
    is_open = history.is_open.loc[:day]

    return History(units=units, is_open=is_open)


def new_model() -> HistGradientBoostingRegressor:
    """Create a gradient-boosting model for demand forecasting."""

    return HistGradientBoostingRegressor(
        loss="poisson",
        learning_rate=0.05,
        max_iter=200,
        min_samples_leaf=50,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=0,
    )


def product_features(history: History) -> pd.DataFrame:
    """Describe each product's recent sales, one row per product."""

    # Use only open trading days when calculating demand statistics.
    open_units = history.units.loc[history.is_open]

    if open_units.empty:
        raise ValueError("Cannot build features without open historical days.")

    products = history.units.columns
    last_day = history.units.index[-1]

    recent_7 = open_units.tail(7)
    recent_28 = open_units.tail(28)
    recent_91 = open_units.tail(91)

    mean_7 = recent_7.mean()
    mean_28 = recent_28.mean()
    mean_91 = recent_91.mean()

    # Share of observed days in the last 28 open days
    # on which the product recorded at least one sale.
    share_sold = recent_28.gt(0).sum() / recent_28.notna().sum()

    std_28 = recent_28.std(ddof=0)

    # Most recent observed demand for each product.
    last = open_units.ffill().iloc[-1]

    # Number of calendar days since each product first appeared.
    first_sale = history.units.apply(lambda column: column.first_valid_index())

    age = pd.Series(
        {
            product: (
                (last_day - first_sale[product]).days + 1
                if pd.notna(first_sale[product])
                else np.nan
            )
            for product in products
        }
    )

    return pd.DataFrame(
        {
            "mean_7": mean_7,
            "mean_28": mean_28,
            "mean_91": mean_91,
            "share_sold": share_sold,
            "std_28": std_28,
            "last": last,
            "age": age,
        },
        index=products,
    )


def features(
    history: History,
    days: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Build product and calendar features for each forecast day."""

    product_table = product_features(history)
    open_units = history.units.loc[history.is_open]
    open_weekdays = pd.DatetimeIndex(open_units.index).day_of_week
    last_day = history.units.index[-1]

    tables = []

    for day in days:
        table = product_table.copy()

        # Find historical observations from the same weekday.
        same_weekday = open_units.loc[open_weekdays == day.day_of_week]

        weekday_history = same_weekday.tail(4)

        # Average demand for this weekday over the last four available observations.
        # Missing when there are none: the model handles missing values itself.
        weekday_mean = weekday_history.mean()

        # If no same-weekday observation exists for a product,
        # fall back to its overall recent mean.

        table["weekday_mean"] = weekday_mean

        # Calendar features.
        table["days_ahead"] = (day - last_day).days
        table["weekday"] = day.day_of_week
        table["month"] = day.month
        table["day"] = day.day

        tables.append(table[FEATURES])

    # Combine the individual daily tables into one DataFrame.
    result = pd.concat(
        tables,
        keys=days,
        names=["date", "stock_code"],
    )

    return result


def training_examples(
    history: History,
    horizon: int,
) -> tuple[pd.DataFrame, pd.Series]:
    """Create supervised training examples using rolling forecast origins."""

    if horizon <= 0:
        raise ValueError("horizon must be greater than zero.")

    last_day = history.units.index[-1]

    # Most recent origin must leave enough future days
    # for the model's target horizon.
    newest_origin = last_day - pd.Timedelta(days=horizon)

    # Do not use origins older than the lookback period.
    oldest_origin = last_day - pd.Timedelta(days=LOOKBACK)

    all_features = []
    all_targets = []

    origin = newest_origin

    while origin >= oldest_origin:
        historical = cut_history(history, origin)

        # Skip origins without sufficient history.
        if len(historical.units) >= MIN_HISTORY:
            future_days = pd.date_range(
                start=origin + pd.Timedelta(days=1),
                periods=horizon,
                freq="D",
            )

            # Build features using information available
            # only up to the current forecast origin.
            table = features(historical, future_days)

            # Actual sales are used as training targets.
            # They are not used to calculate the features.
            targets = pd.Series(history.units.stack()).reindex(table.index)

            # Keep only open trading days with observed targets.
            open_mask = pd.Series(
                [history.is_open.get(day, False) for day, _ in table.index],
                index=table.index,
            )

            valid = targets.notna() & open_mask

            table = table.loc[valid]
            targets = targets.loc[valid]

            if not table.empty:
                all_features.append(table)
                all_targets.append(targets)

        # Move the forecast origin backwards by one week.
        origin -= pd.Timedelta(days=ORIGIN_STEP)

    if not all_features:
        return (
            pd.DataFrame(columns=FEATURES),
            pd.Series(dtype=float),
        )

    X = pd.concat(all_features)
    y = pd.concat(all_targets)

    return X, y


def gradient_boosting(
    history: History,
    days: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Forecast product demand using gradient boosting."""

    # Generate historical training examples.
    X, y = training_examples(history, horizon=len(days))

    # If there are too few training examples,
    # use the moving-average model instead.
    if len(X) < 100:
        return moving_average(history, days)

    # Create and train the gradient-boosting model.
    model = new_model()
    model.fit(X, y)

    # Build features for the actual forecast dates.
    prediction_features = features(history, days)

    # Generate predictions.
    predictions = model.predict(prediction_features)

    # Reshape predictions into a date × product DataFrame.
    result = pd.DataFrame(
        predictions.reshape(len(days), len(history.units.columns)),
        index=days,
        columns=history.units.columns,
    )

    # Demand cannot be negative.
    return result.clip(lower=0)
