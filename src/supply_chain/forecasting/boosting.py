"""Stage 7a: a machine learning forecast, called gradient boosting.

The simple models each follow one fixed rule. This one learns its rules from examples: "on a day
when a product's recent sales looked like *this*, it went on to sell *that*". It builds 200 small
decision trees, each correcting the mistakes of the ones before. All products share one model, so
slow sellers benefit from patterns seen in others.

    product_features -> features -> training_examples -> gradient_boosting

Fill in the four functions marked TODO, in order: ``pytest -k product_features``,
``pytest -k day_features``, ``pytest -k training`` and ``pytest -k boosting_model``.

The danger is peeking. Every training example pretends to stand on some past day, its *origin*. Its
features may only use data up to the origin; its answer is what sold afterwards. ``cut_history``
makes that easy: build features from the cut history and they cannot contain the future.
"""

from typing import Final

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from supply_chain.forecasting.models import History, moving_average  # noqa: F401  (TODO 4)

PRODUCT_FEATURES: Final = ["mean_7", "mean_28", "mean_91", "share_sold", "std_28", "last", "age"]
DAY_FEATURES: Final = ["weekday_mean", "days_ahead", "weekday", "month", "day"]
FEATURES: Final = [*PRODUCT_FEATURES, *DAY_FEATURES]

ORIGIN_STEP = 7  # days between training origins
LOOKBACK = 364  # how far back training origins go
MIN_HISTORY = 28  # days of history an origin needs


def cut_history(history: History, day: pd.Timestamp) -> History:
    """The history as it looked on ``day``, without products that had not been sold yet."""
    units = history.units.loc[:day].dropna(axis="columns", how="all")
    return History(units=units, is_open=history.is_open.loc[:day])


def new_model() -> HistGradientBoostingRegressor:
    """The learner. Poisson loss suits counts: never negative, mostly small, sometimes big."""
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
    """Describe each product's recent sales. One row per product, columns PRODUCT_FEATURES.

    TODO 1. All but ``age`` look at *open* days only:
    - mean_7, mean_28, mean_91   average units over the last 7, 28 and 91 open days
    - share_sold                 share of the last 28 open days with at least one sale
    - std_28                     standard deviation over the last 28 open days (ddof=0)
    - last                       units on the last open day
    - age                        calendar days since the first sale, counting both ends
    Days before a product's first sale are missing. They must not count as zeros, so for
    share_sold divide by the number of days that are *not* missing.
    """
    raise NotImplementedError("TODO 1: product_features")


def features(history: History, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Everything the model may know when predicting ``days``. Columns are FEATURES, in order.

    One row per day and product: all products for the first day, then all for the second, and so
    on. The index has two levels, named "date" and "stock_code".

    TODO 2. Repeat product_features for every day and add:
    - weekday_mean   average units over the last 4 open days with the same weekday
    - days_ahead     days from the end of the history to this day (1 for the first day after it)
    - weekday        0 for Monday to 6 for Sunday
    - month, day     of the date
    Tips: ``assign`` adds the columns, and ``pd.concat(tables, keys=days, names=[...])`` stacks one
    table per day and builds the index. Work out product_features once, not once per day.
    For a table's weekdays write ``pd.DatetimeIndex(table.index).day_of_week``, or mypy complains.
    """
    raise NotImplementedError("TODO 2: features")


def training_examples(history: History, horizon: int) -> tuple[pd.DataFrame, pd.Series]:
    """Examples to learn from: ``(features, units really sold)``, with the same index.

    TODO 3
    - The newest origin is ``horizon`` days before the end of the history, so that all its answers
      are known. Go back ORIGIN_STEP days at a time, to at most LOOKBACK days before the end.
    - Skip origins with fewer than MIN_HISTORY days of history up to and including the origin.
    - For each origin: cut the history there, build features for the ``horizon`` days after it, and
      look up what each of those products really sold on those days.
    - Leave out days the shop was closed.
    - If there are no origins at all, return an empty table and an empty series.
    Tip: ``pd.Series(history.units.stack())`` gives a series indexed by (date, stock_code), so
    ``reindex(table.index)`` looks up the answers.
    """
    raise NotImplementedError("TODO 3: training_examples")


def gradient_boosting(history: History, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Learn from the history, then predict ``days``. A ``Model``, like the ones in models.py.

    TODO 4
    - Make training examples for a horizon of ``len(days)``.
    - With fewer than 100 examples there is too little to learn: return ``moving_average``.
    - Otherwise fit ``new_model()`` and predict from ``features(history, days)``.
    - Return the usual shape: one row per day, one column per product, in the order of
      history.units. The predictions come out as one long list, in the order of the features' rows.
    """
    raise NotImplementedError("TODO 4: gradient_boosting")
