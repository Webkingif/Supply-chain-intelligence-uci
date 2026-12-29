"""Stage 3b: test the models on the past.

Pretend it is some past date, forecast the next 28 days, compare with what really happened, then
repeat from other dates. This is called a backtest.

``run_backtest`` and ``score`` are already written. Fill in the three functions marked TODO:
``pytest -k wape``, ``pytest -k cutoffs`` and ``pytest -k top_products``.
"""

from collections.abc import Mapping

import pandas as pd

from supply_chain.forecasting.models import Model, forecast


def wape(actual: pd.Series, predicted: pd.Series) -> float:
    """Weighted absolute percentage error: total size of the misses / total actual units.

    0 is perfect; 1 means the misses add up to as much as everything that was sold.

    TODO 5
    - Ignore the direction of a miss: 3 too many and 3 too few are both a miss of 3.
    - Return ``float("nan")`` if nothing was sold, since there is nothing to divide by.
    """
    raise NotImplementedError("TODO 5: wape")


def rolling_cutoffs(
    last_day: pd.Timestamp, horizon: int = 28, count: int = 6, step: int = 28
) -> list[pd.Timestamp]:
    """The past dates to forecast from, oldest first.

    TODO 6
    - The newest cutoff is ``horizon`` days before last_day, so all its forecasts can be checked.
    - The others go back from there, ``step`` days apart, ``count`` cutoffs in total.
    """
    raise NotImplementedError("TODO 6: rolling_cutoffs")


def top_products(demand: pd.DataFrame, count: int, until: pd.Timestamp) -> list[str]:
    """The ``count`` best-selling products by units, using sales up to and including ``until``.

    TODO 7
    - Best seller first; break ties by stock_code so the result is always the same.
    - ``until`` matters: choosing products by *later* sales would quietly pick the ones we
      already know did well, which is peeking at the future.
    """
    raise NotImplementedError("TODO 7: top_products")


def run_backtest(
    demand: pd.DataFrame,
    models: Mapping[str, Model],
    horizon: int = 28,
    count: int = 6,
    step: int = 28,
    products: int = 200,
) -> pd.DataFrame:
    """Forecast from every cutoff with every model, next to what really happened.

    Returns model, cutoff, date, stock_code, predicted, actual.
    """
    cutoffs = rolling_cutoffs(demand["date"].max(), horizon, count, step)
    chosen = demand[demand["stock_code"].isin(top_products(demand, products, until=cutoffs[0]))]
    actual = chosen[["stock_code", "date", "units"]].rename(columns={"units": "actual"})
    results = []
    for cutoff in cutoffs:
        for name, model in models.items():
            wide = forecast(chosen, model, cutoff, horizon)
            long = (
                wide.rename_axis(index="date", columns="stock_code")
                .reset_index()
                .melt(id_vars="date", var_name="stock_code", value_name="predicted")
            )
            results.append(long.assign(model=name, cutoff=cutoff))
    every = pd.concat(results, ignore_index=True)
    joined = every.merge(actual, on=["stock_code", "date"], validate="many_to_one")
    return joined[["model", "cutoff", "date", "stock_code", "predicted", "actual"]]


def score(results: pd.DataFrame) -> pd.DataFrame:
    """WAPE per model, best first.

    product_wape: every product and day judged on its own.
    total_wape: all products added up per day first, so misses can cancel out.
    """
    rows = []
    for name, group in results.groupby("model"):
        per_day = group.groupby(["cutoff", "date"])[["predicted", "actual"]].sum()
        rows.append(
            {
                "model": name,
                "product_wape": wape(group["actual"], group["predicted"]),
                "total_wape": wape(per_day["actual"], per_day["predicted"]),
            }
        )
    return pd.DataFrame(rows).sort_values("product_wape", ignore_index=True)
