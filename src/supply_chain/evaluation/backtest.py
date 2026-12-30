"""Stage 3b: test the models on the past.

Pretend it is some past date, forecast the next 28 days, compare with what really happened, then
repeat from other dates. This is called a backtest.

``run_backtest`` makes the forecasts and ``score`` compares the models.
"""

from collections.abc import Mapping

import pandas as pd

from supply_chain.forecasting.models import Model, forecast


def wape(actual: pd.Series, predicted: pd.Series) -> float:
    """Weighted absolute percentage error."""

    total_actual = actual.sum()

    if total_actual == 0:
        return float("nan")

    total_absolute_error = (actual - predicted).abs().sum()

    return float(total_absolute_error / total_actual)


def rolling_cutoffs(
    last_day: pd.Timestamp,
    horizon: int = 28,
    count: int = 6,
    step: int = 28,
) -> list[pd.Timestamp]:
    """The past dates to forecast from, oldest first."""

    newest_cutoff = last_day - pd.Timedelta(days=horizon)

    cutoffs = [newest_cutoff - pd.Timedelta(days=step * i) for i in range(count - 1, -1, -1)]

    return cutoffs


def top_products(
    demand: pd.DataFrame,
    count: int,
    until: pd.Timestamp,
) -> list[str]:
    """The count best-selling products using sales up to and including until."""

    # 1. Keep observations up to the specified date.
    historical = demand.loc[demand["date"] <= until]

    # 2. Calculate total units sold for each product.
    product_sales = historical.groupby("stock_code")["units"].sum().reset_index()

    # 3. Sort by sales descending, then stock code ascending.
    product_sales = product_sales.sort_values(
        ["units", "stock_code"],
        ascending=[False, True],
    )

    # 4. Return the requested number of product codes.
    return product_sales["stock_code"].head(count).tolist()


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
