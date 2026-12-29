"""Stage 2: turn invoice lines into a table with one row per product per day.

    keep_sales_lines -> sum_by_day -> fill_missing_days -> add_day_details

``build_demand_table`` joins these together.

Golden rule: a row for day D may only use information from day D or earlier. Forecasts are tested
by hiding the future, so a table that leaks later data would make every later result look too good.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pandas as pd

from supply_chain.core.exceptions import DataFileError

#: Real products are five digits plus optional letters. POST, M, BANK CHARGES etc. are not.
PRODUCT_CODE_PATTERN: Final = r"\d{5}[A-Za-z]*"

#: Bigger single lines are treated as mistakes (the real file has a few of 70,000+ units).
MAX_LINE_QUANTITY: Final = 10_000

#: Columns of the finished table, in order.
DEMAND_COLUMNS: Final = (
    "stock_code",
    "date",
    "units",
    "revenue",
    "price",
    "last_price",
    "is_trading_day",
)


@dataclass(frozen=True)
class DemandResult:
    """The demand table, plus how many invoice lines each rule removed."""

    demand: pd.DataFrame
    excluded: dict[str, int]


def keep_sales_lines(
    lines: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Keep only real product sales. Returns (kept lines, lines removed per rule)."""

    # Work on a copy so the original DataFrame is not modified.
    result = lines.copy()

    # Convert stock codes to uppercase first.
    result["stock_code"] = result["stock_code"].astype("string").str.upper()

    # Store the number of removed rows for each rule.
    excluded = {
        "cancelled": 0,
        "bad_quantity": 0,
        "bad_price": 0,
        "not_a_product": 0,
        "too_large": 0,
        "duplicate": 0,
    }

    # Apply each rule in order.
    # A row removed by an earlier rule cannot be counted again.

    # Rule 1: Cancelled invoices and adjustments.
    cancelled = result["invoice"].astype("string").str.match(r"^[A-Za-z]", na=False)
    excluded["cancelled"] = int(cancelled.sum())
    result = result.loc[~cancelled].copy()

    # Rule 2: Remove zero or negative quantities.
    bad_quantity = result["quantity"] <= 0
    excluded["bad_quantity"] = int(bad_quantity.sum())
    result = result.loc[~bad_quantity].copy()

    # Rule 3: Remove zero or negative prices.
    bad_price = result["unit_price"] <= 0
    excluded["bad_price"] = int(bad_price.sum())
    result = result.loc[~bad_price].copy()

    # Rule 4: Remove stock codes that are not real product codes.
    valid_product = result["stock_code"].str.fullmatch(
        PRODUCT_CODE_PATTERN,
        na=False,
    )
    not_a_product = ~valid_product
    excluded["not_a_product"] = int(not_a_product.sum())
    result = result.loc[~not_a_product].copy()

    # Rule 5: Remove unusually large individual quantities.
    too_large = result["quantity"] > MAX_LINE_QUANTITY
    excluded["too_large"] = int(too_large.sum())
    result = result.loc[~too_large].copy()

    # Rule 6: Remove exact duplicate rows, keeping the first occurrence.
    duplicate = result.duplicated(keep="first")
    excluded["duplicate"] = int(duplicate.sum())
    result = result.loc[~duplicate].copy()

    return result, excluded


def sum_by_day(sales: pd.DataFrame) -> pd.DataFrame:
    """Add up each product's sales per day."""

    # Create a working copy.
    result = sales.copy()

    # Remove the time component from invoice_ts.
    result["date"] = result["invoice_ts"].dt.normalize()

    # Calculate revenue for each invoice line.
    result["revenue"] = result["quantity"] * result["unit_price"]

    # Group by product and date.
    daily = result.groupby(
        ["stock_code", "date"],
        as_index=False,
        sort=True,
    ).agg(
        units=("quantity", "sum"),
        revenue=("revenue", "sum"),
    )

    # Ensure the required data types.
    daily["units"] = daily["units"].astype("int64")
    daily["revenue"] = daily["revenue"].astype("float64")

    # Sort by product, then date.
    daily = daily.sort_values(
        ["stock_code", "date"],
        kind="stable",
    ).reset_index(drop=True)

    return daily


def fill_missing_days(
    daily: pd.DataFrame,
    last_day: pd.Timestamp,
) -> pd.DataFrame:
    """Add zero-sales rows for missing days, from each product's first sale."""

    # Handle an empty input.
    if daily.empty:
        result = daily.copy()
        result["units"] = result["units"].astype("int64")
        result["revenue"] = result["revenue"].astype("float64")
        return result

    # Store one completed date range for each product.
    product_ranges = []

    # Process each product independently.
    for stock_code, group in daily.groupby("stock_code", sort=True):
        # Find the first day this product was sold.
        first_day = group["date"].min()

        # Generate every calendar day from its first sale to last_day.
        dates = pd.date_range(
            start=first_day,
            end=last_day,
            freq="D",
        )

        product_ranges.append(
            pd.DataFrame(
                {
                    "stock_code": stock_code,
                    "date": dates,
                }
            )
        )

    # Combine all product date ranges in one operation.
    calendar = pd.concat(
        product_ranges,
        ignore_index=True,
    )

    calendar["stock_code"] = calendar["stock_code"].astype(daily["stock_code"].dtype)

    # Attach the actual sales data to the complete calendar.
    result = calendar.merge(
        daily,
        on=["stock_code", "date"],
        how="left",
    )

    # Days without sales receive zero units and zero revenue.
    result["units"] = result["units"].fillna(0).astype("int64")
    result["revenue"] = result["revenue"].fillna(0.0).astype("float64")

    # Sort the completed table.
    result = result.sort_values(
        ["stock_code", "date"],
        kind="stable",
    ).reset_index(drop=True)

    return result


def add_day_details(
    filled: pd.DataFrame,
    trading_days: pd.Series,
) -> pd.DataFrame:
    """Add price, last_price and is_trading_day."""

    # Work on a copy.
    result = filled.copy()

    # Ensure chronological order within each product.
    result = result.sort_values(
        ["stock_code", "date"],
        kind="stable",
    ).reset_index(drop=True)

    # Calculate average selling price only on days with sales.
    result["price"] = result["revenue"].div(result["units"].where(result["units"] > 0))

    # Find the most recent observed price for each product.
    # Forward filling must happen separately for each product.
    result["last_price"] = result.groupby("stock_code", sort=False)["price"].ffill()

    # Normalise trading dates to remove any time component.
    open_dates = pd.DatetimeIndex(pd.to_datetime(trading_days).dt.normalize().drop_duplicates())

    # Determine whether the shop was open on each date.
    result["is_trading_day"] = result["date"].isin(open_dates)

    # Return columns in the exact required order.
    result = result.loc[:, list(DEMAND_COLUMNS)]

    return result


def build_demand_table(transactions: pd.DataFrame) -> DemandResult:
    """Build the demand table from stage 1's output. This is what later stages call."""
    # Taken from *all* lines: a day with only returns still means the shop was open.
    days = transactions["invoice_ts"].dt.normalize()
    sales, excluded = keep_sales_lines(transactions)
    filled = fill_missing_days(sum_by_day(sales), last_day=days.max())
    demand = add_day_details(filled, trading_days=days.drop_duplicates())
    return DemandResult(demand=demand, excluded=excluded)


def save_demand(demand: pd.DataFrame, path: Path) -> None:
    """Save the table as parquet, which is small, fast and remembers column types."""
    path.parent.mkdir(parents=True, exist_ok=True)
    demand.to_parquet(path, index=False)


def load_demand(path: Path) -> pd.DataFrame:
    """Load a table written by ``save_demand``."""
    if not path.is_file():
        raise DataFileError(f"No demand table at {path}. Run supply_chain.datasets.cli first.")
    return pd.read_parquet(path)
