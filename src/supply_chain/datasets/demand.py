"""Stage 2: turn invoice lines into a table with one row per product per day.

    keep_sales_lines -> sum_by_day -> fill_missing_days -> add_day_details

``build_demand_table`` joins these together and is already written. Fill in the four functions
marked TODO, in order. Each has its own tests: ``pytest -k keep``, ``pytest -k sum_by``,
``pytest -k fill`` and ``pytest -k details``.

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


def keep_sales_lines(lines: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Keep only real product sales. Returns ``(kept lines, lines removed per rule)``.

    TODO 1
    - Upper-case stock_code first: "85123a" and "85123A" are the same product.
    - Then remove lines in this order, counting each rule under the name given. A line is counted
      once, by the first rule that catches it.
        "cancelled"       invoice starts with a letter (C = cancelled, A = adjustment)
        "bad_quantity"    quantity is 0 or less
        "bad_price"       unit_price is 0 or less
        "not_a_product"   the whole stock_code does not match PRODUCT_CODE_PATTERN
        "too_large"       quantity is above MAX_LINE_QUANTITY
        "duplicate"       every column repeats an earlier line (keep the first)
    - Include all six names even when the count is 0. Do not modify ``lines``.
    """
    raise NotImplementedError("TODO 1: keep_sales_lines")


def sum_by_day(sales: pd.DataFrame) -> pd.DataFrame:
    """Add up each product's sales per day.

    Returns stock_code, date, units, revenue; one row per product per day *with sales*, sorted by
    stock_code then date.

    TODO 2
    - date is invoice_ts without the time of day (still a datetime: see ``dt.normalize``).
    - units is the sum of quantity; revenue is the sum of quantity * unit_price.
    """
    raise NotImplementedError("TODO 2: sum_by_day")


def fill_missing_days(daily: pd.DataFrame, last_day: pd.Timestamp) -> pd.DataFrame:
    """Add a row with 0 units and 0 revenue for every day a product did not sell.

    Same columns, types (units int64, revenue float64) and sorting as ``daily``.

    TODO 3
    - Each product runs from its *own* first sale to ``last_day``. Days before its first sale are
      left out: it may not have been on sale yet, so they do not mean "nobody wanted it".
    - The real result has 2.9 million rows. One ``pd.date_range`` per product, joined with a
      single ``pd.concat``, is fast enough. Adding rows one at a time is not.
    """
    raise NotImplementedError("TODO 3: fill_missing_days")


def add_day_details(filled: pd.DataFrame, trading_days: pd.Series) -> pd.DataFrame:
    """Add price, last_price and is_trading_day. Returns DEMAND_COLUMNS, in order.

    ``trading_days`` holds the dates the shop was open.

    TODO 4
    - price is revenue / units on days with sales, otherwise missing.
    - last_price is the most recent price up to and including that day. Fill forwards only, and
      never from one product into the next.
    - is_trading_day is True when the date is in ``trading_days``. It tells "open but sold
      nothing" (real zero demand) apart from "closed".
    """
    raise NotImplementedError("TODO 4: add_day_details")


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
