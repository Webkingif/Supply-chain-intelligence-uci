"""Tests for step 2, demand.py."""

from pathlib import Path

import pandas as pd
import pytest

from supply_chain.core.exceptions import DataFileError
from supply_chain.data.contracts import VALUE_COLUMNS
from supply_chain.data.ingestion import load_transactions
from supply_chain.datasets.demand import (
    DEMAND_COLUMNS,
    add_day_details,
    build_demand_table,
    fill_missing_days,
    keep_sales_lines,
    load_demand,
    save_demand,
    sum_by_day,
)

SAMPLE = Path(__file__).parents[1] / "fixtures" / "sample.csv"


def line(
    code: str = "10001",
    quantity: int = 1,
    when: str = "2010-01-04 09:00",
    price: float = 2.0,
    invoice: str = "100001",
) -> tuple[object, ...]:
    """One invoice line, in VALUE_COLUMNS order."""
    return (invoice, code, "MUG", quantity, pd.Timestamp(when), price, 90001, "France")


def table(*lines: tuple[object, ...]) -> pd.DataFrame:
    frame = pd.DataFrame(lines, columns=list(VALUE_COLUMNS))
    text = {"invoice": "string", "stock_code": "string", "description": "string"}
    return frame.astype({**text, "country": "string", "customer_id": "Int64"})


def daily(*rows: tuple[str, str, int, float]) -> pd.DataFrame:
    """A small table shaped like sum_by_day's output."""
    frame = pd.DataFrame(rows, columns=["stock_code", "date", "units", "revenue"])
    return frame.assign(
        stock_code=frame["stock_code"].astype("string"), date=pd.to_datetime(frame["date"])
    )


def days(*dates: str) -> pd.Series:
    return pd.Series(pd.to_datetime(list(dates)))


# --- keep_sales_lines


def test_keep_counts_each_line_under_the_first_rule_that_catches_it() -> None:
    lines = table(
        line(quantity=5),
        line(invoice="C100002", quantity=-5),  # cancelled, not bad_quantity
        line(invoice="A100003"),
        line(quantity=-1),
        line(quantity=0),
        line(price=0.0),
        line(code="POST"),
        line(code="10001-X"),
        line(quantity=10_001),
        line(quantity=5),
    )
    kept, excluded = keep_sales_lines(lines)
    assert kept["quantity"].tolist() == [5]
    assert excluded == {
        "cancelled": 2,
        "bad_quantity": 2,
        "bad_price": 1,
        "not_a_product": 2,
        "too_large": 1,
        "duplicate": 1,
    }


def test_keep_upper_cases_codes_before_looking_for_duplicates() -> None:
    lines = table(line(code="10002a"), line(code="10002A"))
    before = lines.copy()
    kept, excluded = keep_sales_lines(lines)
    assert kept["stock_code"].tolist() == ["10002A"]
    assert excluded["duplicate"] == 1
    pd.testing.assert_frame_equal(lines, before)


def test_keep_allows_the_largest_quantity_and_similar_lines() -> None:
    kept, excluded = keep_sales_lines(table(line(quantity=10_000), line(quantity=9_999)))
    assert len(kept) == 2
    assert set(excluded.values()) == {0}


# --- sum_by_day


def test_sum_by_day_adds_units_and_revenue() -> None:
    sales = table(
        line("20002", 1, "2010-01-04 10:00", 3.0),
        line("10001", 4, "2010-01-05 08:00", 2.0),
        line("10001", 2, "2010-01-04 09:00", 2.0),
        line("10001", 3, "2010-01-04 23:59", 1.0),
    )
    out = sum_by_day(sales)
    assert list(out.columns) == ["stock_code", "date", "units", "revenue"]
    assert out["stock_code"].tolist() == ["10001", "10001", "20002"]
    assert out["date"].tolist() == days("2010-01-04", "2010-01-05", "2010-01-04").tolist()
    assert out["units"].tolist() == [5, 4, 1]
    assert out["revenue"].tolist() == [7.0, 8.0, 3.0]


# --- fill_missing_days


def test_fill_runs_from_each_products_own_first_sale_to_the_last_day() -> None:
    sold = daily(
        ("10001", "2010-01-01", 5, 10.0),
        ("10001", "2010-01-03", 2, 4.0),
        ("20002", "2010-01-03", 1, 3.0),
    )
    out = fill_missing_days(sold, pd.Timestamp("2010-01-04"))
    assert list(out.columns) == ["stock_code", "date", "units", "revenue"]
    assert out["stock_code"].tolist() == ["10001"] * 4 + ["20002"] * 2
    assert out["date"].dt.day.tolist() == [1, 2, 3, 4, 3, 4]
    assert out["units"].tolist() == [5, 0, 2, 0, 1, 0]
    assert out["revenue"].tolist() == [10.0, 0.0, 4.0, 0.0, 3.0, 0.0]
    assert out["stock_code"].dtype == sold["stock_code"].dtype
    assert out["units"].dtype == "int64"
    assert out["revenue"].dtype == "float64"


# --- add_day_details


def test_details_price_is_missing_without_sales_and_last_price_carries_forward() -> None:
    filled = daily(
        ("10001", "2010-01-01", 5, 10.0),
        ("10001", "2010-01-02", 0, 0.0),
        ("10001", "2010-01-03", 2, 6.0),
    )
    out = add_day_details(filled, days("2010-01-01", "2010-01-03"))
    assert tuple(out.columns) == DEMAND_COLUMNS
    assert out["price"].isna().tolist() == [False, True, False]
    assert out["last_price"].tolist() == [2.0, 2.0, 3.0]


def test_details_last_price_never_crosses_products() -> None:
    filled = daily(("10001", "2010-01-01", 1, 2.0), ("20002", "2010-01-01", 0, 0.0))
    out = add_day_details(filled, days("2010-01-01"))
    assert out["last_price"].isna().tolist() == [False, True]


def test_details_marks_closed_days() -> None:
    filled = daily(("10001", "2010-01-01", 1, 2.0), ("10001", "2010-01-02", 0, 0.0))
    out = add_day_details(filled, days("2010-01-01"))
    assert out["is_trading_day"].tolist() == [True, False]


# --- everything together


def test_build_sample_end_to_end() -> None:
    result = build_demand_table(load_transactions(SAMPLE).frame)
    demand = result.demand
    assert len(demand) == 14
    # 10002A sold 12 on two days; its third line of 12 is a duplicate and is not counted.
    totals = demand.groupby("stock_code")["units"].sum().to_dict()
    assert totals == {"10001": 9, "10002A": 24, "10003": 24}
    assert sum(result.excluded.values()) == 4
    closed = demand.loc[~demand["is_trading_day"], "date"].unique()
    assert list(closed) == [pd.Timestamp("2010-01-06")]


def test_build_does_not_use_the_future() -> None:
    """Rows up to a day must be identical whether or not later sales are known yet."""
    lines = load_transactions(SAMPLE).frame
    cutoff = pd.Timestamp("2010-01-05")
    known_then = build_demand_table(lines[lines["invoice_ts"] < "2010-01-06"]).demand
    everything = build_demand_table(lines).demand
    past = everything[everything["date"] <= cutoff].reset_index(drop=True)
    pd.testing.assert_frame_equal(past, known_then.reset_index(drop=True))


# --- saving and loading


def test_saved_table_loads_unchanged(tmp_path: Path) -> None:
    table_ = daily(("10001", "2010-01-01", 1, 2.0))
    save_demand(table_, tmp_path / "new_folder" / "demand.parquet")
    pd.testing.assert_frame_equal(load_demand(tmp_path / "new_folder" / "demand.parquet"), table_)


def test_loading_a_missing_table_is_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(DataFileError):
        load_demand(tmp_path / "nope.parquet")
