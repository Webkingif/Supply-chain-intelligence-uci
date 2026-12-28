"""Tests for step 1, ingestion.py."""

from pathlib import Path

import pandas as pd
import pytest

from supply_chain.core.exceptions import DataContractError, DataFileError
from supply_chain.data.contracts import SOURCE_COLUMN_MAP, VALUE_COLUMNS
from supply_chain.data.ingestion import (
    canonicalise_part,
    drop_overlaps,
    load_transactions,
    read_source_parts,
)

SAMPLE = Path(__file__).parents[1] / "fixtures" / "sample.csv"


def raw_part() -> pd.DataFrame:
    """Two valid source rows; the second has no description or customer."""
    rows = [
        ["100001", "10001", "MUG", 6, "2010-01-04 09:15:00", 2.5, 90001, "France"],
        ["100002", "10002A", None, 3, "2010-01-05 10:00:00", 1.25, None, "France"],
    ]
    return pd.DataFrame(rows, columns=list(SOURCE_COLUMN_MAP))


def clean_part(*days_and_quantities: tuple[str, int]) -> pd.DataFrame:
    """A small table shaped like canonicalise_part's output."""
    n = len(days_and_quantities)
    return pd.DataFrame(
        {
            "invoice": ["100001"] * n,
            "stock_code": ["10001"] * n,
            "description": ["MUG"] * n,
            "quantity": [q for _, q in days_and_quantities],
            "invoice_ts": pd.to_datetime([d for d, _ in days_and_quantities]),
            "unit_price": [2.5] * n,
            "customer_id": pd.array([90001] * n, dtype="Int64"),
            "country": ["France"] * n,
        }
    )


# --- read_source_parts


def test_read_csv_is_one_part_with_text_codes() -> None:
    parts = read_source_parts(SAMPLE)
    assert list(parts) == ["sample"]
    assert len(parts["sample"]) == 9
    assert parts["sample"]["Invoice"].iloc[0] == "100001"


def test_read_excel_returns_every_sheet_with_text_codes(tmp_path: Path) -> None:
    path = tmp_path / "two_sheets.xlsx"
    numeric_codes = raw_part().assign(StockCode=10001)
    with pd.ExcelWriter(path) as writer:
        numeric_codes.to_excel(writer, sheet_name="A", index=False)
        numeric_codes.to_excel(writer, sheet_name="B", index=False)
    parts = read_source_parts(path)
    assert list(parts) == ["A", "B"]
    assert parts["A"]["StockCode"].iloc[0] == "10001"


def test_read_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DataFileError):
        read_source_parts(tmp_path / "nope.csv")


def test_read_rejects_unsupported_type(tmp_path: Path) -> None:
    path = tmp_path / "data.txt"
    path.write_text("hello")
    with pytest.raises(DataFileError):
        read_source_parts(path)


# --- canonicalise_part


def test_canonicalise_names_and_types() -> None:
    raw = raw_part()
    before = raw.copy()
    out = canonicalise_part("p", raw)
    assert tuple(out.columns) == VALUE_COLUMNS
    assert out["quantity"].dtype == "int64"
    assert out["unit_price"].dtype == "float64"
    assert out["customer_id"].dtype == "Int64"
    assert pd.api.types.is_datetime64_any_dtype(out["invoice_ts"])
    assert out["description"].isna().tolist() == [False, True]
    pd.testing.assert_frame_equal(raw, before)


def test_canonicalise_reports_missing_column() -> None:
    with pytest.raises(DataContractError, match="Price"):
        canonicalise_part("p", raw_part().drop(columns="Price"))


@pytest.mark.parametrize(
    ("source_column", "bad_value", "reported"),
    [
        ("Quantity", "six", "quantity"),
        ("Price", "free", "unit_price"),
        ("InvoiceDate", "someday", "invoice_ts"),
        ("StockCode", None, "stock_code"),
        ("StockCode", "  ", "stock_code"),
        ("Price", float("inf"), "unit_price"),
        ("Customer ID", "ABC", "customer"),
    ],
)
def test_canonicalise_reports_bad_value(
    source_column: str, bad_value: object, reported: str
) -> None:
    raw = raw_part().astype(object)
    raw.loc[0, source_column] = bad_value
    with pytest.raises(DataContractError, match=reported):
        canonicalise_part("p", raw)


def test_canonicalise_trims_spaces() -> None:
    raw = raw_part()
    raw["StockCode"] = [" 10001", "47503J "]
    assert canonicalise_part("p", raw)["stock_code"].tolist() == ["10001", "47503J"]


# --- drop_overlaps


def test_overlap_none_keeps_all_rows_in_time_order() -> None:
    later, earlier = clean_part(("2010-01-03", 3)), clean_part(("2010-01-01", 1))
    frame, dropped = drop_overlaps({"later": later, "earlier": earlier})
    assert dropped == 0
    assert frame["quantity"].tolist() == [1, 3]


def test_overlap_identical_rows_are_counted_once() -> None:
    first = clean_part(("2010-01-01", 1), ("2010-01-02", 2), ("2010-01-02", 5))
    second = clean_part(("2010-01-02", 5), ("2010-01-02", 2), ("2010-01-03", 3))
    frame, dropped = drop_overlaps({"first": first, "second": second})
    assert dropped == 2
    assert sorted(frame["quantity"]) == [1, 2, 3, 5]


def test_overlap_with_different_rows_is_an_error() -> None:
    first = clean_part(("2010-01-01", 1), ("2010-01-02", 2))
    second = clean_part(("2010-01-02", 99), ("2010-01-03", 3))
    with pytest.raises(DataContractError):
        drop_overlaps({"first": first, "second": second})


def test_overlap_keeps_repeats_inside_one_part() -> None:
    frame, dropped = drop_overlaps({"p": clean_part(("2010-01-01", 1), ("2010-01-01", 1))})
    assert dropped == 0
    assert len(frame) == 2


# --- everything together


def test_load_sample_end_to_end() -> None:
    result = load_transactions(SAMPLE)
    assert len(result.frame) == 9
    assert result.overlap_rows_dropped == 0
    assert result.frame["quantity"].min() == -2  # the return is still there
