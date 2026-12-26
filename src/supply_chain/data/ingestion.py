"""Stage 1: turn the source file into one clean, validated table.

read_source_parts -> canonicalise_part (once per sheet) -> drop_overlaps

load_transactions joins these together.
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from supply_chain.core.exceptions import DataContractError, DataFileError
from supply_chain.data.contracts import (
    REQUIRED_COLUMNS,
    SOURCE_COLUMN_MAP,
    SUPPORTED_SUFFIXES,
    TEXT_SOURCE_COLUMNS,
    VALUE_COLUMNS,
)


@dataclass(frozen=True)
class IngestionResult:
    """The clean table, plus how many repeated rows were removed."""

    frame: pd.DataFrame
    overlap_rows_dropped: int


def read_source_parts(path: Path) -> dict[str, pd.DataFrame]:
    """Read the file as-is.

    Returns {sheet name: table}; a CSV is one part named by its stem.
    """
    if not path.exists():
        raise DataFileError(f"File does not exist: {path}")

    suffix = path.suffix.lower()

    if suffix not in SUPPORTED_SUFFIXES:
        raise DataFileError(
            f"Unsupported file type: {suffix}. Supported types are: {', '.join(SUPPORTED_SUFFIXES)}"
        )

    # Read identifiers and descriptive columns as text.
    text_dtypes = {column: str for column in TEXT_SOURCE_COLUMNS}

    try:
        if suffix == ".csv":
            frame = pd.read_csv(path, dtype=text_dtypes)
            return {path.stem: frame}

        # Excel: read every sheet.
        parts = pd.read_excel(
            path,
            sheet_name=None,
            dtype=text_dtypes,
        )

        return parts

    except (OSError, ValueError, ImportError) as exc:
        raise DataFileError(f"Could not read file {path}: {exc}") from exc


def canonicalise_part(name: str, raw: pd.DataFrame) -> pd.DataFrame:
    """Check one part and return it with VALUE_COLUMNS names, order and types."""

    # 1. Check that every expected source column exists.
    missing_columns = [column for column in SOURCE_COLUMN_MAP if column not in raw.columns]

    if missing_columns:
        raise DataContractError(
            f"Part '{name}' is missing source columns: {', '.join(missing_columns)}"
        )

    # 2. Work on a copy so the original DataFrame is not modified.
    frame = raw.copy()

    # 3. Rename source columns to the project's standard names.
    frame = frame.rename(columns=SOURCE_COLUMN_MAP)

    # 4. Keep only the expected columns and put them in the correct order.
    frame = frame.loc[:, list(VALUE_COLUMNS)]

    # 5. Convert text columns to pandas' string dtype.
    text_columns = [
        column
        for column in VALUE_COLUMNS
        if column
        not in (
            "quantity",
            "unit_price",
            "invoice_ts",
            "customer_id",
        )
    ]

    for column in text_columns:
        text = frame[column].astype("string").str.strip()
        frame[column] = text.mask(text == "")

    # 6. Convert quantity to numeric.
    quantity = pd.to_numeric(frame["quantity"], errors="coerce")

    # Quantities must be whole numbers.
    quantity = quantity.where(quantity.isna() | (quantity % 1 == 0))

    frame["quantity"] = quantity

    # 7. Convert unit price to numeric.
    frame["unit_price"] = pd.to_numeric(
        frame["unit_price"],
        errors="coerce",
    )

    frame["unit_price"] = frame["unit_price"].replace([float("inf"), float("-inf")], float("nan"))

    # 8. Convert invoice date to datetime.
    frame["invoice_ts"] = pd.to_datetime(
        frame["invoice_ts"],
        errors="coerce",
    )

    # 9. Convert customer ID to a nullable integer.
    customer_id = pd.to_numeric(
        frame["customer_id"],
        errors="coerce",
    )

    customer_id = customer_id.where(customer_id.isna() | (customer_id % 1 == 0))

    bad_customer = frame["customer_id"].notna() & customer_id.isna()
    if bad_customer.any():
        raise DataContractError(f"Part '{name}' has {bad_customer.sum()} invalid customer IDs")

    frame["customer_id"] = customer_id.astype("Int64")

    # 10. Check required columns for missing values.
    missing_values = [column for column in REQUIRED_COLUMNS if frame[column].isna().any()]

    if missing_values:
        raise DataContractError(
            f"Part '{name}' contains missing or invalid values in: {', '.join(missing_values)}"
        )

    # 11. Apply the final required data types.
    frame["quantity"] = frame["quantity"].astype("int64")
    frame["unit_price"] = frame["unit_price"].astype("float64")

    return frame


def drop_overlaps(
    parts: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, int]:
    """Join parts into one table sorted by invoice_ts.

    Identical rows in overlapping time ranges are kept only once.
    Conflicting rows in overlapping ranges raise DataContractError.

    Repeated rows within an individual part are preserved.
    """

    if not parts:
        return pd.DataFrame(columns=VALUE_COLUMNS), 0

    # 1. Order parts by their earliest invoice timestamp.
    ordered_parts = sorted(
        parts.items(),
        key=lambda item: item[1]["invoice_ts"].min(),
    )

    accepted_parts: list[pd.DataFrame] = []
    dropped_count = 0

    # The combined table of parts already accepted.
    covered: pd.DataFrame | None = None

    for name, part in ordered_parts:
        # Handle an empty part.
        if part.empty:
            accepted_parts.append(part)
            continue

        # The first non-empty part becomes the initial accepted table.
        if covered is None:
            covered = part.copy()
            accepted_parts.append(part)
            continue

        # 2. Determine the time ranges.
        covered_start = covered["invoice_ts"].min()
        covered_end = covered["invoice_ts"].max()

        part_start = part["invoice_ts"].min()
        part_end = part["invoice_ts"].max()

        # 3. Check whether the time ranges overlap.
        overlap_start = max(covered_start, part_start)
        overlap_end = min(covered_end, part_end)

        has_overlap = overlap_start <= overlap_end

        if not has_overlap:
            accepted_parts.append(part)
            covered = pd.concat(
                [covered, part],
                ignore_index=True,
            )
            continue

        # 4. Extract rows within the overlapping time range.
        covered_overlap = covered.loc[covered["invoice_ts"].between(overlap_start, overlap_end)]

        part_overlap = part.loc[part["invoice_ts"].between(overlap_start, overlap_end)]

        # 5. Compare the rows as multisets.
        # This checks both row values and the number of occurrences.
        covered_counts = covered_overlap.value_counts(dropna=False, sort=False).sort_index()

        part_counts = part_overlap.value_counts(dropna=False, sort=False).sort_index()

        if not covered_counts.equals(part_counts):
            raise DataContractError(
                f"Part '{name}' contains different rows in an overlapping "
                f"time range ({overlap_start} to {overlap_end}). "
                "Cannot safely combine these parts."
            )

        # 6. The overlapping rows are identical.
        # Keep the earlier copy and count the later copy as dropped.
        dropped_count += len(part_overlap)

        # 7. Keep only rows outside the overlapping time range.
        outside_overlap = part.loc[~part["invoice_ts"].between(overlap_start, overlap_end)]

        if not outside_overlap.empty:
            accepted_parts.append(outside_overlap)

            covered = pd.concat(
                [covered, outside_overlap],
                ignore_index=True,
            )

    # 8. Combine everything and sort chronologically.
    if accepted_parts:
        result = pd.concat(
            accepted_parts,
            ignore_index=True,
        )
    else:
        result = pd.DataFrame(columns=VALUE_COLUMNS)

    result = result.sort_values(
        "invoice_ts",
        kind="stable",
    ).reset_index(drop=True)

    return result, dropped_count


def load_transactions(path: Path) -> IngestionResult:
    """Read, validate and join a source file. This is what later stages call."""

    parts = read_source_parts(path)

    clean = {name: canonicalise_part(name, raw) for name, raw in parts.items()}

    frame, dropped = drop_overlaps(clean)

    return IngestionResult(
        frame=frame,
        overlap_rows_dropped=dropped,
    )
