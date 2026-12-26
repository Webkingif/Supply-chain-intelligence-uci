"""Stage 1: turn the source file into one clean, validated table.

    read_source_parts -> canonicalise_part (once per sheet) -> drop_overlaps

``load_transactions`` joins these together and is already written. Fill in the three functions
marked TODO, in order. Each one has its own tests: ``pytest -k read``, ``pytest -k canonicalise``
and ``pytest -k overlap``.

This stage checks structure only. Returns, cancellations and odd stock codes all stay in;
deciding what counts as demand is step 2's job.
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class IngestionResult:
    """The clean table, plus how many repeated rows were removed."""

    frame: pd.DataFrame
    overlap_rows_dropped: int


def read_source_parts(path: Path) -> dict[str, pd.DataFrame]:
    """Read the file as-is. Returns ``{sheet name: table}``; a CSV is one part named by its stem.

    TODO 1
    - Raise ``DataFileError`` if the file is missing or its suffix is not in SUPPORTED_SUFFIXES.
    - Read TEXT_SOURCE_COLUMNS as ``str``. For Excel, ``sheet_name=None`` reads every sheet.
    """
    raise NotImplementedError("TODO 1: read_source_parts")


def canonicalise_part(name: str, raw: pd.DataFrame) -> pd.DataFrame:
    """Check one part and return it with VALUE_COLUMNS names, order and types.

    Types: quantity int64, unit_price float64, invoice_ts datetime, customer_id Int64 (the
    capital I allows missing values), the rest text.

    TODO 2
    - Raise ``DataContractError`` naming any missing source column.
    - Convert with ``errors="coerce"``: bad values become missing instead of crashing.
    - Raise ``DataContractError`` naming any REQUIRED_COLUMNS that then have missing values.
    - Do not modify ``raw``.
    """
    raise NotImplementedError("TODO 2: canonicalise_part")


def drop_overlaps(parts: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, int]:
    """Join parts into one table sorted by invoice_ts, counting repeated rows only once.

    In the real file both sheets contain 1-9 December 2010, so simply joining them would double
    those days' sales. Returns ``(table, number of rows dropped)``.

    TODO 3
    - Order the parts by their first invoice_ts.
    - Where a part overlaps the time range already covered, compare both sides in that range.
      Same rows (in any order): keep the earlier copy. Different rows: raise
      ``DataContractError``, because there is no safe way to pick one.
    - Do not use ``drop_duplicates``: repeats *within* one sheet must stay.
    """
    raise NotImplementedError("TODO 3: drop_overlaps")


def load_transactions(path: Path) -> IngestionResult:
    """Read, validate and join a source file. This is what later stages call."""
    parts = read_source_parts(path)
    clean = {name: canonicalise_part(name, raw) for name, raw in parts.items()}
    frame, dropped = drop_overlaps(clean)
    return IngestionResult(frame=frame, overlap_rows_dropped=dropped)
