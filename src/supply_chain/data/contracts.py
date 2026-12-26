"""What the source file must look like. Only constants live here, no logic.

One row of the source is one line of one invoice.
"""

from typing import Final

#: Column name in the source file -> name used everywhere in this project.
SOURCE_COLUMN_MAP: Final[dict[str, str]] = {
    "Invoice": "invoice",
    "StockCode": "stock_code",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_ts",
    "Price": "unit_price",
    "Customer ID": "customer_id",
    "Country": "country",
}

#: Source columns to read as text, so that codes keep their exact form.
TEXT_SOURCE_COLUMNS: Final = ("Invoice", "StockCode", "Description", "Country")

#: The project's column names, in output order.
VALUE_COLUMNS: Final = tuple(SOURCE_COLUMN_MAP.values())

#: These may never be empty. Description and customer_id may be: the real data has gaps there.
REQUIRED_COLUMNS: Final = (
    "invoice",
    "stock_code",
    "quantity",
    "invoice_ts",
    "unit_price",
    "country",
)

SUPPORTED_SUFFIXES: Final = (".xlsx", ".csv")
