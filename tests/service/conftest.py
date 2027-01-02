"""Six made-up products with 200 days of sales, shared by the tests in this folder."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from supply_chain.datasets.demand import save_demand
from supply_chain.service import Planner, load_planner

# code, average daily sales, price
PRODUCTS = [
    ("A1", 20, 2.0),
    ("B2", 8, 5.0),
    ("C3", 3, 1.0),
    ("D4", 12, 3.0),
    ("E5", 6, 8.0),
    ("F6", 15, 1.5),
]


@pytest.fixture(scope="session")
def demand_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    rng = np.random.default_rng(1)
    dates = pd.date_range("2011-01-01", periods=200)
    tables = [
        pd.DataFrame(
            {
                "stock_code": code,
                "date": dates,
                "units": np.where(dates.day_of_week == 5, 0, rng.poisson(mean, 200)),
                "is_trading_day": dates.day_of_week != 5,
                "price": price,
                "last_price": price,
            }
        )
        for code, mean, price in PRODUCTS
    ]
    path = tmp_path_factory.mktemp("service") / "demand.parquet"
    save_demand(pd.concat(tables, ignore_index=True), path)
    return path


@pytest.fixture(scope="session")
def planner(demand_path: Path) -> Planner:
    return load_planner(demand_path)
