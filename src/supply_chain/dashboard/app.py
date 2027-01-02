"""Stage 7b: the dashboard. Start it with ``streamlit run src/supply_chain/dashboard/app.py``.

Streamlit runs this whole file again every time someone moves a slider. ``st.cache_resource``
keeps the loaded data between runs, so only the changed answer is worked out again.

``show_forecast`` is a finished example. Fill in ``show_plan``: ``pytest -k dashboard``. Do
service.py first.
"""

import os
from pathlib import Path
from typing import get_args

import pandas as pd
import streamlit as st

from supply_chain.core.exceptions import SupplyChainError
from supply_chain.service import (
    DEFAULT_DEMAND,
    ModelName,
    Planner,
    load_planner,
    product_forecast,
)

BLUE, ORANGE = "#338ced", "#e76624"  # easy to tell apart, also when colour blind


@st.cache_resource(show_spinner="Loading the sales data...")
def cached_planner(path: str) -> Planner:
    return load_planner(Path(path))


def show_forecast(planner: Planner) -> None:
    """Recent sales of one product and what we expect next."""
    st.subheader("Forecast")
    left, middle, right = st.columns(3)
    code = left.selectbox("Product", planner.orders["stock_code"].tolist())
    model: ModelName = middle.selectbox("Model", get_args(ModelName))
    days = right.slider("Days ahead", min_value=7, max_value=56, value=28)

    expected = product_forecast(planner, code, model, days)
    sold = planner.demand[planner.demand["stock_code"] == code].tail(56)
    chart = pd.DataFrame(
        {
            "Sold": sold.set_index("date")["units"],
            "Forecast": expected.set_index("date")["units"],
        }
    )
    st.line_chart(chart, color=[BLUE, ORANGE], x_label="Date", y_label="Units per day")
    with st.expander("Forecast as a table"):
        st.dataframe(expected, hide_index=True)


def show_plan(planner: Planner) -> None:
    """Let people change the limits and see the best plan.

    TODO 5
    - ``st.subheader("Order plan")``.
    - Two ``st.slider``s, in this order: "Budget (GBP)" and "Storage capacity". Each goes from 0.0
      to three times the scenario's value and starts at the scenario's value.
    - Call ``order_plan``. If it raises ``NoPlanError``, show the message with ``st.error`` and
      return: with too little storage, no plan is possible.
    - Three ``st.metric``s: "Spend" like £30,187, "Demand met" like 65.5% and "Products ordered".
      ``st.columns(3)`` puts them side by side, as in ``show_forecast``.
    - The orders table, with ``st.dataframe(..., hide_index=True)``.
    """
    raise NotImplementedError("TODO 5: show_plan")


def main() -> None:
    st.set_page_config(page_title="Supply chain intelligence", layout="wide")
    st.title("Supply chain intelligence")
    st.info(
        "Sales are real. Stock, delivery times and costs are invented; demand met is simulated."
    )
    try:
        planner = cached_planner(os.environ.get("SUPPLY_CHAIN_DEMAND", str(DEFAULT_DEMAND)))
    except SupplyChainError as exc:
        st.error(str(exc))
        return
    show_forecast(planner)
    show_plan(planner)


main()
