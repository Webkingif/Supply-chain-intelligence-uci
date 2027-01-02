"""Step 7b checklist, part 3. Most fail until service.py and dashboard/app.py are done."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import supply_chain.dashboard
from supply_chain.service import Planner, order_plan

APP = Path(supply_chain.dashboard.__file__).with_name("app.py")


def open_page(monkeypatch: pytest.MonkeyPatch, path: Path) -> AppTest:
    """Run the dashboard without a browser, as if someone had just opened it."""
    monkeypatch.setenv("SUPPLY_CHAIN_DEMAND", str(path))
    return AppTest.from_file(str(APP), default_timeout=30).run()


def test_dashboard_says_what_to_do_when_there_is_no_data(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Already passes: this part is finished."""
    page = open_page(monkeypatch, tmp_path / "missing.parquet")
    assert not page.exception
    assert "Run supply_chain.datasets.cli first" in page.error[0].value


# --- TODO 5


def test_dashboard_shows_the_plan_for_the_scenario(
    monkeypatch: pytest.MonkeyPatch, demand_path: Path, planner: Planner
) -> None:
    page = open_page(monkeypatch, demand_path)
    assert not page.exception
    plan = order_plan(planner, planner.scenario.budget, planner.scenario.storage_capacity)
    shown = {metric.label: metric.value for metric in page.metric}
    assert shown == {
        "Spend": f"£{plan.spend:,.0f}",
        "Demand met": f"{plan.fill_rate:.1%}",
        "Products ordered": str(len(plan.orders)),
    }
    assert page.dataframe[-1].value["stock_code"].tolist() == plan.orders["stock_code"].tolist()


def test_dashboard_reacts_to_the_sliders(
    monkeypatch: pytest.MonkeyPatch, demand_path: Path
) -> None:
    page = open_page(monkeypatch, demand_path)
    assert not page.exception
    budget = next(slider for slider in page.slider if slider.label == "Budget (GBP)")
    budget.set_value(0.0).run()
    assert not page.exception
    assert {metric.label: metric.value for metric in page.metric}["Spend"] == "£0"


def test_dashboard_explains_when_nothing_fits(
    monkeypatch: pytest.MonkeyPatch, demand_path: Path
) -> None:
    page = open_page(monkeypatch, demand_path)
    assert not page.exception
    storage = next(slider for slider in page.slider if slider.label == "Storage capacity")
    storage.set_value(0.0).run()
    assert not page.exception
    assert "storage" in page.error[0].value
    assert len(page.metric) == 0
