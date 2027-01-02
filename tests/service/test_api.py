"""Step 7b checklist, part 2. Most fail until the TODOs in api/app.py are done."""

import pytest
from fastapi.testclient import TestClient

from supply_chain.api.app import create_app
from supply_chain.service import Planner, order_plan, product_forecast


@pytest.fixture(scope="module")
def client(planner: Planner) -> TestClient:
    return TestClient(create_app(planner))


# --- finished examples


def test_api_reports_health_and_products(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok", "data_until": "2011-07-19"}
    assert client.get("/products").json() == ["A1", "B2", "C3", "D4", "E5", "F6"]


@pytest.mark.parametrize("question", ["days=0", "days=57", "days=soon", "model=magic"])
def test_api_rejects_bad_questions(client: TestClient, question: str) -> None:
    assert client.get(f"/products/A1/forecast?{question}").status_code == 422


def test_api_rejects_a_negative_budget(client: TestClient) -> None:
    assert client.post("/plans", json={"budget": -1}).status_code == 422


# --- TODO 3


def test_api_forecast_gives_one_entry_per_day(client: TestClient, planner: Planner) -> None:
    reply = client.get("/products/B2/forecast?model=naive&days=3")
    assert reply.status_code == 200
    expected = product_forecast(planner, "B2", "naive", 3)["units"].tolist()
    assert [day["units"] for day in reply.json()] == expected
    assert [day["date"] for day in reply.json()] == ["2011-07-20", "2011-07-21", "2011-07-22"]


def test_api_forecast_of_an_unknown_product_is_not_found(client: TestClient) -> None:
    reply = client.get("/products/NOPE/forecast")
    assert reply.status_code == 404
    assert "NOPE" in reply.json()["detail"]


# --- TODO 4


def test_api_plan_uses_the_scenario_when_nothing_is_given(
    client: TestClient, planner: Planner
) -> None:
    reply = client.post("/plans", json={})
    assert reply.status_code == 200
    out = reply.json()
    scenario = planner.scenario
    expected = order_plan(planner, scenario.budget, scenario.storage_capacity)
    assert out["budget"] == pytest.approx(scenario.budget)
    assert out["storage_capacity"] == pytest.approx(scenario.storage_capacity)
    assert out["spend"] == pytest.approx(expected.spend)
    assert out["plan_cost"] == pytest.approx(expected.plan_cost)
    assert out["fill_rate"] == pytest.approx(expected.fill_rate)
    assert out["orders"] == expected.orders.to_dict(orient="records")
    assert "invented" in out["note"]


def test_api_plan_takes_a_budget_of_zero_seriously(client: TestClient) -> None:
    out = client.post("/plans", json={"budget": 0}).json()
    assert out["budget"] == 0
    assert out["orders"] == []


def test_api_plan_explains_when_nothing_fits(client: TestClient) -> None:
    reply = client.post("/plans", json={"storage_capacity": 0})
    assert reply.status_code == 409
    assert "storage" in reply.json()["detail"]
