"""Stage 7b: the API. Start it with ``python -m supply_chain.api.cli``.

Each function below answers one web address. FastAPI reads the type hints to check what people
send, and replies with a clear error (code 422) when it is wrong, so no ``if`` is needed for that.

Two addresses are finished examples. Fill in the two marked TODO: ``pytest -k api_forecast`` and
``pytest -k api_plan``. Do service.py first. Keep these functions short: call the service, then
return the answer in the promised shape.
"""

import datetime as dt
from typing import Annotated

from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from supply_chain.core.exceptions import NoPlanError, UnknownProductError
from supply_chain.service import ModelName, Planner


class ForecastDay(BaseModel):
    date: dt.date
    units: float


class PlanRequest(BaseModel):
    """What to plan with. Anything left out comes from the scenario."""

    budget: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    storage_capacity: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class OrderLine(BaseModel):
    stock_code: str
    units: int
    cost: float
    may_run_out: bool


class PlanResponse(BaseModel):
    budget: float
    storage_capacity: float
    spend: float
    plan_cost: float
    fill_rate: float
    orders: list[OrderLine]
    note: str = "Stock, delivery times and costs are invented. Demand met is simulated."


def create_app(planner: Planner) -> FastAPI:
    """Build the API around a loaded planner."""
    app = FastAPI(title="Supply chain intelligence")

    @app.exception_handler(UnknownProductError)
    def unknown_product(request: Request, exc: UnknownProductError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=404)

    @app.exception_handler(NoPlanError)
    def no_plan(request: Request, exc: NoPlanError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.get("/health")
    def health() -> dict[str, str]:
        """Is the API running, and how recent is its data?"""
        return {"status": "ok", "data_until": str(planner.demand["date"].max().date())}

    @app.get("/products")
    def products() -> list[str]:
        """The product codes we can forecast and plan for."""
        return [product.stock_code for product in planner.products]

    @app.get("/products/{stock_code}/forecast")
    def forecast(
        stock_code: str,
        model: ModelName = "moving_average",
        days: Annotated[int, Query(ge=1, le=56)] = 28,
    ) -> list[ForecastDay]:
        """Expected sales per day.

        TODO 3. Call ``product_forecast`` and return one ``ForecastDay`` per row. An unknown
        product needs no extra code: ``unknown_product`` above turns the error into a 404 reply.
        """
        raise NotImplementedError("TODO 3: forecast")

    @app.post("/plans")
    def plan(request: PlanRequest) -> PlanResponse:
        """The best orders for a budget and storage capacity.

        TODO 4
        - Where the request leaves out the budget or storage capacity, use the one in
          ``planner.scenario``. Careful: a budget of 0 was *not* left out.
        - Call ``order_plan`` and return a ``PlanResponse`` with the limits you used, the results,
          and one ``OrderLine`` per row of the orders table. Leave out ``note``; it fills itself.
        """
        raise NotImplementedError("TODO 4: plan")

    return app
