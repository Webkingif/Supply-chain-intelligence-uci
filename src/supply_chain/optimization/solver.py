"""Stage 5b: let a solver find the cheapest plan that respects every limit.

We do not write the search ourselves. We describe the problem to OR-Tools in three parts and it
finds the answer:

    variables    what it may decide        (add_product)
    constraints  what it must respect      (add_product, add_limits)
    objective    what it should minimise   (set_goal)

``optimize`` ties these together.

Two things to know about OR-Tools:
- ``solver.Add(x + 2 * y <= 10)`` does not check anything now. It records a rule for later.
- Variables cannot be used in ``if``, ``max`` or ``round``: they have no value yet. That is why
  "only pay the fee if we order" needs its own yes/no variable.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ortools.linear_solver import pywraplp

from supply_chain.core.exceptions import NoPlanError
from supply_chain.optimization.plan import Product, broken_limits


@dataclass(frozen=True)
class Choice:
    """The solver's decisions for one product."""

    units: Any  # units ordered: pack_size * a whole number of packs
    ordered: Any  # 1 if we order this product, 0 if not
    short: Any  # units of the gap left uncovered


def add_product(solver: Any, product: Product) -> Choice:
    """Create one product's variables and the rules that link them."""

    packs = solver.IntVar(
        0,
        product.full_order // product.pack_size,
        f"packs_{product.stock_code}",
    )

    ordered = solver.BoolVar(f"ordered_{product.stock_code}")

    short = solver.NumVar(
        0,
        product.gap,
        f"short_{product.stock_code}",
    )

    units = product.pack_size * packs

    solver.Add(units <= product.full_order * ordered)

    solver.Add(units >= product.moq * ordered)

    solver.Add(short >= product.gap - units)

    return Choice(
        units=units,
        ordered=ordered,
        short=short,
    )


def add_limits(
    solver: Any,
    products: Sequence[Product],
    choices: Mapping[str, Choice],
    budget: float,
    storage_capacity: float,
) -> None:
    """Add the budget and storage limits that all products share."""

    total_spending = sum(
        product.unit_cost * choices[product.stock_code].units for product in products
    )

    total_storage = sum(
        (product.position + choices[product.stock_code].units) * product.unit_volume
        for product in products
    )

    solver.Add(total_spending <= budget)

    solver.Add(total_storage <= storage_capacity)


def set_goal(
    solver: Any,
    products: Sequence[Product],
    choices: Mapping[str, Choice],
) -> None:
    """Tell the solver what to minimise: the same cost as ``plan_cost``."""

    total_cost = sum(
        product.order_cost * choices[product.stock_code].ordered
        + product.holding_cost * choices[product.stock_code].units
        + product.shortage_cost * choices[product.stock_code].short
        for product in products
    )

    solver.Minimize(total_cost)


def optimize(products: Sequence[Product], budget: float, storage_capacity: float) -> dict[str, int]:
    """Find the cheapest plan within the limits. This is what later stages call.

    Raises ``NoPlanError`` when there is none, e.g. when current stock already overfills storage.
    """
    solver: Any = pywraplp.Solver.CreateSolver("SCIP")
    solver.SetTimeLimit(30_000)  # milliseconds
    choices = {p.stock_code: add_product(solver, p) for p in products}
    add_limits(solver, products, choices, budget, storage_capacity)
    set_goal(solver, products, choices)
    if solver.Solve() not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        raise NoPlanError("No set of orders fits the budget and storage capacity.")
    plan = {code: round(choice.units.solution_value()) for code, choice in choices.items()}
    # Never trust the solver blindly: a mistake in the rules above would show up here.
    if broken := broken_limits(products, plan, budget, storage_capacity):
        raise NoPlanError(f"The solver's plan breaks: {', '.join(broken)}.")
    return plan
