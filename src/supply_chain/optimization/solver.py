"""Stage 5b: let a solver find the cheapest plan that respects every limit.

We do not write the search ourselves. We describe the problem to OR-Tools in three parts and it
finds the answer:

    variables    what it may decide        (add_product)
    constraints  what it must respect      (add_product, add_limits)
    objective    what it should minimise   (set_goal)

``optimize`` ties these together and is already written. Fill in the three functions marked TODO,
in order. They only give an answer together, so run ``pytest -k optimize`` after all three.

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
    """Create one product's variables and the rules that link them.

    TODO 3
    Variables (the last argument is a name; it must be different for every product):
    - packs: a whole number from 0 to full_order // pack_size   solver.IntVar(low, high, name)
    - ordered: yes or no                                        solver.BoolVar(name)
    - short: any number from 0 to gap                           solver.NumVar(low, high, name)
    and units = pack_size * packs, which is an expression, not a variable.

    Rules, each added with solver.Add(...):
    - units <= full_order * ordered     not ordered means 0 units
    - units >= moq * ordered            ordered means at least the minimum
    - short >= gap - units              what we do not order is short
    """
    raise NotImplementedError("TODO 3: add_product")


def add_limits(
    solver: Any,
    products: Sequence[Product],
    choices: Mapping[str, Choice],
    budget: float,
    storage_capacity: float,
) -> None:
    """Add the two limits all products share.

    TODO 4. The same sums as in ``broken_limits``, but with ``choices[stock_code].units`` in place
    of the plan's numbers, and each wrapped in ``solver.Add(... <= ...)``.
    """
    raise NotImplementedError("TODO 4: add_limits")


def set_goal(solver: Any, products: Sequence[Product], choices: Mapping[str, Choice]) -> None:
    """Tell the solver what to minimise: the same cost as ``plan_cost``.

    TODO 5. Add up order_cost * ordered + holding_cost * units + shortage_cost * short over all
    products and pass the total to ``solver.Minimize(...)``.
    """
    raise NotImplementedError("TODO 5: set_goal")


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
