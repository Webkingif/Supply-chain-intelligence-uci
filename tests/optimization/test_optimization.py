"""Step 5 checklist. These fail until the TODOs in plan.py and solver.py are done."""

from dataclasses import replace
from itertools import product as combinations
from pathlib import Path

import pytest

from supply_chain.core.exceptions import NoPlanError
from supply_chain.data.ingestion import load_transactions
from supply_chain.datasets.demand import build_demand_table
from supply_chain.inventory.policy import demand_stats, recommend_orders
from supply_chain.inventory.scenario import make_scenario
from supply_chain.optimization.plan import Product, broken_limits, plan_cost, to_products
from supply_chain.optimization.solver import optimize

SAMPLE = Path(__file__).parents[1] / "fixtures" / "sample.csv"
NO_LIMIT = 1e9

MUG = Product(
    stock_code="MUG",
    position=5,
    gap=10,
    full_order=12,
    moq=6,
    pack_size=6,
    unit_cost=2.0,
    unit_volume=1.0,
    order_cost=3.0,
    holding_cost=0.1,
    shortage_cost=1.0,
)
LAMP = replace(
    MUG, stock_code="LAMP", gap=4, full_order=4, moq=0, pack_size=1, unit_cost=5.0, shortage_cost=4
)
CARD = replace(
    MUG, stock_code="CARD", gap=7.5, full_order=9, moq=5, pack_size=3, unit_cost=1.0, order_cost=1
)


# --- TODO 1


def test_plan_cost_of_ordering_nothing_is_only_the_shortage() -> None:
    assert plan_cost([MUG, LAMP], {"MUG": 0, "LAMP": 0}) == pytest.approx(10 * 1 + 4 * 4)


def test_plan_cost_adds_fee_holding_and_remaining_shortage() -> None:
    assert plan_cost([MUG], {"MUG": 6}) == pytest.approx(3 + 6 * 0.1 + 4 * 1)


def test_plan_cost_has_no_negative_shortage_when_ordering_extra() -> None:
    assert plan_cost([MUG], {"MUG": 12}) == pytest.approx(3 + 12 * 0.1)


# --- TODO 2


def test_broken_limits_counts_existing_stock_as_used_storage() -> None:
    plan = {"MUG": 6, "LAMP": 2}  # costs 6 * 2 + 2 * 5 = 22 and fills 5 + 6 + 5 + 2 = 18
    assert broken_limits([MUG, LAMP], plan, budget=22, storage_capacity=18) == []
    assert broken_limits([MUG, LAMP], plan, budget=21, storage_capacity=18) == ["budget"]
    assert broken_limits([MUG, LAMP], plan, budget=22, storage_capacity=17) == ["storage"]
    assert broken_limits([MUG, LAMP], plan, budget=1, storage_capacity=1) == ["budget", "storage"]


def test_broken_limits_forgives_rounding_errors() -> None:
    dime = replace(MUG, unit_cost=0.1)  # 3 * 0.1 is 0.30000000000000004 to a computer
    assert broken_limits([dime], {"MUG": 3}, budget=0.3, storage_capacity=NO_LIMIT) == []


# --- TODOs 3, 4 and 5


def test_optimize_orders_everything_worthwhile_when_nothing_is_limited() -> None:
    assert optimize([MUG, LAMP], NO_LIMIT, NO_LIMIT) == {"MUG": 12, "LAMP": 4}


def test_optimize_skips_a_product_when_the_fee_costs_more_than_running_short() -> None:
    pricey = replace(MUG, order_cost=11.0)
    assert optimize([pricey], NO_LIMIT, NO_LIMIT) == {"MUG": 0}


def allowed_orders(product: Product) -> list[int]:
    whole_packs = range(0, product.full_order + 1, product.pack_size)
    return [units for units in whole_packs if units == 0 or units >= product.moq]


@pytest.mark.parametrize(
    ("budget", "storage"), [(NO_LIMIT, 30), (30, NO_LIMIT), (22, 40), (17, 24), (9, 18), (0, 15)]
)
def test_optimize_matches_trying_every_possible_plan(budget: float, storage: float) -> None:
    """With three small products we can try every plan, so we know the true best cost."""
    products = [MUG, LAMP, CARD]
    codes = [p.stock_code for p in products]
    every_plan = [
        dict(zip(codes, units, strict=True))
        for units in combinations(*(allowed_orders(p) for p in products))
    ]
    possible = [p for p in every_plan if not broken_limits(products, p, budget, storage)]
    best_cost = min(plan_cost(products, plan) for plan in possible)
    found = optimize(products, budget, storage)
    assert found in possible
    assert plan_cost(products, found) == pytest.approx(best_cost)


def test_optimize_says_so_when_no_plan_fits() -> None:
    with pytest.raises(NoPlanError):
        optimize([MUG], budget=NO_LIMIT, storage_capacity=4)  # 5 units are already in stock


# --- everything together


def test_optimize_on_the_sample_file() -> None:
    demand = build_demand_table(load_transactions(SAMPLE).frame).demand
    stats = demand_stats(demand, as_of=demand["date"].max())
    scenario = make_scenario(stats)
    products = to_products(recommend_orders(scenario, stats))
    plan = optimize(products, scenario.budget, scenario.storage_capacity)
    assert plan == {"10001": 23, "10002A": 0, "10003": 0}
    assert plan_cost(products, plan) == pytest.approx(50.7721, abs=0.001)
