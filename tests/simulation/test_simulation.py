"""Step 6 checklist. These fail until the TODOs in engine.py are done."""

import numpy as np
import pandas as pd
import pytest

from supply_chain.inventory.scenario import Scenario
from supply_chain.simulation.engine import (
    draw_demand,
    draw_lead_times,
    fill_rate,
    play_out,
    simulate_plan,
)
from supply_chain.simulation.what_if import Case, apply_case


def rng() -> np.random.Generator:
    return np.random.default_rng(0)


# --- TODO 1


@pytest.mark.parametrize(("mean", "std"), [(5.0, 10.0), (4.0, 2.0)])
def test_draw_demand_has_the_right_average_and_spread(mean: float, std: float) -> None:
    out = draw_demand(rng(), mean, std, runs=2000, days=50)
    assert out.shape == (2000, 50)
    assert np.issubdtype(out.dtype, np.integer)
    assert out.min() >= 0
    assert out.mean() == pytest.approx(mean, rel=0.03)
    assert out.std() == pytest.approx(std, rel=0.03)


def test_draw_demand_is_zero_when_the_average_is_zero() -> None:
    out = draw_demand(rng(), mean=0.0, std=0.0, runs=2, days=3)
    assert out.tolist() == [[0, 0, 0], [0, 0, 0]]


def test_draw_demand_copes_with_very_steady_sales() -> None:
    """Variance at or below the mean would make n infinite or negative."""
    for std in (0.0, 2.0):
        assert draw_demand(rng(), mean=4.0, std=std, runs=1, days=5).shape == (1, 5)


# --- TODO 2


def test_lead_times_without_variation_are_exact() -> None:
    out = draw_lead_times(rng(), np.array([3.0, 10.0]), np.array([0.0, 0.0]), runs=2)
    assert out.tolist() == [[3, 10], [3, 10]]
    assert np.issubdtype(out.dtype, np.integer)


def test_lead_times_vary_but_are_never_negative() -> None:
    out = draw_lead_times(rng(), np.array([1.0, 20.0]), np.array([3.0, 3.0]), runs=5000)
    assert out.shape == (5000, 2)
    assert out.min() == 0
    assert out[:, 1].mean() == pytest.approx(20, abs=0.2)
    assert out[:, 1].std() == pytest.approx(3, abs=0.2)


# --- TODO 3


def test_play_out_by_hand() -> None:
    """Customers want 3 a day. On-order stock lands on day 4 // 2 = 2, the order on day 4."""
    demand = np.full((1, 6), 3)
    sold = play_out(on_hand=5, on_order=4, order=10, demand=demand, lead_times=np.array([4]))
    # stock before selling: 5, 2, 0 + 4, 1, 0 + 10, 7
    assert sold.tolist() == [[3, 2, 3, 1, 3, 3]]


def test_play_out_keeps_runs_separate() -> None:
    demand = np.array([[2, 2, 2], [2, 2, 2], [0, 9, 0]])
    sold = play_out(on_hand=2, on_order=0, order=5, demand=demand, lead_times=np.array([1, 2, 0]))
    assert sold.tolist() == [[2, 2, 2], [2, 0, 2], [0, 7, 0]]


def test_play_out_ignores_late_deliveries_and_leaves_inputs_alone() -> None:
    demand = np.full((1, 3), 1)
    sold = play_out(on_hand=1, on_order=50, order=50, demand=demand, lead_times=np.array([9]))
    assert sold.tolist() == [[1, 0, 0]]
    assert demand.tolist() == [[1, 1, 1]]


# --- TODO 4


@pytest.mark.filterwarnings("error")
def test_fill_rate_per_run() -> None:
    out = fill_rate(np.array([5.0, 10.0, 0.0]), np.array([10.0, 10.0, 0.0]))
    assert out[:2].tolist() == [0.5, 1.0]
    assert np.isnan(out[2])


# --- everything together


def small_orders() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "stock_code": ["A", "B"],
            "mean_daily": [5.0, 2.0],
            "std_daily": [8.0, 1.0],
            "lead_time": [6, 3],
            "lead_time_std": [1.2, 0.6],
            "on_hand": [20, 5],
            "on_order": [0, 4],
        }
    )


def test_simulate_plan_is_repeatable_and_ordering_more_never_hurts() -> None:
    nothing = simulate_plan(small_orders(), {"A": 0, "B": 0})
    some = simulate_plan(small_orders(), {"A": 50, "B": 0})
    plenty = simulate_plan(small_orders(), {"A": 9999, "B": 9999})
    assert some == simulate_plan(small_orders(), {"A": 50, "B": 0})
    assert 0 < nothing.fill_rate < some.fill_rate < plenty.fill_rate < 1
    assert nothing.units_lost > some.units_lost > plenty.units_lost
    assert some.bad_luck_fill_rate < some.fill_rate


def test_simulate_plan_meets_all_demand_when_stock_is_endless() -> None:
    result = simulate_plan(small_orders().assign(on_hand=10**6), {"A": 0, "B": 0})
    assert result.fill_rate == 1
    assert result.units_lost == 0


# --- the what-if cases (already written, so this passes from the start)


def test_apply_case_changes_copies_only() -> None:
    items = small_orders()[["stock_code", "lead_time", "lead_time_std"]]
    scenario = Scenario(items=items, budget=100.0, storage_capacity=10.0)
    stats = small_orders()[["stock_code", "mean_daily", "std_daily"]]
    changed, new_stats = apply_case(scenario, stats, Case("x", demand=2, lead_time=1.5, budget=0.5))
    assert changed.items["lead_time"].tolist() == [9, 4]
    assert changed.budget == 50
    assert changed.storage_capacity == 10
    assert new_stats["mean_daily"].tolist() == [10, 4]
    assert scenario.items["lead_time"].tolist() == [6, 3]
    assert stats["mean_daily"].tolist() == [5, 2]
