"""Stage 6: what would really happen if we followed a plan?

Steps 4 and 5 planned with averages. Here we invent the next 28 days hundreds of times, with random
sales and random delivery times, and count how much customers could actually buy. Each invented
future is called a run. This is known as Monte Carlo simulation.

``simulate_plan`` ties everything together.

Two simplifications: a customer who finds the shelf empty leaves and does not come back, and no
further orders are placed during the 28 days.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from supply_chain.optimization.plan import Plan

Ints = npt.NDArray[np.int64]
Floats = npt.NDArray[np.float64]


@dataclass(frozen=True)
class SimulationResult:
    """How a plan did over all runs."""

    fill_rate: float  # average share of wanted units that customers could buy
    bad_luck_fill_rate: float  # only 1 run in 20 was worse than this
    units_lost: float  # average units wanted but not in stock


def draw_demand(rng: np.random.Generator, mean: float, std: float, runs: int, days: int) -> Ints:
    """Random daily demand for one product. Returns whole numbers, shape (runs, days)."""

    variance = std**2

    if mean == 0:
        return np.zeros((runs, days), dtype=np.int64)

    if variance > mean:
        n = mean**2 / (variance - mean)
        p = n / (n + mean)

        return rng.negative_binomial(n, p, size=(runs, days)).astype(np.int64)

    return rng.poisson(mean, size=(runs, days)).astype(np.int64)


def draw_lead_times(rng: np.random.Generator, mean: Floats, std: Floats, runs: int) -> Ints:
    """Random delivery times in days. Returns whole numbers, shape (runs, products)."""

    lead_times = rng.normal(mean, std, size=(runs, len(mean)))

    lead_times = np.rint(lead_times)
    lead_times = np.maximum(lead_times, 0)

    return lead_times.astype(np.int64)


def play_out(on_hand: int, on_order: int, order: int, demand: Ints, lead_times: Ints) -> Ints:
    """Follow one product's stock day by day. Returns units sold, shape (runs, days)."""

    runs, days = demand.shape

    stock = np.full(runs, on_hand, dtype=np.int64)
    sold = np.zeros((runs, days), dtype=np.int64)

    for day in range(days):
        arriving_order = np.where(lead_times == day, order, 0)
        arriving_existing = np.where(lead_times // 2 == day, on_order, 0)

        stock += arriving_order
        stock += arriving_existing

        sold_today = np.minimum(stock, demand[:, day])

        sold[:, day] = sold_today
        stock -= sold_today

    return sold


def fill_rate(sold: Floats, wanted: Floats) -> Floats:
    """Share of wanted units that were sold, for each run."""

    wanted_safe = np.where(wanted == 0, np.nan, wanted)

    return sold / wanted_safe


def simulate_plan(
    orders: pd.DataFrame, plan: Plan, runs: int = 200, days: int = 28, seed: int = 42
) -> SimulationResult:
    """Simulate a plan for the products in stage 4's table. This is what later stages call.

    Two plans simulated with the same seed face exactly the same sales and delivery times, so any
    difference between them comes from the plans and not from luck.
    """
    rng = np.random.default_rng(seed)
    demand = [
        draw_demand(rng, mean, std, runs, days)
        for mean, std in zip(orders["mean_daily"], orders["std_daily"], strict=True)
    ]
    lead_times = draw_lead_times(
        rng,
        orders["lead_time"].to_numpy(dtype=float),
        orders["lead_time_std"].to_numpy(dtype=float),
        runs,
    )
    sold, wanted = np.zeros(runs), np.zeros(runs)
    for i, (code, on_hand, on_order) in enumerate(
        zip(orders["stock_code"], orders["on_hand"], orders["on_order"], strict=True)
    ):
        units = play_out(on_hand, on_order, plan[code], demand[i], lead_times[:, i])
        sold += units.sum(axis=1)
        wanted += demand[i].sum(axis=1)
    rates = fill_rate(sold, wanted)
    return SimulationResult(
        fill_rate=float(np.nanmean(rates)),
        bad_luck_fill_rate=float(np.nanpercentile(rates, 5)),
        units_lost=float((wanted - sold).mean()),
    )
