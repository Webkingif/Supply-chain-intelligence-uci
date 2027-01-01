"""Stage 6: what would really happen if we followed a plan?

Steps 4 and 5 planned with averages. Here we invent the next 28 days hundreds of times, with random
sales and random delivery times, and count how much customers could actually buy. Each invented
future is called a run. This is known as Monte Carlo simulation.

``simulate_plan`` ties everything together and is already written. Fill in the four functions
marked TODO, in order: ``pytest -k draw_demand``, ``pytest -k lead_times``, ``pytest -k play_out``
and ``pytest -k fill_rate``.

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
    """Random daily demand for one product. Returns whole numbers, shape (runs, days).

    TODO 1. With variance = std^2:
    - mean is 0: all zeros (``np.zeros(..., dtype=np.int64)``).
    - variance is above mean: ``rng.negative_binomial(n, n / (n + mean), size=(runs, days))``
      with n = mean^2 / (variance - mean). It suits lumpy sales: many zeros, a few big days.
    - otherwise: ``rng.poisson(mean, size=(runs, days))``, for steadier sales.

    Why not the normal distribution? It would give negative and fractional sales.
    """
    raise NotImplementedError("TODO 1: draw_demand")


def draw_lead_times(rng: np.random.Generator, mean: Floats, std: Floats, runs: int) -> Ints:
    """Random delivery times in days. Returns whole numbers, shape (runs, products).

    ``mean`` and ``std`` hold one value per product.

    TODO 2
    - Draw with ``rng.normal(mean, std, size=(runs, len(mean)))``.
    - Round to whole days, replace anything below 0 with 0, and convert to np.int64.
    """
    raise NotImplementedError("TODO 2: draw_lead_times")


def play_out(on_hand: int, on_order: int, order: int, demand: Ints, lead_times: Ints) -> Ints:
    """Follow one product's stock day by day. Returns units sold, shape (runs, days).

    ``demand`` has shape (runs, days); ``lead_times`` has one value per run.

    TODO 3
    Start every run with ``on_hand`` units in stock. Then for each day, counting from 0:
    1. Add what arrives that morning: ``order`` on day lead_time, and ``on_order``, which is
       already under way, on day lead_time // 2. Anything due after the last day never arrives.
    2. Sell what customers want, but no more than is in stock.
    3. Take the units sold out of stock.

    Loop over the days, but handle all runs at once with arrays: ``stock`` holds one number per
    run. ``np.where`` and ``np.minimum`` do the "if" and "at most" parts for every run together.
    """
    raise NotImplementedError("TODO 3: play_out")


def fill_rate(sold: Floats, wanted: Floats) -> Floats:
    """Share of wanted units that were sold, for each run.

    TODO 4. Return sold / wanted, and nan for runs where nothing was wanted. Dividing by zero in
    numpy gives a warning, so swap the zeros for nan before dividing.
    """
    raise NotImplementedError("TODO 4: fill_rate")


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
