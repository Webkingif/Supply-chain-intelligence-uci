"""Step 7a checklist. These fail until the TODOs in boosting.py are done."""

import pandas as pd
import pytest

from supply_chain.forecasting.boosting import (
    FEATURES,
    LOOKBACK,
    PRODUCT_FEATURES,
    cut_history,
    features,
    gradient_boosting,
    product_features,
    training_examples,
)
from supply_chain.forecasting.models import History, moving_average


def weekly_history(days: int = 200) -> History:
    """From Friday 1 January 2010, closed on Saturdays.

    A sells 20 on Mondays and 2 otherwise. B sells 5 every open day, starting on day 51.
    """
    dates = pd.date_range("2010-01-01", periods=days)
    is_open = pd.Series(dates.day_of_week != 5, index=dates)
    monday = pd.Series(dates.day_of_week == 0, index=dates)
    a = monday.map({True: 20.0, False: 2.0}).where(is_open, 0.0)
    b = pd.Series(5.0, index=dates).where(is_open, 0.0)
    b.iloc[:50] = float("nan")
    return History(units=pd.DataFrame({"A": a, "B": b}), is_open=is_open)


def after(history: History, count: int) -> pd.DatetimeIndex:
    return pd.date_range(history.units.index[-1] + pd.Timedelta(days=1), periods=count)


# --- TODO 1


def test_product_features_by_hand() -> None:
    """Ten days, closed on days 9 and 10. A is on sale throughout, B only since day 6."""
    dates = pd.date_range("2010-01-01", periods=10)
    missing = float("nan")
    units = pd.DataFrame(
        {"A": [9.0, 1, 0, 2, 3, 4, 0, 4, 0, 0], "B": [missing] * 5 + [6.0, 0, 3, 0, 0]},
        index=dates,
    )
    out = product_features(History(units, pd.Series(dates.day < 9, index=dates)))
    assert list(out.columns) == PRODUCT_FEATURES
    assert list(out.index) == ["A", "B"]
    assert out["mean_7"].tolist() == [2, 3]  # A: days 2 to 8; B: (6 + 0 + 3) / 3
    assert out["mean_28"].tolist() == [23 / 8, 3]
    assert out["mean_91"].tolist() == [23 / 8, 3]
    assert out["share_sold"].tolist() == pytest.approx([6 / 8, 2 / 3])
    assert out["std_28"].tolist() == pytest.approx([units["A"][:8].std(ddof=0), 6**0.5])
    assert out["last"].tolist() == [4, 3]
    assert out["age"].tolist() == [10, 5]


# --- TODO 2


def test_day_features_have_one_row_per_day_and_product() -> None:
    history = weekly_history()
    days = after(history, 8)  # the history ends on Monday 19 July 2010
    out = features(history, days)
    assert list(out.columns) == FEATURES
    assert list(out.index.names) == ["date", "stock_code"]
    assert list(out.index) == [(day, code) for day in days for code in ("A", "B")]
    a = out.xs("A", level="stock_code")
    assert a["days_ahead"].tolist() == [1, 2, 3, 4, 5, 6, 7, 8]
    assert a["weekday"].tolist() == [1, 2, 3, 4, 5, 6, 0, 1]
    assert a["day"].tolist() == [20, 21, 22, 23, 24, 25, 26, 27]
    assert a["month"].tolist() == [7] * 8
    assert a["weekday_mean"].drop(days[4]).tolist() == [2, 2, 2, 2, 2, 20, 2]  # not Saturday
    assert a["mean_28"].nunique() == 1


# --- TODO 3


def test_training_examples_start_from_the_right_origins() -> None:
    table, _ = training_examples(weekly_history(70), horizon=7)
    ends = table.index.get_level_values("date") - pd.to_timedelta(table["days_ahead"], unit="D")
    origins = [str(day.date()) for day in sorted(set(ends))]
    # 70 days end on 11 March. Origins: 4 March and back by weeks; 28 January is day 28.
    assert origins == [
        "2010-01-28",
        "2010-02-04",
        "2010-02-11",
        "2010-02-18",
        "2010-02-25",
        "2010-03-04",
    ]


def test_training_examples_go_back_one_year_at_most() -> None:
    history = weekly_history(500)
    table, _ = training_examples(history, horizon=7)
    ends = table.index.get_level_values("date") - pd.to_timedelta(table["days_ahead"], unit="D")
    assert ends.min() == history.units.index[-1] - pd.Timedelta(days=LOOKBACK)


def test_training_examples_pair_features_with_what_really_sold() -> None:
    history = weekly_history(70)
    table, sold = training_examples(history, horizon=7)
    assert table.index.equals(sold.index)
    assert sold.notna().all()
    for (day, code), units in sold.items():  # type: ignore[misc]
        assert history.is_open[day]
        assert units == history.units.loc[day, code]


def test_training_examples_only_know_what_was_known_at_their_origin() -> None:
    history = weekly_history(70)
    table, _ = training_examples(history, horizon=7)
    origin = pd.Timestamp("2010-02-25")
    expected = features(cut_history(history, origin), pd.date_range("2010-02-26", periods=7))
    expected = expected[expected["weekday"] != 5]  # closed on Saturdays
    ends = table.index.get_level_values("date") - pd.to_timedelta(table["days_ahead"], unit="D")
    found = table[ends == origin]
    pd.testing.assert_frame_equal(found, expected, check_dtype=False)


def test_training_examples_are_empty_when_history_is_too_short() -> None:
    table, sold = training_examples(weekly_history(30), horizon=7)
    assert len(table) == 0
    assert len(sold) == 0


# --- TODO 4


def test_boosting_model_learns_a_weekly_pattern_that_an_average_misses() -> None:
    history = weekly_history()
    days = after(history, 14)
    out = gradient_boosting(history, days)
    assert out.index.equals(days)
    assert list(out.columns) == ["A", "B"]
    open_days = out[days.day_of_week != 5]
    actual = pd.Series(20.0, index=open_days.index).where(open_days.index.day_of_week == 0, 2.0)
    assert (open_days["A"] - actual).abs().max() < 1
    assert (open_days["B"] - 5).abs().max() < 1
    average = moving_average(history, days).loc[open_days.index, "A"]
    assert (average - actual).abs().max() > 10


def test_boosting_model_gives_the_same_answer_twice() -> None:
    history = weekly_history(120)
    days = after(history, 7)
    pd.testing.assert_frame_equal(
        gradient_boosting(history, days), gradient_boosting(history, days)
    )


def test_boosting_model_falls_back_to_the_average_with_little_history() -> None:
    history = weekly_history(30)
    days = after(history, 7)
    pd.testing.assert_frame_equal(
        gradient_boosting(history, days), moving_average(history, days), check_freq=False
    )
