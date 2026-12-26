import numpy as np
import pandas as pd

from scripts.xsec20_turning_research import (
    _period_stats, change_events, economic_tests, extrema_labels, match_events, zigzag_labels,
)


def frame(values):
    ix = pd.date_range("2024-01-01", periods=len(values), tz="UTC")
    close = pd.Series(values, index=ix, dtype=float)
    return pd.DataFrame({"open":close,"high":close+1,"low":close-1,"close":close}, index=ix)


def test_extrema_labels_are_future_dated_and_plateaus_use_first_date():
    f = frame([1,2,3,3,2,1,2])
    labels = extrema_labels(f, 5)
    peak = labels[labels.direction.eq(-1)].iloc[0]
    assert peak.extreme_time == f.index[2]
    assert peak.available_time == f.index[4]


def test_percent_zigzag_alternates_and_stores_confirmation_time():
    f = frame([100,110,120,105,90,100,110])
    labels = zigzag_labels(f, .10, "percent")
    assert labels.direction.tolist()[:2] == [-1, 1]
    assert labels.iloc[0].extreme_time == f.index[2]
    assert labels.iloc[0].available_time == f.index[3]


def test_one_to_one_matching_does_not_reuse_event():
    t = pd.Timestamp("2024-01-10", tz="UTC")
    events = pd.DataFrame({"signal_time":[t],"direction":[1],"signal_value":[1.]})
    labels = pd.DataFrame({"extreme_time":[t-pd.Timedelta(1,"d"),t+pd.Timedelta(1,"d")],
                           "direction":[1,1],"match_window":[3,3]})
    matches, marked = match_events(events, labels)
    assert len(matches) == 1
    assert marked.matched.sum() == 1


def test_slope_detector_requires_two_confirming_observations():
    ix = pd.date_range("2024-01-01", periods=10, tz="UTC")
    s = pd.Series([1,2,3,4,3,2,1,2,3,4], index=ix)
    events = change_events(s, "slope2")
    assert events.signal_time.tolist() == [ix[5], ix[8]]
    assert events.direction.tolist() == [-1, 1]


def test_train_end_includes_only_confirmed_labels():
    f = frame([1, 2, 4, 3, 2, 1, 3])
    labels = extrema_labels(f, 5).assign(match_window=3)
    events = pd.DataFrame({"signal_time": [f.index[2]], "direction": [-1], "signal_value": [4.]})
    assert _period_stats(events, labels, f.index[0], f.index[3])["turns"] == 0
    assert _period_stats(events, labels, f.index[0], f.index[4])["matches"] == 1


def test_overlay_costs_follow_changes_in_held_position():
    dates = pd.date_range("2025-01-01", periods=5, tz="UTC")
    ticker = pd.DataFrame(dict(timestamp=dates, symbol="BTCUSDT", open=100.,
                               held_weight=[0., .6, .6, .2, .2], target_weight=.6))
    events = pd.DataFrame([dict(asset="BTC", layer="absolute", detector="slope2",
                                signal_time=dates[0], direction=-1)])
    funding = pd.DataFrame([dict(symbol="BTCUSDT", funding_time=dates[1],
                                 mark_price=100., funding_rate=0.)])
    _, daily = economic_tests(ticker, events, dates[-1], funding_events=funding, cost_rate=.002)
    rows = daily.query("policy == 'reduce50' and scale == 'tactical'")
    np.testing.assert_allclose(rows.baseline, [0., -.0012, 0., -.0008])
    np.testing.assert_allclose(rows.managed, [0., -.0006, 0., -.0004])
