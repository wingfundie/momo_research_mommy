import numpy as np
import pandas as pd
import pytest

from momo_bot.research.signals import rolling_betas

from scripts.execute_cross_sectional_trend_study import (
    IC_SCHEMES,
    cross_sectional_constructions,
    ic_weighted_forecast,
    model_count,
)


def test_model_count_covers_four_ic_schemes_and_buffer_variants():
    assert len(IC_SCHEMES) == 4
    assert model_count() == 152


@pytest.mark.parametrize("offset", [0, 1])
def test_ic_weighted_forecast_is_causal_before_future_change(offset):
    index = pd.date_range("2020-01-01", periods=800, freq="D")
    columns = [f"S{i}" for i in range(6)]
    rng = np.random.default_rng(7)
    prices = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.01, (len(index), len(columns))), axis=0)),
        index=index, columns=columns,
    )
    components = rng.normal(size=(len(index), len(columns), 5))
    first = ic_weighted_forecast(components, prices, prices, (5, 20), history_days=730)
    refit = index.get_loc("2021-10-01")
    start = refit + offset
    changed, outcome = prices.copy(), prices.copy()
    for panel in (changed, outcome):
        panel.iloc[start:] *= rng.lognormal(size=panel.iloc[start:].shape)
    # Unchanged probes at activation expose a one-bar IC label leak.
    probe = ic_weighted_forecast(components, changed, outcome, (5, 20), history_days=730)
    pd.testing.assert_frame_equal(first.iloc[:refit+2], probe.iloc[:refit+2], check_exact=True)
    shocks = components.copy()
    shocks[start:] *= -3
    second = ic_weighted_forecast(shocks, changed, outcome, (5, 20), history_days=730)
    # The contemporaneous component is itself an input to today's forecast.
    pd.testing.assert_frame_equal(first.iloc[:start], second.iloc[:start], check_exact=True)
    assert not first.iloc[start].equals(second.iloc[start])


def test_cross_sectional_constructions_include_expected_controls():
    index = pd.date_range("2024-01-01", periods=120, freq="D")
    columns = ["BTCUSDT"] + [f"A{i}USDT" for i in range(19)]
    rng = np.random.default_rng(15)
    prices = pd.DataFrame(100 * np.exp(rng.normal(0, .02, (120, 20)).cumsum(0)), index, columns)
    forecast = pd.DataFrame(rng.normal(size=prices.shape), index, columns)
    returns = prices.pct_change(fill_method=None)
    result = cross_sectional_constructions(forecast, returns, include_buffers=True)
    assert set(result) == {
        "signed_unhedged", "dollar_neutral", "basket_10", "basket_20", "basket_30",
        "long_only_20", "btc_hedged", "beta_constrained", "btc_residualized",
        "basket20_buffer5", "basket20_buffer10",
    }
    betas = rolling_betas(returns).dropna()
    assert len(betas) == 30
    for mode, (weights, _) in result.items():
        assert np.isfinite(weights).all().all() and weights.abs().sum().sum() > 0
        if mode in ("btc_hedged", "beta_constrained"):
            assert (weights.loc[betas.index] * betas).sum(axis=1).abs().max() < 1e-10
        if mode.startswith("basket") or mode in ("dollar_neutral", "btc_residualized"):
            assert weights.sum(axis=1).abs().max() < 1e-12
    plain = result["basket_20"][0].diff().abs().sum().sum()
    for size in (5, 10):
        buffered, width = result[f"basket20_buffer{size}"]
        assert width == size / 100
        assert buffered.diff().abs().sum().sum() < plain
