"""Phase 1 regression tests use only synthetic data and isolated runtime directories."""
import json

import numpy as np
import pandas as pd
import pytest

from momo_bot.costs import BacktestCostConfig, CommissionRate, calculate_costs
from momo_bot.research.config import RiskConfig, SignalConfig
from momo_bot.research.portfolio import (
    apply_trade_buffer, ex_ante_portfolio_vol, project_neutral_weights, simulate_portfolio,
)
from momo_bot.research.runner import build_time_series_forecasts
from momo_bot.research.signals import basket_rank_weights, continuous_rank_weights
from momo_bot.research.universe import build_pit_liquidity_universe
from momo_bot.xsec20 import XSec20Service
from scripts import publish_dashboard_snapshot as publisher
from scripts.execute_full_crypto_study import funding_coefficients
from scripts.xsec20_turning_research import economic_tests


@pytest.mark.parametrize("tz", [None, "UTC"])
def test_month_end_membership_is_causal_and_retains_incumbents(tz):
    dates = pd.date_range("2024-01-01", "2024-04-02", tz=tz)
    prices = pd.DataFrame(1.0, index=dates, columns=["AUSDT", "BUSDT", "CUSDT", "XAUTUSDT"])
    volume = prices * [3, 2, 1, 9]
    volume.loc["2024-02-01":] = [2, 3, 1, 9]
    volume.loc["2024-03-01":] = [1, 3, 2, 9]
    result = build_pit_liquidity_universe(prices, volume, entry_rank=1, exit_rank=2, max_members=1,
                                          min_history_days=30, min_median_quote_volume_usd=1)
    assert not result.loc["2024-01-31"].any()
    assert result.loc["2024-02-01":"2024-03-31", "AUSDT"].all()
    assert result.loc["2024-04-01", "BUSDT"]
    assert not result.XAUTUSDT.any()


def test_ranks_and_neutrality():
    ranks = pd.DataFrame([[1, 2, 3, 4, 5, np.nan], [2, 2, 2, 2, 2, np.nan]]) / 5
    basket = basket_rank_weights(ranks, .20)
    assert basket.ne(0).sum(axis=1).tolist() == [2, 2]
    assert np.allclose(continuous_rank_weights(ranks).sum(axis=1), 0)
    weights = pd.DataFrame([[.6, -.1, -.2, 0], [.4, .3, 0, 0]])
    beta = pd.DataFrame([[1, .4, 2, 1]] * 2)
    neutral = project_neutral_weights(weights, dollar_neutral=True, beta_neutral=True, betas=beta)
    assert np.allclose(neutral.sum(axis=1), 0)
    assert np.allclose((neutral * beta).sum(axis=1), 0)
    assert neutral.iloc[0, 3] == 0 and not neutral.iloc[1].any()
    assert project_neutral_weights(weights, dollar_neutral=True).abs().sum(axis=1).iloc[0] == pytest.approx(.9)


def test_execution_drift_buffer_and_delisting():
    dates = pd.date_range("2024-01-01", periods=5)
    target = pd.DataFrame({"A": [.5] * 5}, index=dates)
    prices = pd.DataFrame({"A": [100, 100, 200, 200, 200]}, index=dates)
    returns = prices.shift(-1) / prices - 1
    buffered, trades = apply_trade_buffer(target, returns, buffer_width=.05)
    assert buffered.A.tolist() == pytest.approx([.45, .45, .55, .55, .55])
    assert trades.A.iloc[2] == pytest.approx(.55 - .9 / 1.45)
    available = target.gt(0)
    available.iloc[3:] = False
    result = simulate_portfolio(prices, target, RiskConfig(rebalance="weekly"), tradable=available, open_prices=prices)
    assert result.weights.A.tolist() == pytest.approx([0, .5, 2 / 3, 0, 0])
    assert result.turnover.tolist() == pytest.approx([0, .5, 0, 2 / 3, 0])
    assert result.gross_returns.iloc[1] == .5 and pd.isna(result.net_returns.iloc[-1])
    close = simulate_portfolio(prices, target, RiskConfig(activation="next_close"))
    assert close.weights.A.tolist() == [0, 0, .5, .5, .5]


def test_all_settlements_and_midnight_jitter():
    dates = pd.date_range("2024-01-01", periods=3, tz="UTC")
    rates = pd.Series([.01, .02, .03], index=pd.date_range(dates[0] + pd.Timedelta(hours=8), periods=3, freq="8h"))
    costs = calculate_costs(pd.Series(100., index=dates), commission=CommissionRate("BTCUSDT", 0, 0, "test"),
                            config=BacktestCostConfig(), funding_rates=rates)
    assert costs.funding.tolist() == pytest.approx([0, 6, 0])
    events = pd.DataFrame({"symbol": "BTCUSDT", "funding_time": rates.index + pd.Timedelta(milliseconds=5),
                           "mark_price": 100., "funding_rate": rates.values})
    opens = pd.DataFrame({"BTCUSDT": [50., 100., 150.]}, index=dates)
    same, midnight = funding_coefficients(opens * 2, events, open_prices=opens)
    assert same.iloc[0, 0] == pytest.approx(-.06)
    assert midnight.iloc[1, 0] == pytest.approx(-.06)


def test_refits_and_covariance_do_not_use_future_prices():
    dates = pd.date_range("2023-01-01", periods=550)
    prices = pd.DataFrame(np.exp(np.random.default_rng(42).normal(0, .01, (550, 3)).cumsum(0)),
                          index=dates, columns=list("ABC"))
    signal = SignalConfig(minimum_training_days=180, volatility_lookback=30)
    full, components = build_time_series_forecasts(prices, signal)
    prefix, _ = build_time_series_forecasts(prices.iloc[:450], signal)
    pd.testing.assert_frame_equal(full.iloc[:450], prefix)
    assert components["A"].iloc[-100:, 0].abs().median() > 2
    vol = ex_ante_portfolio_vol(full, prices.pct_change())
    assert np.isfinite(vol).all()
    pd.testing.assert_series_equal(vol.iloc[:450], ex_ante_portfolio_vol(prefix, prices.iloc[:450].pct_change()))


def test_overlay_executes_once_at_next_open_and_pays_actual_funding():
    dates = pd.date_range("2026-01-01", periods=4, tz="UTC")
    ticker = pd.DataFrame({"timestamp": dates, "symbol": "BTCUSDT", "open": [100., 100., 110., 110.],
                           "held_weight": [0., .5, .5, .5], "target_weight": [.5] * 4})
    events = pd.DataFrame([dict(asset="BTC", layer="absolute", detector="test", signal_time=dates[0], direction=-1)])
    funding = pd.DataFrame([dict(symbol="BTCUSDT", funding_time=dates[1] + pd.Timedelta(hours=8),
                                 mark_price=100., funding_rate=.01)])
    summary, daily = economic_tests(ticker, events, dates[-1], funding_events=funding)
    row = daily.query("policy == 'reduce50'").iloc[1]
    assert row.managed == pytest.approx(.25 * (.1 - .01 - .001))
    reversal = summary.query("policy == 'reversal_proxy'").iloc[0]
    assert reversal.managed_net_return == pytest.approx((1 - .25 * (.1 - .01 + .001)) * (1 - .25 * .001) - 1)


def test_isolated_runtime_and_incomplete_coverage(tmp_path, monkeypatch):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    dates = pd.date_range("2025-01-01", periods=640)
    symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "ZECUSDT"]
    prices = pd.DataFrame(100 * np.exp(np.random.default_rng(123).normal(0, .02, (len(dates), 5)).cumsum(0)),
                          index=dates, columns=symbols)
    prices.to_pickle(inputs / "crypto_research_prices_1d.pkl")
    opens = prices.shift(1).fillna(100)
    opens.to_parquet(inputs / "portfolio_open_prices.parquet")
    pd.DataFrame({"symbol": symbols, "member": True}).to_csv(inputs / "current_universe_snapshot.csv", index=False)
    pd.DataFrame({"symbol": symbols, "maker": .0002, "taker": .0005}).to_csv(inputs / "commission_rates.csv", index=False)
    pd.DataFrame({"symbol": symbols, "funding_time": dates[0] + pd.Timedelta(hours=8),
                  "mark_price": 100., "funding_rate": 0.}).to_parquet(inputs / "funding_events.parquet")
    service = XSec20Service(root=tmp_path)
    snapshot = service.build_snapshot()
    assert snapshot.portfolio.net_return.iloc[:-1].notna().all()
    assert pd.isna(snapshot.portfolio.gross_return.iloc[-1])
    assert pd.isna(snapshot.portfolio.net_return.iloc[-1])
    monkeypatch.setattr(publisher, "expected_last_complete_open_time", lambda _: dates[-1])
    publisher._validate_runtime(service.cache_dir)
    (inputs / "refresh_coverage.json").write_text(json.dumps({"status": "incomplete"}))
    assert not service._cache_matches_sources(snapshot)
    with pytest.raises(RuntimeError, match="incomplete"):
        service.build_snapshot()

def test_one_way_and_empty_positions():
    from trading_bot import gen_ls_frame
    assert gen_ls_frame([], posit_frame=True).empty
    longs, shorts = gen_ls_frame([])
    assert len(longs) == len(shorts) == 1
    positions = [dict(symbol="A", positionSide="BOTH", positionAmt="1", notional="50", unRealizedProfit="0"),
                 dict(symbol="B", positionSide="BOTH", positionAmt="-2", notional="-100", unRealizedProfit="0")]
    assert gen_ls_frame(positions, posit_frame=True).positionSide.tolist() == ["LONG", "SHORT"]


def test_batch_blends_fees_and_purges_cutoff():
    from scripts.execute_production_like_walkforward import fold_definitions, simulate_search_batch, simulate_arrays
    index = pd.date_range("2023-01-01", periods=4)
    unit = np.array([[1.], [-.5], [.5], [0.]])
    zero = np.zeros_like(unit)
    args = (unit, index, zero, zero, zero, np.array([.0001]), np.array([.0005]))
    options = dict(rebalance="daily", taker_share=.25, slippage_bps=2)
    combinations, net, turnover = simulate_search_batch(*args, **options)
    single, _, _ = simulate_arrays(*args, target_vol=combinations[0][0], gross_cap=combinations[0][1], **options)
    assert np.allclose(net[0], single)
    assert np.allclose(net, -turnover * .0004)
    assert fold_definitions(index, purge_days=1)[-1]["cutoff"] == pd.Timestamp("2022-12-30")


def test_conviction_and_tradability_before_risk_sizing():
    from momo_bot.research.portfolio import risk_target_weights
    raw = pd.DataFrame([[.5, 1, -1], [1, 1, -1]])
    volatility = pd.DataFrame(.05, index=raw.index, columns=raw.columns)
    available = pd.DataFrame([[True, False, False]] * 2)
    weights = risk_target_weights(raw, volatility, RiskConfig(), min_asset_volatility=.2,
                                  conviction_scaling=True, tradable=available)
    assert np.allclose(weights.iloc[:, 0], [.0375, .075])
    assert not weights.iloc[:, 1:].any().any()


def test_training_only_uses_confirmed_turns():
    from scripts.xsec20_turning_research import _period_stats
    dates = pd.date_range("2026-01-01", periods=3, tz="UTC")
    events = pd.DataFrame({"signal_time": dates[:1], "direction": [1], "signal_value": [1.]})
    labels = pd.DataFrame({"extreme_time": dates[:1], "available_time": dates[2:], "direction": [1], "match_window": [3]})
    assert _period_stats(events, labels, dates[0], dates[1])["turns"] == 0
    assert _period_stats(events, labels, dates[0], dates[2])["matches"] == 1
