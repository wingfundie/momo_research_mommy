"""Trading tests use actual executions on the two perpetual legs."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from momo_bot.research.pairs import (
    DEFAULT_BTC_PAIRS, apply_pair_carry_filter, pair_ratio_prices,
    pair_spread_returns, simulate_pairs_portfolio,
)


def test_ratio_requires_both_bars(market):
    close = market[0].iloc[:8].copy()
    close.iloc[1, 0] = np.nan
    close.iloc[2, 1] = np.nan
    close.iloc[3, 0] = 0
    ratios = pair_ratio_prices(close)
    assert list(ratios) == ["ETHBTC", "SOLBTC", "XRPBTC", "HYPEBTC", "ZECBTC"]
    for p in DEFAULT_BTC_PAIRS:
        expected = close[p.base] / close.BTCUSDT.where(close.BTCUSDT > 0)
        pd.testing.assert_series_equal(ratios[p.name], expected.rename(p.name), check_exact=True)


def test_realized_dual_leg_spread_and_differential_funding(market):
    close, opens, _, _ = market
    pair = DEFAULT_BTC_PAIRS[:1]
    # A rising ratio with nonzero spread risk gives a long capped at 0.25 per leg.
    close = close.iloc[:100].copy()
    close["ETHUSDT"] = close.BTCUSDT * np.exp(.01 * np.arange(len(close)))
    opens = opens.iloc[:100].copy()
    opens.loc[opens.index[-3]:, ["ETHUSDT", "BTCUSDT"]] = [[100, 50], [110, 51], [110, 51]]
    date = opens.index[-3]
    events = pd.DataFrame({"symbol": ["ETHUSDT", "BTCUSDT"], "mark_price": [100., 50.],
                           "funding_time": date + pd.Timedelta(hours=8), "funding_rate": [.003, .001]})
    result = simulate_pairs_portfolio(close, opens, events, pair, gross_cap=.5, target_vol=1)
    assert result.leg_weights.loc[date].tolist() == pytest.approx([.25, -.25])
    assert result.gross_returns[date] == pytest.approx(.25 * (.10 - .02))
    assert result.funding_returns[date] == pytest.approx(-.25 * .003 + .25 * .001)
    d = result.daily.loc[date]
    assert d.net_return == pytest.approx(.0195 - d.fees - d.slippage)


def test_shared_btc_netting_and_turnover_controls(market):
    close, opens, _, events = market
    result = simulate_pairs_portfolio(close, opens, events)
    assert result.leg_weights.sum(axis=1).abs().max() < 1e-12
    assert ((result.pair_weights.min(axis=1) < 0) & (result.pair_weights.max(axis=1) > 0)).any()
    unnetted = sum(t.abs().sum(axis=1) for t in result.standalone_leg_trades.values())
    np.testing.assert_allclose(result.standalone_turnover, unnetted)
    assert result.turnover.sum() < unnetted.sum()
    assert result.fees.sum() < unnetted.sum() * .0005
    for options in (dict(buffer_width=.25), dict(target_ema_span=5)):
        smoothed = simulate_pairs_portfolio(close, opens, events, **options)
        assert 0 < smoothed.turnover.sum() < result.turnover.sum()


def test_beta_hedge_is_lagged_and_clipping_is_opt_in(market):
    close, opens, _, events = market
    btc = close.BTCUSDT.pct_change(fill_method=None)
    for symbol, beta in [("ETHUSDT", 3.5), ("SOLUSDT", -.2)]:
        noise = .001 * np.sin(np.arange(len(close)))
        close[symbol] = 100 * (1 + beta * btc.fillna(0) + noise).cumprod()
    result = simulate_pairs_portfolio(close, opens, events, hedge_mode="beta_neutral")
    _, clipped = pair_spread_returns(close, hedge_mode="beta_neutral", beta_clip=(.25, 2.5))
    assert clipped.ETHBTC.dropna().eq(2.5).all()
    assert clipped.SOLBTC.dropna().eq(.25).all()
    assert result.daily.gross_exposure.max() <= 2 + 1e-12
    for p in DEFAULT_BTC_PAIRS:
        base = close[p.base].pct_change(fill_method=None)
        h = (base.rolling(90).cov(btc) / btc.rolling(90).var()).shift(1)
        np.testing.assert_allclose(result.hedge_ratios[p.name].shift(), h)
        np.testing.assert_allclose(result.spread_returns[p.name], base - h * btc)
        w = result.pair_weights[p.name]
        assert w.abs().max() > 0
        residual = result.standalone_leg_weights[p.name][p.quote] + w * h.fillna(0)
        assert residual.abs().max() < 1e-10
    residual = result.leg_weights.BTCUSDT + (result.pair_weights * result.hedge_ratios.shift()).sum(axis=1)
    assert residual.abs().max() < 1e-10


def test_pit_inputs_prefer_prefixed_files_and_allow_fallback(tmp_path):
    from scripts.execute_pairs_momentum_study import _input_paths
    pit = tmp_path / "pit"
    pit.mkdir()
    for name in ("close_prices.parquet", "open_prices.parquet", "funding_events.parquet", "commission_rates.csv"):
        (tmp_path / name).touch()
        (pit / ("pit_" + name)).touch()
    assert all(p.parent == pit for p in _input_paths(tmp_path, pit, None).values())
    (pit / "pit_funding_events.parquet").unlink()
    (pit / "pit_commission_rates.csv").unlink()
    paths = _input_paths(tmp_path, pit, None)
    assert paths["funding"] == tmp_path / "funding_events.parquet"
    assert paths["commissions"] == tmp_path / "commission_rates.csv"


def test_hype_joins_only_after_warmup(market):
    close, opens, _, events = market
    for panel in (close, opens):
        panel.loc[panel.index[:200], "HYPEUSDT"] = np.nan
    four = [p for p in DEFAULT_BTC_PAIRS if p.name != "HYPEBTC"]
    baseline = simulate_pairs_portfolio(close, opens, events, four)
    full = simulate_pairs_portfolio(close, opens, events)
    assert full.spread_volatility.HYPEBTC.iloc[:260].isna().all()
    assert full.pair_weights.HYPEBTC.iloc[:261].eq(0).all()
    assert full.pair_weights.HYPEBTC.iloc[261:].ne(0).any()
    pd.testing.assert_frame_equal(full.pair_weights[baseline.pair_weights.columns].iloc[:261],
                                  baseline.pair_weights.iloc[:261], check_exact=True)


def test_carry_damps_only_adverse_direction_after_settlement(market):
    close, opens, _, events = market
    _, hedge = pair_spread_returns(close)
    forecasts = hedge * 10
    forecasts["ETHBTC"] = -10
    dates = close.index
    events["funding_rate"] = 0.
    adverse = events.symbol.isin(["ETHUSDT", "SOLUSDT"])
    events.loc[adverse & events.funding_time.ge(dates[10]), "funding_rate"] = .0015
    events.loc[adverse & events.funding_time.ge(dates[11]), "funding_rate"] = .01
    filtered = apply_pair_carry_filter(forecasts, close, opens, events, DEFAULT_BTC_PAIRS,
                                       hedge, lookback_days=1)
    assert filtered.SOLBTC.iloc[9:12].tolist() == [10., 5., 0.]
    assert filtered.ETHBTC.eq(-10).all()


def test_pairs_cli(tmp_path, market, write_inputs):
    close, opens, volume, events = market
    close = close.iloc[:320]
    inputs = write_inputs(tmp_path, close, opens.loc[close.index], volume.loc[close.index],
                          events[events.funding_time.dt.normalize().isin(close.index)])
    out = tmp_path / "study"
    script = Path(__file__).resolve().parents[1] / "scripts/execute_pairs_momentum_study.py"
    subprocess.run([sys.executable, str(script), "--inputs-dir", str(inputs), "--out-dir", str(out)],
                   cwd=tmp_path, check=True, timeout=300)
    manifest = json.loads((out / "study_manifest.json").read_text())
    assert manifest["activation"] == "next_open"
    count = len(manifest["families"]) * 2 * 2 * 3
    assert len(manifest["active_pair_dates"]) == count
    for name, rows in {"portfolio_summary": count, "pair_summary": count * 5,
                       "daily_portfolio_state": count * len(close),
                       "daily_pair_positions": count * len(close) * 5,
                       "daily_leg_weights": count * len(close) * 6}.items():
        assert len(pd.read_parquet(out / f"{name}.parquet", columns=["spec"])) == rows
    assert len(pd.read_csv(out / "slippage_sensitivity.csv")) == count * 4
    assert not pd.read_csv(out / "regime_breakdown.csv").empty
