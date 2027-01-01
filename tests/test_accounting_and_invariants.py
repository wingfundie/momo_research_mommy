"""Small independent ledgers for execution, funding and calibration regressions."""
from statistics import NormalDist
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from momo_bot.costs import BacktestCostConfig, CommissionRate, calculate_costs
from momo_bot.research.config import RiskConfig
from momo_bot.research.portfolio import apply_trade_buffer, simulate_portfolio
from momo_bot.research.signals import causal_volatility, rolling_betas
from momo_bot.research.universe import build_pit_liquidity_universe
from scripts import execute_carver_breakout_v2 as breakout
from scripts import execute_complete_crypto_study as study
from scripts.execute_full_crypto_study import funding_coefficients
from scripts.execute_production_like_walkforward import simulate_search_batch


@pytest.fixture
def ledger():
    # Monday signals execute on Tuesdays. The only move is Tuesday to Wednesday.
    days = pd.date_range("2024-01-01", periods=10, tz="UTC")
    opens = pd.DataFrame({"A": [100., 100.] + [120.]*8, "B": [50., 50.] + [45.]*8}, index=days)
    targets = pd.DataFrame([[.4, -.2]]*10, index=days, columns=opens.columns)
    return opens, targets


@pytest.mark.parametrize("hours", [8, 4, 1])
def test_daily_open_ledger(ledger, hours):
    opens, targets = ledger
    closes = opens * 1.5
    days = opens.index
    targets.iloc[1:] = [.1, .3]
    count = 24 // hours
    stamps = pd.date_range(days[1], periods=count+1, freq=f"{hours}h")[1:] + pd.Timedelta(milliseconds=8)
    events = pd.concat([pd.DataFrame(dict(symbol=s, funding_time=stamps, funding_rate=.001,
                                          mark_price=mark)) for s, mark in [("A", 110.), ("B", 40.)]])
    same, midnight = funding_coefficients(closes, events, open_prices=opens)
    # Intraday uses Tuesday's open, as does Wednesday's 00:00:00.008 settlement.
    np.testing.assert_allclose(same.iloc[1], np.array([-.0011, -.0008]) * (count-1))
    np.testing.assert_allclose(midnight.iloc[2], [-.0011, -.0008])
    cfg = RiskConfig(maker_fee=.0002, taker_fee=.0006, taker_share=.25, slippage_bps=4)
    sim = simulate_portfolio(closes, targets, cfg, open_prices=opens, same_coeff=same, midnight_coeff=midnight)
    # A gains 20%, short B earns 10%. Equity grows by 10% before costs.
    rebalance = (.48/1.1 - .1) + (.3 + .18/1.1)
    turnover = np.array([0., .6, rebalance] + [0.]*7)
    np.testing.assert_allclose(sim.turnover, turnover)
    np.testing.assert_allclose(sim.fees, turnover * .0003)
    np.testing.assert_allclose(sim.slippage, turnover * .0004)
    per_event = -.4 * .0011 + .2 * .0008
    expected = np.array([0., .1 + per_event*(count-1), per_event] + [0.]*6) - turnover[:-1]*.0007
    np.testing.assert_allclose(sim.net_returns.iloc[:-1], expected)
    assert pd.isna(sim.net_returns.iloc[-1]) and pd.isna(sim.gross_returns.iloc[-1])
    assert sim.metrics["net_sharpe"] == pytest.approx(expected.mean()/expected.std(ddof=1)*np.sqrt(365))
    assert sim.equity.iloc[-1] == pytest.approx(cfg.portfolio_value * (1+expected).prod())
    assert sim.funding_cashflow.iloc[2] == pytest.approx(sim.equity.iloc[1] * per_event)
    close = simulate_portfolio(closes, targets, RiskConfig(activation="next_close"), open_prices=opens)
    assert close.weights.A.iloc[:4].tolist() == [0., 0., .4, .1]
    assert sim.weights.A.iloc[:4].tolist() == [0., .4, .1, .1]


@pytest.mark.parametrize("bad_mark", [0., -1., np.inf])
def test_invalid_post_eligibility_mark_rejected(ledger, bad_mark):
    opens, _ = ledger
    events = pd.DataFrame(dict(symbol="A", funding_time=opens.index[:2]+pd.Timedelta(hours=8),
                               funding_rate=.001, mark_price=[100., bad_mark]))
    with pytest.raises(ValueError, match="mark prices"):
        funding_coefficients(opens, events, open_prices=opens)


def test_weekly_drifts_until_next_scheduled_execution(ledger):
    opens, targets = ledger
    drift = np.array([.48, -.18])/1.1
    trade = np.abs(drift - [.4, -.2]).sum()
    for period, reset in [("daily", 2), ("weekly", 8)]:
        sim = simulate_portfolio(opens, targets, RiskConfig(rebalance=period), open_prices=opens)
        expected = np.zeros(10)
        expected[[1, reset]] = [.6, trade]
        np.testing.assert_allclose(sim.turnover, expected, atol=1e-15)
        np.testing.assert_allclose(sim.weights.iloc[reset], [.4, -.2])
        if period == "weekly":
            np.testing.assert_allclose(sim.weights.iloc[2:8], np.tile(drift, (6, 1)))


def test_buffer_holds_drift_inside_band(ledger):
    opens, targets = ledger
    returns = opens.shift(-1)/opens - 1
    held, trades = apply_trade_buffer(targets, returns, buffer_width=.05)
    _, full = apply_trade_buffer(targets, returns, buffer_width=0.)
    # A drifts within the band, B trades back to the nearest edge.
    np.testing.assert_allclose(held.iloc[2], [.35*1.2/1.085, -.15])
    assert trades.A.iloc[2] == 0.
    assert trades.B.iloc[2] == pytest.approx(-.15 + .135/1.085)
    assert trades.abs().sum().sum() < full.abs().sum().sum()


def test_crash_precedes_delisting(ledger):
    opens, targets = ledger
    opens["A"] = [100., 100., 10.] + [np.nan]*7
    opens["B"] = 50.
    tradable = opens.notna()
    tradable.loc[opens.index[2]:, "A"] = False
    sim = simulate_portfolio(opens, targets, RiskConfig(rebalance="weekly"),
                             open_prices=opens, tradable=tradable)
    assert sim.gross_returns.iloc[1] == pytest.approx(-.36)
    assert sim.weights.A.iloc[2:].eq(0).all()
    assert sim.turnover.iloc[2] == pytest.approx(.04/.64)


def test_listing_warmup_and_post_scaling_neutrality(market):
    close, _, volume, _ = market
    close.loc[close.index[:200], "HYPEUSDT"] = np.nan
    returns = close.pct_change(fill_method=None)
    vol = close.apply(causal_volatility, lookback=60)
    assert vol.HYPEUSDT.iloc[:260].isna().all() and vol.HYPEUSDT.iloc[260] > 0
    rules = study.components(close, 60)
    assert np.isnan(rules[:260, -1]).all() and np.isfinite(rules[260, -1, 0])
    for gold in ("PAXGUSDT", "XAUTUSDT"):
        close[gold], volume[gold] = 100., 1e10
    members = build_pit_liquidity_universe(close, volume)
    # One gold contract. PAXG waits for 90 of its own closes and XAUT never joins.
    assert members.PAXGUSDT.idxmax() == pd.Timestamp("2022-04-01") and not members.XAUTUSDT.any()
    beta = rolling_betas(returns)
    weights = study.fast_risk_unit(np.sign(returns), returns, vol, .25, 60, dollar_neutral=True,
                                  beta_neutral=True, betas=beta, tradable=members)
    assert weights.abs().sum(axis=1).max() > 0
    assert weights.sum(axis=1).abs().max() < 1e-12
    assert (weights*beta).sum(axis=1).abs().max() < 1e-10


def test_c2_pooled_scores_ignore_future_listings():
    dates = pd.date_range("2022-01-01", periods=400)
    rng = np.random.default_rng(45)
    returns = rng.normal(.004, .01, (400, 10))
    raw = rng.normal([2, 1, -1, -2, -3], 1, (400, 10, 5))
    returns[:375, 3:] = np.nan
    raw[:375, 3:] = np.nan
    for columns in (3, 10):
        args = (raw[:, :columns], returns[:, :columns], dates, "quarterly")
        momentum = study.calibration_path(*args, .1, .75, 1)[1][-1]
        channel = breakout.parameter_path(*args, fixed_scalars=False, fit_weights=True,
                                          shrink=.1, weight_cap=.75)[1][-1]
        fitted = np.stack([momentum, channel])
        assert (fitted[:, 0] > fitted[:, 2]).all() and (fitted[:, 0] > .2).all()
        if columns == 3:
            reference = fitted
        else:
            np.testing.assert_allclose(fitted, reference, atol=1e-14)


@pytest.mark.parametrize("measured", [None, (48.2, 22.0, 12.0, 7.3, 4.9)])
def test_c3_frozen_parameters_still_refresh_cost_eligibility(market, measured):
    close = market[0][["BTCUSDT", "ETHUSDT"]].copy()
    close.loc[:"2022-12-31", "ETHUSDT"] = np.nan
    maker = pd.Series(.0002, index=close.columns)
    def path(basis):
        return breakout.eligibility_path(close, maker, 3*maker, taker_share=.25,
                                         slippage_bps=4, risk_window=60, schedule="frozen",
                                         turnover=measured, turnover_basis=basis)

    with pytest.raises(ValueError, match="turnover_basis"):
        path("unknown")
    activation = close.index.get_loc("2023-04-02")
    vol = close.ETHUSDT.loc[:"2023-03-31"].pct_change(fill_method=None).tail(60).std()*np.sqrt(365)
    costs = []
    for basis, sides in [("one_way", 1), ("round_trip", 2)]:
        eligible, records = path(basis)
        assert not eligible[:activation, 1].any() and eligible[activation, 1].any()
        rows = [r for r in records if r["symbol"] == "ETHUSDT" and r["activation_timestamp"] == close.index[activation]]
        assert len(rows) == 5
        costs.append(np.array([r["cost_per_trade_sr"] for r in rows]))
        for i, row in enumerate(rows):
            turnover = measured[i] if measured else [74.7, 35.1, 17.4, 8.7, 4.2][i]*365/256
            assert row["cost_per_trade_sr"] == pytest.approx(sides*.0007/vol)
            assert row["expected_turnover"] == pytest.approx(turnover)
            assert eligible[activation, 1, i] == (turnover <= .15*vol/(sides*.0007))
    np.testing.assert_array_equal(costs[1], 2*costs[0])


def test_legacy_signal_size_and_annual_sharpe():
    import portfolio_strategy as legacy
    from reoptimize_all import _deflated_sharpe
    price = pd.Series([100., 101., 104., 100., 102., 108.])
    signal = legacy.get_signal(price, pd.Series([np.nan, 30., -30.]), None, 1.)
    np.testing.assert_equal(signal.to_numpy(), [np.nan, 20., -20.])
    units, _ = legacy._position_size_from_forecast(price, pd.Series(10., index=price.index),
                                                   portfolio_value=1000., target_vol_annual=.2,
                                                   data_frequency="1d", vol_lookback=4)
    assert units.iloc[:2].eq(0).all() and units.iloc[2] > 0
    expected = 2 - NormalDist().inv_cdf(.99)*np.sqrt((365 + 2)/729)
    assert _deflated_sharpe(2, 100, 730) == pytest.approx(expected)


@pytest.mark.parametrize("family", ["momentum", "breakout"])
def test_disjoint_calibration_sample(tmp_path, market, monkeypatch, family):
    import calibrate_forecasts as calibration
    prices = market[0]
    path = tmp_path / "prices.pkl"
    prices.to_pickle(path)
    monkeypatch.setattr(calibration, "settings", SimpleNamespace(momentum_price_data_path=path,
                                                                breakout_price_data_path=path))
    seen = []

    def capture(frame, rules, **kwargs):
        seen.append(frame.index)
        return dict.fromkeys(rules, 1.)

    fn = "_calibrate_ewmac_scalars" if family == "momentum" else "_calibrate_breakout_scalars"
    monkeypatch.setattr(calibration.ro, fn, capture)
    args = SimpleNamespace(oos_fraction=0., oos_periods=100, ewmac_span_mode="native", vol_lookback_momentum=60)
    for mode in ("ewmac", "breakout"):
        for key, value in dict(scalar_mode="calibrated", dm_mode="fixed", dm_weighting="equal",
                               dm_fixed=1., dm_cap=2.).items():
            setattr(args, f"{mode}_{key}", value)
    getattr(calibration, "_calibrate_" + family)(args)
    pd.testing.assert_index_equal(seen[0], prices.index[:-100])


def test_intraday_costs_and_batch_fee_endpoints():
    dates = pd.date_range("2024-01-01", periods=4, tz="UTC")
    rates = pd.Series([.01, .02, -.01, .005, .006, .007],
                      index=pd.date_range(dates[0]+pd.Timedelta(hours=8), periods=6, freq="8h"))
    costs = calculate_costs(pd.Series(100., index=dates), commission=CommissionRate("BTCUSDT", 0, 0, "test"),
                            config=BacktestCostConfig(), funding_rates=rates)
    np.testing.assert_allclose(costs.funding, [0., 2., 1.8, 0.])
    unit = np.array([[1.], [-1.], [.5], [0.]])
    zero = np.zeros_like(unit)
    for share, rate in [(0, .0001), (.25, .0002), (1, .0005)]:
        _, net, turnover = simulate_search_batch(unit, dates, zero, zero, zero, np.array([.0001]),
                                                np.array([.0005]), rebalance="daily", taker_share=share,
                                                slippage_bps=0)
        assert turnover.sum() > 0
        np.testing.assert_allclose(net, -turnover*rate)


def test_one_way_position_sign_and_empty_book():
    from trading_bot import gen_ls_frame
    rows = [dict(symbol=s, positionSide="BOTH", positionAmt=str(n), notional=str(10*n),
                 unRealizedProfit="0") for s, n in [("ETHUSDT", -2), ("SOLUSDT", 1)]]
    frame = gen_ls_frame(rows, posit_frame=True)
    assert dict(zip(frame.symbol, frame.positionSide)) == {"ETHUSDT": "SHORT", "SOLUSDT": "LONG"}
    assert gen_ls_frame([], posit_frame=True).empty
    assert all(len(side) == 1 for side in gen_ls_frame([]))
