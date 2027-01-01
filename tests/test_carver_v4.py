"""Offline methodology, causality, accounting and telemetry regression tests."""
import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from momo_bot.execution_telemetry import ExecutionTelemetryStore
from momo_bot.research import carver_v4 as v
from momo_bot.research.pairs import simulate_pairs_portfolio
from scripts.execute_full_crypto_study import funding_coefficients
from scripts.phase5 import Market, ROOT, MULTI_DIR


def equal(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-12)


def test_tables():
    for family, keys, scales, turnover, fdm in [
        ("ewmac", [(2, 8), (4, 16), (8, 32), (16, 64), (32, 128), (64, 256)],
         [12.1, 8.53, 5.95, 4.1, 2.79, 1.91], [98.5, 50.2, 25.4, 13.2, 7.6, 5.2],
         [1, 1.03, 1.08, 1.13, 1.19, 1.26]),
        ("breakout", [10, 20, 40, 80, 160, 320],
         [.60, .67, .70, .73, .74, .74], [74.7, 35.1, 17.4, 8.7, 4.2, 2.0],
         [1, 1.07, 1.10, 1.17, 1.24, 1.33]),
        ("xs", [5, 10, 20, 40, 80, 160],
         [56.1, 79, 108.5, 153.5, 217.1, 296.8], [120.1, 80.6, 35.5, 17.4, 8.5, 4.1],
         [1, 1.11, 1.21, 1.30, 1.40, 1.49]),
    ]:
        assert getattr(v, family.upper()+"_SCALARS") == dict(zip(keys, scales))
        assert v.TURNOVER[family] == dict(zip(keys, turnover))
        assert v.FDM[family] == dict(enumerate(fdm, 1))
    assert v.DEFAULT_XS_HORIZONS == (10, 20, 40, 80, 160)
    assert v.turnover_per_365(256) == 365


def test_eligibility_and_adv(market):
    close = market[0]
    vol = close*0 + 1/np.sqrt(365)
    adv = pd.DataFrame([[np.nan, 49e6, 50e6, 499e6, 500e6]])
    equal(v.compute_tiered_slippage_bps(adv), [[12, 12, 5, 5, 2]])
    for family, table in v.TURNOVER.items():
        for rule, turnover in table.items():
            maturity = rule[1] if isinstance(rule, tuple) else rule - int(family == "breakout")
            cost = .10/v.turnover_per_365(turnover)
            def screen(basis):
                return v.compute_rule_eligibility(close, vol, family, fee_rate=cost, slippage_bps=0,
                                                  turnover_basis=basis)[rule]
            one = screen("one_way")
            assert not one.iloc[:maturity].any().any() and one.iloc[maturity:].all().all()
            assert not screen("round_trip").any().any()
    slip = close*0
    slip.iloc[20:] = 100
    for schedule, day in [("daily", 20), ("quarterly", 90)]:
        live = v.compute_rule_eligibility(close, vol, "breakout", schedule=schedule, slippage_bps=slip)[10]
        assert live.iloc[day-1].all() and not live.iloc[day].any()
    with pytest.raises(ValueError):
        v.compute_rule_eligibility(close, vol, "xs", turnover_basis="bad")


def pipeline(close, volume):
    pit = close.notna()
    pit.iloc[:150, 1] = False
    pit.iloc[250:300, 2] = False
    ret = close.pct_change(fill_method=None)
    vol = v.compute_blended_volatility(ret, pit)
    slip = v.compute_tiered_slippage_bps(volume)
    masks = {f: v.compute_rule_eligibility(close, vol, f, active_pit=pit, slippage_bps=slip)
             for f in v.TURNOVER}
    families = dict(ewmac=v.compute_ewmac_forecasts(close, vol), breakout=v.compute_breakout_forecasts(close))
    yield vol
    yield slip
    for group in [*masks.values(), *families.values()]:
        yield from group.values()
    for rho in (.5, "expanding", "rolling"):
        combined, diag = v.combine_forecasts_hierarchical(families, eligibility=masks, correlation=rho)
        yield combined
        yield diag
    prices = v.compute_normalized_prices(ret, vol, pit)
    yield from prices
    yield v.compute_strategy18_index_forecast(prices.index_price)
    yield v.compute_strategy19_xs_forecasts(prices.relative_prices, pit)
    xs = v.compute_strategy19_xs_forecasts(prices.relative_prices, pit, eligibility=masks["xs"], demean=True)
    trend = v.compute_continuous_demeaned_xs(combined, pit)
    for x in (xs, trend):
        equal(x.sum(axis=1), 0)
        assert 0 < x.abs().max().max() <= 20
        yield x
    yield v.apply_final_layer_buffer(xs/100, pit, avg_abs_weight=vol, vol_multiplier=1+vol.mean(axis=1).fillna(0),
                                     xs_net_deadband=.05, forward_returns=ret.shift(-1))


def test_prefix(market):
    close, _, volume, _ = market
    close.iloc[:112, -1] = np.nan
    for full, prefix in zip(pipeline(close, volume), pipeline(close.iloc[:485], volume.iloc[:485]), strict=True):
        equal(full.iloc[:485], prefix)


def test_dynamic_subset_and_caps():
    x = pd.DataFrame([10., 10., 100.])
    y = pd.DataFrame([np.nan, 10., 10.])
    f, diag = v.combine_forecasts_hierarchical(
        {"ewmac": {(2, 8): x, (4, 16): y}, "breakout": {10: y}},
        weights={"ewmac": .75, "breakout": .25}, correlation=.5)
    equal(f[0], [10, (10.3*.75+2.5)/np.sqrt(.8125), (20*.75+2.5)/np.sqrt(.8125)])
    equal(diag.ewmac, [10, 10.3, 20])


def test_length_subsets(market):
    spans = {"fast_2": (0, 2), "mid_3": (1, 4), "med_slow_3": (2, 5), "ex_fast_4": (1, 5),
             "ex_fast_5": (1, 6), "classic_5": (0, 5), "full_6": (0, 6)}
    c = market[0]
    for family, rules, lengths, subsets in (
        ("ewmac", v.compute_ewmac_forecasts(c, c*0+.02), v.EWMAC_SPEEDS, v.EWMAC_LENGTH_SUBSETS),
        ("breakout", v.compute_breakout_forecasts(c), v.BREAKOUT_HORIZONS, v.BREAKOUT_LENGTH_SUBSETS),
    ):
        assert subsets == {name: lengths[i:j] for name, (i, j) in spans.items()}
        for name, expected in subsets.items():
            selected = v.select_forecast_subset(rules, family, name)
            assert tuple(selected) == expected and all(selected[k] is rules[k] for k in expected)
            assert v.combine_forecasts_hierarchical({family: selected})[0].notna().any().all()
    with pytest.raises(ValueError):
        v.select_forecast_subset(rules, "breakout", "unknown")


def test_no_level_jump_and_prior_vol():
    close = pd.DataFrame({"A": [100., 102., 102., 102., 102.], "B": [np.nan, 1e9, 1e9, 1e9, 1e9]})
    pit = close.notna()
    pit.iloc[[1, 4], 1] = False
    sigma = close*0+.01
    sigma.iloc[1, 0] = .9
    p = v.compute_normalized_prices(close.pct_change(fill_method=None), sigma, pit)
    equal(p.index_price, [0, 2, 2, 2, 2])
    equal(p.relative_prices.A.dropna(), 0)
    equal(p.relative_prices.B.dropna(), 0)


def test_buffer_controls():
    x = pd.DataFrame({"a": [1., 1., 1., 0., 0., 1.]})
    live = x.notna()
    live.iloc[-1] = False
    forced = x.eq(0)
    forced.iloc[3] = False
    out = v.apply_final_layer_buffer(x, live, avg_abs_weight=x*0+1, forced_exit=forced,
                                     vol_multiplier=pd.Series([1, 1.1, 1.2, 1, 1, 1]))
    equal(out.a, [.9, .9, 1.08, .1, 0, 0])
    xs = pd.DataFrame([[.2, -.17], [.2, -.1]])
    equal(v.apply_final_layer_buffer(xs, xs.notna(), buffer_frac=0, xs_net_deadband=.05),
          [[.2, -.17], [.15, -.15]])


@pytest.mark.parametrize("mode", ["raw_conviction", "daily_normalized", "blended_vol_buffered"])
@pytest.mark.parametrize("hedge", ["dollar_neutral", "vol_ratio"])
def test_pair_prefix_and_hedge(market, mode, hedge):
    c, o = market[:2]
    kw = dict(sizing_mode=mode, hedge_mode=hedge, active_pairs=["ETHBTC"], gross_cap=3)
    w = v.build_isolated_pairs_sleeve(c, o, **kw)
    assert tuple(w) == v.PAIR_SYMBOLS
    equal(w.iloc[:380], v.build_isolated_pairs_sleeve(c.iloc[:380], o.iloc[:380], **kw))
    assert 0 < w.abs().sum(axis=1).max() <= 3+1e-12
    if hedge == "dollar_neutral":
        equal(w.sum(axis=1), 0)
    else:
        c = c[["BTCUSDT", "ETHUSDT"]]
        r = c.pct_change(fill_method=None)
        vol = (v.compute_blended_volatility(r, c.notna()) if mode == "blended_vol_buffered"
               else v.compute_rolling_volatility(r)).shift()
        equal((w*vol).sum(axis=1), 0)


def test_archived_pairs_and_scaling(market):
    c, o = market[:2]
    with pytest.raises(ValueError):
        v.build_isolated_pairs_sleeve(c, o, active_pairs=["DOGEBTC"])
    original = simulate_pairs_portfolio(c, o, pd.DataFrame(), family="divergent_blend", buffer_width=.25)
    equal(v.build_isolated_pairs_sleeve(c, o), original.leg_weights[list(v.PAIR_SYMBOLS)])
    # Drift depends on portfolio growth, so only unbuffered positions scale linearly.
    unbuffered = simulate_pairs_portfolio(c, o, pd.DataFrame(), family="divergent_blend", buffer_width=0)
    for target in (.10, .15, .20, .25):
        equal(v.build_isolated_pairs_sleeve(c, o, vol_target=target, gross_cap=3, buffer_frac=0),
              unbuffered.leg_weights[list(v.PAIR_SYMBOLS)]*target/.15)

def ledger(close, opens):
    m = Market.__new__(Market)
    m.names, m.index, m.c, m.o = list(close), close.index, close, opens
    m.returns = close.pct_change(fill_method=None)
    m.terminal = (opens.notna() & opens.shift(-1).isna() & close.notna()).to_numpy()
    m.terminal[-1] = False
    m.forward = opens.shift(-1).mask(m.terminal, close)/opens-1
    m.r = m.forward.fillna(0).to_numpy()
    m.btc = m.forward.BTCUSDT.to_numpy()
    m.same_full, m.mid_full = close.fillna(0)*0+.001, close.fillna(0)*0-.002
    m.same, m.mid = m.same_full.to_numpy(), m.mid_full.to_numpy()
    m.commission = pd.DataFrame({"taker": np.linspace(.0003, .0006, len(m.names))}, index=m.names)
    m.fees = np.tile(m.commission.taker, (len(close), 1))
    m.rows = np.arange(len(close))[:, None]
    m.ids = np.tile(np.arange(len(m.names)), (len(close), 1))
    m.prev = m.ids.copy()
    m.covariance = m._covariance()
    return m


def test_archived_pit_slice():
    path = ROOT/MULTI_DIR/"weights.npz"
    if not path.exists():
        pytest.skip("No local v3 archive")
    names = list(v.PAIR_SYMBOLS)
    d = ROOT/"inputs_pit_v2"
    c, o = [pd.read_parquet(d/f"pit_{kind}_prices.parquet", columns=names).tail(500)
            for kind in ("close", "open")]
    with np.load(path) as saved:
        ids = saved["ids"][-500:]
        panel = np.zeros((500, len(saved["symbols"])+1))
        panel[np.arange(500)[:, None], ids] = saved["three_sleeve_xs_ts_sym_pairs"][-500:]
        w = pd.DataFrame(panel[:, :-1], c.index, saved["symbols"])[names]
    assert w.abs().sum().sum() > 0
    m = ledger(c, o)
    events = pd.read_parquet(d/"pit_funding_events.parquet", filters=[("symbol", "in", names)])
    filtered = events[events.mark_price_source.ne("prelisting_first_mark_not_tradable")]
    m.same_full, m.mid_full = funding_coefficients(c, filtered, open_prices=o)
    m.same, m.mid = m.same_full.to_numpy(), m.mid_full.to_numpy()
    same, boundary = v.build_shifted_funding_coefficients(c, events, exec_prices=o, cutoff_hour=0)
    equal(same, m.same_full)
    equal(boundary, m.mid_full)
    daily = v.dense_account(m, w[names[::-1]], execution_lag=0)
    equal(daily, m.account(w.to_numpy()))
    equal(v.dense_account_at_execution_prices(m, w, o.copy(), cutoff_hour=0,
                                             same_funding=same, boundary_funding=boundary), daily)
    equal(v.dense_account_at_execution_prices(m, w, o, cutoff_hour=0), daily)


@pytest.mark.parametrize("interval", [1, 4, 8])
def test_funding_intervals_and_vwap(interval):
    dates = pd.date_range("2024-01-01", periods=3, tz="UTC")
    c = pd.DataFrame({"BTCUSDT": [80., 90., 100.]}, index=dates)
    vwap = c + 20
    times = pd.date_range(dates[1], periods=24//interval, freq=f"{interval}h")
    events = pd.DataFrame(dict(symbol="BTCUSDT", funding_time=times + pd.Timedelta(milliseconds=2),
                               mark_price=120., funding_rate=-.001, mark_price_source="exchange"))
    excluded = events.iloc[[0]].assign(mark_price_source="prelisting_first_mark_not_tradable")
    raw = pd.concat([events, excluded], ignore_index=True)
    same, boundary = v.build_shifted_funding_coefficients(c, raw, exec_prices=vwap, cutoff_hour=0)
    a, b = funding_coefficients(c, events, open_prices=vwap)
    equal(same, a)
    equal(boundary, b)
    equal(boundary.BTCUSDT, [0, .12/100, 0])
    equal(same.BTCUSDT, [0, (len(times)-1)*.12/110, 0])
    for hour in [1, 5, 23]:
        same, boundary = v.build_shifted_funding_coefficients(c, raw, exec_prices=vwap, cutoff_hour=hour)
        prior = (times.hour <= hour).sum()
        equal(boundary.BTCUSDT, [0, prior*.12/100, 0])
        equal(same.BTCUSDT, [0, (len(times)-prior)*.12/110, 0])


def test_shifted_settlements_and_terminal_exit():
    dates = pd.date_range("2024-01-01", periods=4)
    px = pd.DataFrame({"BTCUSDT": [100., 200., np.nan, np.nan]}, index=dates)
    c = px.copy()
    c.iloc[1] = 180.
    m = ledger(c, px*.9)
    times = dates[1] + pd.to_timedelta([0, 30, 60, 61, 120, 480, 960, 1439, 1440, 1500], unit="min")
    events = pd.DataFrame(dict(symbol="BTCUSDT", funding_time=times, funding_rate=.001,
                               mark_price=[100, 110, 120, 130, 140, 150, 160, 170, 180, 190]))
    same, prior = v.build_shifted_funding_coefficients(c, events, exec_prices=px)
    equal(same.BTCUSDT, [0, -.001*750/200, 0, 0])
    equal(prior.BTCUSDT, [0, -.001*330/100, -.001*370/200, 0])
    w = np.array([[.25], [-.4], [.8], [.8]])
    d = v.dense_account_at_execution_prices(m, w, px, funding_events=events)
    equal(d, v.dense_account_at_execution_prices(m, w, px, same_funding=same, boundary_funding=prior))
    equal(d.gross_return, [.25, .04, 0, np.nan])
    equal(d.terminal_turnover, [0, .36, 0, 0])
    equal(d.funding_return, [0, .25*(-.0033) - .4*(-.00375), 0, 0])
    equal(d.btc_return.iloc[:2], [1, -.1])
    delayed = v.dense_account_at_execution_prices(m, w, px, funding_events=events,
                                                  terminal_prices=c*1.1, execution_lag=1)
    equal(delayed.gross_return, [0, -.0025, 0, np.nan])
    equal(delayed.terminal_turnover, [0, .2475, 0, 0])


def test_shifted_execution_gap_drift_and_prefix():
    dates = pd.date_range("2024-01-01", periods=5)
    o = pd.DataFrame({"BTCUSDT": [100., 110., 110., 110., 110.],
                      "ETHUSDT": 100., "SOLUSDT": 50.}, index=dates)
    px = o[["ETHUSDT", "BTCUSDT"]].copy()
    px.ETHUSDT = [100., np.nan, 150., 150., 150.]
    w = pd.DataFrame({"BTCUSDT": [.5, 0, 0, 0, 0], "ETHUSDT": [.4, -.7, 0, 0, 0],
                      "SOLUSDT": .1}, index=dates)
    events = pd.DataFrame(dict(symbol="ETHUSDT", funding_time=[dates[1]+pd.Timedelta(hours=8), dates[2]],
                               mark_price=120., funding_rate=-.001))

    def run(n):
        m = ledger(o.iloc[:n], o.iloc[:n])
        return v.dense_account_at_execution_prices(m, w, px.iloc[:n], funding_events=events)

    d = run(len(o))
    carried = .4/1.05
    equal(d.terminal_turnover, 0)
    equal(d.gross_exposure, [.9, carried, 0, 0, 0])
    equal(d.gross_return, [.05, carried*.5, 0, 0, np.nan])
    equal(d.turnover, [.9, .55/1.05, carried*1.5/(1+carried*.5), 0, 0])
    equal(d.funding_return, [0, carried*.0012, carried*.0012, 0, 0])
    # The same 08:00 and midnight events bracket a missing VWAP fill.
    m = ledger(o, o)
    same, boundary = v.build_shifted_funding_coefficients(o, events, exec_prices=px.ffill(), cutoff_hour=0)
    equal(v.dense_account_at_execution_prices(m, w, px, cutoff_hour=0, funding_events=events), d)
    equal(v.dense_account_at_execution_prices(m, w, px, cutoff_hour=0,
                                             same_funding=same, boundary_funding=boundary), d)
    for n in range(2, len(o)):
        # A prefix's last forward interval is still unobserved.
        prefix = run(n)
        equal(prefix.iloc[:-1], d.iloc[:n-1])
        equal(prefix.net_exposure, d.net_exposure.iloc[:n])
    # Phase 5 deliberately liquidates the bar preceding a hole in daily opens.
    m = ledger(o, px.reindex_like(o))
    equal(v.dense_account_at_execution_prices(m, w, m.o.copy(), cutoff_hour=0),
          v.dense_account(m, w, execution_lag=0))
    equal(v.dense_account_at_execution_prices(m, w, m.o, cutoff_hour=0).terminal_turnover.iloc[0], .4)


def test_shifted_pairs_execution(market):
    c, o, _, events = market
    px = o.copy()
    px.iloc[1::2, 1] *= 1.08
    w = v.build_isolated_pairs_sleeve(c, px, hedge_mode="vol_ratio")
    assert tuple(w) == v.PAIR_SYMBOLS
    assert not np.allclose(w, v.build_isolated_pairs_sleeve(c, o, hedge_mode="vol_ratio"))
    revised = c.copy()
    revised.iloc[450:] *= 1.3
    equal(w.iloc[:451], v.build_isolated_pairs_sleeve(revised, px, hedge_mode="vol_ratio").iloc[:451])
    d = v.dense_account_at_execution_prices(ledger(c, o), w, px, funding_events=events)
    equal(d.gross_return.iloc[:-1], (w*(px.shift(-1)/px-1)).sum(axis=1).iloc[:-1])
    equal(d.net_exposure, w.sum(axis=1))


def test_funding_input_validation(market):
    c, o, _, events = market
    m = ledger(c, o)
    for invalid in (-1, 24, 1.5, True):
        with pytest.raises(ValueError, match="cutoff_hour"):
            v.build_shifted_funding_coefficients(c, events, exec_prices=o, cutoff_hour=invalid)
    with pytest.raises(ValueError, match="both"):
        v.dense_account_at_execution_prices(m, o*0, o, same_funding=o)
    events.loc[0, "mark_price"] = np.nan
    v.build_shifted_funding_coefficients(c, events, exec_prices=o)
    events.loc[len(events)-1, "mark_price"] = 0.
    with pytest.raises(ValueError, match="post-eligibility"):
        v.build_shifted_funding_coefficients(c, events, exec_prices=o)


def test_gap_terminal_and_funding():
    o = pd.DataFrame({"BTCUSDT": [100., 100., np.nan, 100., 100., np.nan, np.nan],
                      "ETHUSDT": [100., np.nan, 100., 100., 100., 100., 100.]},
                     index=pd.date_range("2022-01-01", periods=7))
    c = o.copy()
    c.iloc[1, 0] = np.nan  # carry, no terminal mark
    c.iloc[4, 0] = 110.
    m = ledger(c, o)
    w = c.fillna(0)*0
    w.iloc[0] = [.5, .8]
    w.iloc[3, 0] = .3
    slip = w*0+2.
    slip.iloc[3, 0] = 12.
    d = v.dense_account(m, w, slippage_bps=slip)
    equal(d, v.dense_account(m, w.to_numpy(), slippage_bps=slip.to_numpy()))
    equal(d.gross_exposure, [0, .5, .5, 0, .3, 0, 0])
    equal(d.turnover, [0, .5, 0, .5, .63, 0, 0])
    equal(d.terminal_turnover.iloc[4], .33)
    equal(d.funding_return, [0, .0005, -.0005, -.001, .0003, 0, 0])
    equal(d.fees, d.turnover*.0003)
    equal(d.slippage, d.turnover*slip.BTCUSDT/1e4)
    equal(d.gross_return.iloc[4], .03)


def test_metrics_and_paired_bootstrap(market):
    c, o = market[:2]
    d = v.dense_account(ledger(c, o), c*0+.1)
    metrics = v.compute_carver_risk_metrics(d, gross_cap=.6)
    assert 99 < metrics["pct_at_cap"] < 100
    equal(metrics["fee_drag"], d.fees.iloc[:-1].mean()*365)
    equal(metrics["ann_vol"], d.net_return.std()*np.sqrt(365))
    x = d.net_return.iloc[:100]
    assert v.paired_bootstrap_sharpe_diff(x, x) == dict(delta=0., low=0., high=0.)


def test_execution_telemetry(tmp_path):
    db, mirror = tmp_path/"events.db", tmp_path/"mirror.jsonl"
    store = ExecutionTelemetryStore(db, mirror)
    ts = "2026-01-01T00:00:00Z"
    fields = dict(symbol="BTCUSDT", target_qty=2, filled_qty=1, signal_close_ts=ts, signal_close_price=99,
                  midnight_open_ts=ts, midnight_open_price=100, submit_ts=ts, submit_mid_price=101,
                  fill_ts=ts, vwap_fill_price=102, fee_bps=5)
    for side, strategy, tier in [(1, "ts", "high"), (-1, "xs", "low")]:
        row = store.log_execution(**fields, strategy_id=strategy, side=side, adv_tier=tier, event_id=strategy)
        equal(row["latency_drift_bps"], side*100)
        equal(row["execution_shortfall_bps"], side*1e4/101)
        equal(row["total_slippage_bps"], side*200)
    with pytest.raises(sqlite3.IntegrityError):
        store.log_execution(**fields, strategy_id="xs", side=1, adv_tier="low", event_id="xs")
    with pytest.raises(ValueError):
        store.log_execution(**fields, strategy_id="xs", side=0, adv_tier="low")
    saved = ExecutionTelemetryStore(db)
    assert saved.load_records() == [json.loads(line) for line in mirror.read_text().splitlines()]
    assert saved.load_records(strategy_id="xs") == [row]
    summary = saved.summarize()
    assert summary["overall"]["total_slippage_bps"] == dict(mean=0., median=0., p95=180.)
    assert summary["by_strategy_id"]["ts"]["latency_drift_bps"]["mean"] == 100.
    assert summary["by_adv_tier"]["low"]["fee_bps"]["median"] == 5.
