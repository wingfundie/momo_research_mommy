"""Regression tests for the read-only Strategy A reporting layer."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
import sqlite3
import timeit

import numpy as np
import pandas as pd
import pytest

from momo_bot import xsec20 as live
from momo_bot.analytics import SnapshotAnalytics, get_analytics
from momo_bot.config import load_settings
from momo_bot.execution_telemetry import BENCHMARK_COLUMNS, ExecutionTelemetryStore, load_records_readonly
from momo_bot.research import carver_v4 as v


def test_freeze_is_persistent_by_configuration(tmp_path, monkeypatch):
    monkeypatch.delenv("MOMO_CONFIG_FROZEN_AT", raising=False)
    monkeypatch.setattr(live, "settings", load_settings())
    assert live.settings.config_frozen_at is None
    service = live.XSec20Service(root=tmp_path)
    early, late = pd.Timestamp("2026-06-01"), pd.Timestamp("2026-06-21")
    assert service._freeze_date(early) == "2026-06-01"
    path = service.cache_dir / "forward_tracking.json"
    saved = path.read_bytes()
    cfg = live.CONFIG_ID
    assert live.XSec20Service(root=tmp_path)._freeze_date(late) == "2026-06-01"
    assert path.read_bytes() == saved
    with monkeypatch.context() as patch:
        patch.setattr(live, "CONFIG_ID", "second")
        assert service._freeze_date(late) == "2026-06-21"
    monkeypatch.setenv("MOMO_CONFIG_FROZEN_AT", "2026-05-01")
    monkeypatch.setattr(live, "settings", load_settings())
    monkeypatch.delenv("MOMO_CONFIG_FROZEN_AT_FORCE", raising=False)
    with pytest.raises(ValueError, match="Backdating"):
        service._freeze_date(late)
    assert json.loads(path.read_text())[cfg]["frozen_at"] == "2026-06-01"
    monkeypatch.setenv("MOMO_CONFIG_FROZEN_AT_FORCE", "1")
    assert service._freeze_date(late) == "2026-05-01"
    records = json.loads(path.read_text())
    assert records[cfg]["initial_cutoff"] == "2026-06-01"
    assert records[cfg]["config_id"] == cfg
    assert pd.Timestamp(records[cfg]["recorded_at_utc"]).tz is not None
    assert records["second"]["frozen_at"] == "2026-06-21"
    monkeypatch.setattr(live, "settings", replace(live.settings, config_frozen_at=None))
    assert service._freeze_date(late) == "2026-05-01"


@pytest.mark.parametrize("n,status", [(0, "tracking"), (1, "tracking"), (2, "early"), (29, "early"), (30, "active")])
def test_disjoint_research_and_settled_forward(n, status):
    days = pd.date_range("2021-12-29", "2027-01-31")
    daily = pd.DataFrame(dict(net_return=np.sin(np.arange(len(days))) / 100, turnover=.1), index=days)
    freeze = pd.Timestamp("2026-12-31")
    cutoff = freeze + pd.Timedelta(days=n+1)
    daily.loc[cutoff, "net_return"] = np.nan
    periods = live.research_periods(daily, "2026-12-31", cutoff)
    assert [p["observations"] for p in periods.values()] == [1096, 365, 365, n, 1826+n]
    assert periods["design"]["end"] < periods["confirmation_2025"]["start"]
    assert periods["confirmation_2025"]["end"] < periods["holdout_2026"]["start"]
    assert periods["full_research"]["role"] == "aggregate"
    forward = periods["forward"]
    assert forward["status"] == status
    if n:
        assert periods["holdout_2026"]["end"] < forward["start"]
        assert forward["end"] == str((cutoff - pd.Timedelta(days=1)).date())
        assert forward["annual_turnover"] == pytest.approx(36.5)
        assert forward["cumulative_return"] == pytest.approx((1+daily.loc["2027":cutoff, "net_return"]).prod()-1)
    else:
        assert forward["start"] is forward["end"] is forward["net_sharpe"] is None
    json.dumps(periods, allow_nan=False)
    inside = live.research_periods(daily, "2026-11-30", freeze)
    assert inside["holdout_2026"]["end"] == "2026-11-30"
    assert inside["forward"]["start"] == "2026-12-01"


def test_readonly_legacy_schema_and_benchmark_migration(tmp_path):
    path = tmp_path / "fills #1.db"
    assert ExecutionTelemetryStore(path, readonly=True).summarize()["overall"]["count"] == 0
    assert not path.exists()
    ts = "2026-03-01T00:00:00Z"
    kwargs = dict(strategy_id="strategy-a", symbol="BTCUSDT", side=-1, target_qty=2, filled_qty=1,
                  signal_close_ts=ts, signal_close_price=98, midnight_open_ts=ts, midnight_open_price=100,
                  submit_ts=ts, submit_mid_price=103, fill_ts=ts, vwap_fill_price=104, fee_bps=5, adv_tier="high")
    store = ExecutionTelemetryStore(path)
    row = store.log_execution(**kwargs)
    assert row["benchmark_open_ts"] == row["midnight_open_ts"]
    assert row["midnight_to_benchmark_bps"] == 0
    assert row["benchmark_drift_bps"] == row["latency_drift_bps"] == -300
    with sqlite3.connect(path) as db:
        for column in BENCHMARK_COLUMNS:
            db.execute(f"ALTER TABLE executions DROP COLUMN {column}")
    db.close()
    before = path.read_bytes(), path.stat().st_mtime_ns
    reader = ExecutionTelemetryStore(path, readonly=True)
    assert reader.summarize()["overall"]["benchmark_shortfall_bps"]["mean"] == -400
    assert load_records_readonly(path)[0]["execution_basis"] == "0000utc"
    with pytest.raises(PermissionError):
        reader.log_execution(**kwargs)
    assert before == (path.read_bytes(), path.stat().st_mtime_ns)
    migrated = ExecutionTelemetryStore(path)
    assert migrated.load_records()[0]["benchmark_drift_bps"] == -300
    row = migrated.log_execution(**kwargs, benchmark_open_price=102, benchmark_open_ts="2026-03-01T01:00:00Z")
    assert row["execution_basis"] == "0100utc"
    assert row["midnight_to_benchmark_bps"] == -200
    assert row["benchmark_drift_bps"] == pytest.approx(-1e4/102)
    assert row["benchmark_shortfall_bps"] == pytest.approx(-2e4/102)
    assert row["execution_shortfall_bps"] == pytest.approx(-1e4/103)
    assert row["total_slippage_bps"] == -400
    assert reader.summarize()["by_strategy_id"]["strategy-a"]["benchmark_drift_bps"]["mean"] == pytest.approx(
        (-300 - 1e4/102)/2)
    with pytest.raises(ValueError):
        migrated.log_execution(**kwargs, benchmark_open_price=0)


@pytest.fixture
def built(tmp_path, market, write_inputs, monkeypatch):
    close, opens, volume, events = market
    inputs = write_inputs(tmp_path, *market)
    opens.loc[close.index[-1] + pd.Timedelta(days=1)] = close.iloc[-1] * 1.002
    opens.to_parquet(inputs / "portfolio_exec_0100utc.parquet")
    monkeypatch.setattr(live, "settings", replace(live.settings, config_frozen_at=None))
    service = live.XSec20Service(root=tmp_path)
    return service, service.build_snapshot()


def test_sidecar_alignment_and_snapshot_caches(built, market):
    service, snapshot = built
    cached = service._load_cached()
    assert cached.manifest["schema_version"] == 3 and cached.manifest["research_periods_disjoint"]
    assert cached.manifest["config_frozen_at"] == str(snapshot.data_cutoff.date())
    assert cached.manifest["research_periods"]["forward"]["observations"] == 0
    assert (service.cache_dir / "forward_tracking.json").exists()
    diag = snapshot.diagnostics["horizon_diagnostics"]
    pd.testing.assert_frame_equal(diag, cached.diagnostics["horizon_diagnostics"])
    assert diag.index.equals(cached.ticker_history.index)
    assert diag.fc_20.dtype == np.float32 and diag.el_80.dtype == bool
    close = market[0]
    sigma = v.compute_blended_volatility(close.pct_change(fill_method=None), close.notna())
    rules = v.compute_breakout_forecasts(close)
    eligible = v.compute_rule_eligibility(close, sigma, "breakout", active_pit=close.notna())
    for h in live.HORIZONS:
        np.testing.assert_allclose(diag[f"fc_{h}"].unstack().reindex_like(close), rules[h], rtol=1e-6)
        np.testing.assert_array_equal(diag[f"el_{h}"].unstack().reindex_like(close), eligible[h])
        np.testing.assert_array_equal(diag[f"el_{h}"], (diag.history_days >= h) & (diag[f"cost_sr_{h}"] <= .13))
    np.testing.assert_allclose(diag.gross_contrib + diag.funding_contrib - diag.cost_contrib,
                               snapshot.ticker_history.contribution, atol=1e-8)
    latest = cached.latest
    latest["price"] = -1
    assert cached.latest.price.min() > 0
    first = cached.ticker("ETH")
    first["price"] = -1
    assert cached.ticker("ETH").price.min() > 0
    changed = replace(cached, ticker_history=cached.ticker_history.assign(price=45.))
    assert changed.latest.price.eq(45).all() and changed.ticker("ETH").price.eq(45).all()
    assert get_analytics(changed) is not get_analytics(cached)
    with pytest.raises(KeyError):
        changed.ticker("UNKNOWN")
    (service.cache_dir / "horizon_diagnostics.parquet").unlink()
    assert not service._load_cached().diagnostics


def test_mtime_caches(tmp_path, monkeypatch):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    mappings = inputs / "symbol_mappings.csv"
    metadata = inputs / "coingecko_asset_metadata.json"
    coverage = inputs / "refresh_coverage.json"
    mappings.write_text("binance_symbol,provider_id\nBTCUSDT,btc\n")
    metadata.write_text('{"btc":{"categories":["Layer 1"]}}')
    coverage.write_text('{"status":"complete"}')
    service = live.XSec20Service(root=tmp_path)
    assert service.sector_symbols("l1") == {"BTCUSDT"}
    assert service._coverage_complete()
    with monkeypatch.context() as patch:
        patch.setattr(json, "loads", lambda *_: pytest.fail("unnecessary parse"))
        assert service.sector_symbols("l1") == {"BTCUSDT"}
        assert service._coverage_complete()

    def update(path, value):
        stamp = path.stat().st_mtime_ns + 2_000_000_000
        path.write_text(value)
        os.utime(path, ns=(stamp, stamp))
    update(metadata, '{"btc":{"categories":["Meme"]}}')
    assert service.sector_symbols("meme") == {"BTCUSDT"}
    update(mappings, "binance_symbol,provider_id\nALTUSDT,btc\n")
    assert service.sector_symbols("meme") == {"ALTUSDT"}
    update(coverage, '{"status":"partial"}')
    assert not service._coverage_complete()


@pytest.mark.parametrize("with_sidecar", [False, True])
def test_full_and_legacy_analytics(built, with_sidecar):
    _, snap = built
    if not with_sidecar:
        # Same minimal columns as the offline Telegram command fixture.
        snap = live.XSecSnapshot(
            dict(data_cutoff=snap.manifest["data_cutoff"], portfolio_value=100000.),
            snap.ticker_history, snap.portfolio[["net_return", "sleeve_ts_return", "sleeve_xs_return"]],
            snap.standalone_sr, snap.isolated_pairs.drop(columns=["alt_return", "btc_return", "net_return",
                                                                 "sleeve_net_return"]))
    a = get_analytics(snap)
    assert get_analytics(snap) is a
    eth = snap.ticker("ETH")
    daily = eth.standalone_return.tail(60)
    assert a.standalone_sharpe(60)["ETHUSDT"] == pytest.approx(daily.mean()/daily.std()*np.sqrt(365))
    assert a.standalone_sharpe(29).isna().all()
    why = a.why_ticker("eth")
    assert why["target_weight"] == pytest.approx(why["xs_weight"] + why["ts_weight"])
    assert why["xs_universe_mean"] == pytest.approx(snap.latest.ts_forecast.mean())
    assert why["date"] == eth.index[-1]
    speed = a.speeds_ticker("ETH", 60)
    assert len(speed["history_df"]) == 60 and len(speed["horizons"]) == 5
    assert speed["forecast"] == why["ts_forecast"]
    assert speed["fdm"] == pytest.approx(why["fdm"])
    eligible = a.eligibility_ticker("ETH")
    assert eligible["active_count"] == why["eligible_horizons_count"]
    assert a.eligibility_universe()["counts"][320] == 6
    perf = a.speeds_performance(365)
    assert perf["correlation_matrix"].shape == (5, 5)
    for row in perf["horizons"]:
        assert row["annual_turnover"] > 0 and row["cost_drag_ann"] > 0
        without = perf["daily_returns"].dropna().drop(columns=row["horizon"]).mean(axis=1)
        assert row["marginal_sharpe_delta"] == pytest.approx(perf["composite_sharpe"] - live._sharpe(without))
    assert len(a.conflicts()["scatter"]) == 6
    for mode in ("summary", "ticker", "strategy", "sector", "single_ticker", "drawdown"):
        result = a.attribution(mode, "ETH", 90)
        table = result["tickers"]
        assert table.portfolio_contribution.sum() == pytest.approx(result["strategy"]["Netted Total"])
        assert table.risk_contribution_pct.sum() == pytest.approx(100)
        assert table.contribution_usd.sum() == pytest.approx(result["sectors"].contribution_usd.sum())
        if mode == "single_ticker":
            assert result["series"].portfolio_contribution.iloc[-1] == pytest.approx(
                eth.contribution.tail(90).sum())
        if mode == "drawdown":
            assert result["peak_date"] < result["trough_date"]
            assert result["drawdown_pct"] < 0
    regime = a.regime()
    assert len(regime["history"]) == 90 and regime["current"]["classification"]
    corr = snap.ticker_history.price.unstack().pct_change(fill_method=None).tail(30).corr().to_numpy()
    assert regime["current"]["correlation"] == pytest.approx(corr[np.triu_indices(6, 1)].mean())
    assert (regime["bucket_performance"].n >= 0).all()
    div = a.diversification()
    assert 1 <= div["n_eff"] <= 6 and div["n_eff_risk"] > 0
    assert div["risk_share"].sum() == pytest.approx(1)
    day = eth.index[-90]
    replay = a.replay_ticker("ETH", str(day.date()))
    assert replay["target_weight"] == eth.loc[day, "target_weight"]
    assert replay["standalone_return"] == eth.standalone_return.iloc[-89]
    assert replay["portfolio_contribution"] == eth.contribution.iloc[-89]
    assert replay["execution_return"] == pytest.approx(eth.exec_price_0100.iloc[-88]/eth.exec_price_0100.iloc[-89]-1)
    assert len(replay["context"]) == 91
    assert not a.replay_ticker("ETH", str(eth.index[-1].date()))["settled"]
    with pytest.raises(ValueError, match="between"):
        a.replay_ticker("ETH", "2030-11-20")
    assert a.forward_summary()["status"] == "tracking"
    delta = a.changes_decomposed(5)
    np.testing.assert_allclose(delta.ts_change + delta.xs_change, delta.target_change, atol=1e-12)
    rounded = snap.latest.reset_index().assign(quantity=[1., 0., 0., 0., 0., 0.], held_quantity=0., min_notional=1.)
    report = a.rebalance_summary(rounded)
    assert report["trade_count"] == 1
    assert report["turnover_usd"] == pytest.approx(rounded.price.iloc[0])
    assert report["trade_cost_bps"] == pytest.approx(10)
    sleeves = a.sleeves_diagnostics()
    assert len(sleeves["sleeves"]) == 4
    assert sleeves["equity"]["Netted Total"].iloc[-1] == pytest.approx((1+snap.portfolio.net_return).prod())
    risk = a.risk_diagnostics()
    assert risk["sector_concentration"].gross.sum() == pytest.approx(risk["gross"])
    assert risk["top_risk_contributors"].risk_contribution_pct.sum() == pytest.approx(100)
    pairs = a.pairs_diagnostics()
    assert len(pairs["pairs"]) == 5 and pairs["pairs"].highest_concentration.sum() == 1
    assert pairs["pairs"].concentration_share.sum() == pytest.approx(1.)
    assert pairs["equity"].shape == (len(snap.portfolio), 5)
    assert a.today_briefing()["forward"]["status"] == "tracking"

    def reports():
        return (a.standalone_sharpe(60), a.why_ticker("eth"), a.conflicts(), a.regime(),
                a.attribution(), a.speeds_performance(365))
    first = reports()
    with ThreadPoolExecutor(4) as pool:
        assert all(all(x is y for x, y in zip(first, other)) for other in pool.map(lambda _: reports(), range(16)))
    assert timeit.timeit(reports, number=100) / 100 < .005


def test_reversal_buffer_and_unsettled_replay(built):
    _, snap = built
    day = snap.data_cutoff
    index = (day, "ETHUSDT")
    history = snap.ticker_history.copy()
    history.loc[index, ["ts_forecast", "ts_weight", "xs_weight", "target_weight", "held_weight"]] = [-5, -.01, .03, .02, .02]
    diag = snap.diagnostics["horizon_diagnostics"].copy()
    diag.loc[index, "unbuffered_target"] = .021
    diag.loc[index, "ts_unbuffered_weight"] = -.009
    diag.loc[index, "drifted_prior_weight"] = .02
    diag.loc[index, "buffer_suppressed"] = True
    changed = replace(snap, ticker_history=history, diagnostics={"horizon_diagnostics": diag},
                      manifest=dict(snap.manifest, incomplete_final_open=True))
    a = SnapshotAnalytics(changed)
    why = a.why_ticker("eth")
    assert why["side"] == "LONG" and why["conflict"] and why["dominant_sleeve"] == "XS"
    assert "negative TS" in why["explanation"] and why["buffer_suppressed"]
    assert a.conflicts()["ts_neg_target_pos"] >= 1
    assert a.rebalance_summary(changed.latest)["suppressed_count"] >= 1
    assert not a.replay_ticker("ETH", str(history.index.levels[0][-2].date()))["settled"]
    assert not a.today_briefing()["settled"]


def test_exit_cost_and_boundary_funding_reconcile_every_day(tmp_path, market, write_inputs):
    close, opens, volume, events = market
    symbol = close.columns[-1]
    current = close.columns[:-1]
    inputs = write_inputs(tmp_path, close[current], opens[current], volume[current], events)
    pit = inputs.parent / "inputs_pit_v2"
    pit.mkdir()
    dates = close.index[:-5]
    exit_day = dates[-40]
    members = close.loc[dates].notna()
    members.loc[exit_day:, symbol] = False
    members.to_parquet(pit / "pit_universe_10m.parquet")
    close.loc[dates].to_parquet(pit / "pit_close_prices.parquet")
    opens.loc[dates].to_parquet(pit / "pit_open_prices.parquet")
    boundary = events.loc[events.symbol == symbol].copy()
    boundary.funding_time = boundary.funding_time.dt.normalize() + pd.Timedelta(hours=1)
    pd.concat([events, boundary]).to_parquet(pit / "pit_funding_events.parquet")
    snap = live.XSec20Service(root=tmp_path).build_snapshot()
    exit_row = snap.ticker_history.loc[(exit_day, symbol)]
    assert exit_row.target_weight == exit_row.held_weight == 0
    diag = snap.diagnostics["horizon_diagnostics"].loc[(exit_day, symbol)]
    assert diag.cost_contrib > 0 and diag.funding_contrib != 0
    assert set(snap.latest.index) == set(current)
    assert len(snap.latest) == snap.manifest["universe_assets"]
    ledger = snap.ticker_history.groupby("timestamp").contribution.sum()
    settled = snap.portfolio.net_return.loc[lambda s: s.index < snap.data_cutoff]
    np.testing.assert_allclose(ledger.loc[settled.index], settled, rtol=0, atol=1e-11)


def test_exact_drift_and_bridge_after_disk_roundtrip(built, market):
    service, _ = built
    snap = service._load_cached()
    h = snap.ticker_history
    diag = snap.diagnostics["horizon_diagnostics"]
    np.testing.assert_allclose(diag.ts_unbuffered_weight + h.xs_weight, diag.unbuffered_target, atol=1e-15, rtol=0)
    returns = market[1].pct_change(fill_method=None).shift(-1).reindex_like(h.held_weight.unstack())
    held = h.held_weight.unstack()
    drift = held.mul(1 + returns).div(1 + (held * returns).sum(axis=1), axis=0)
    np.testing.assert_allclose(diag.drifted_prior_weight.unstack(), drift, rtol=0, atol=1e-15)
    suppression = ((diag.unbuffered_target - diag.drifted_prior_weight).abs().gt(1e-10)
                   & (h.target_weight - diag.drifted_prior_weight).abs().le(1e-10))
    assert suppression.any() and suppression.equals(diag.buffer_suppressed)
    day, symbol = suppression[suppression].index[-1]
    a = SnapshotAnalytics(snap)
    why = a.why_ticker(symbol, day)
    assert why["buffer_suppressed"]
    assert why["ts_raw_weight"] + why["xs_weight"] == pytest.approx(why["unbuffered_target_weight"], abs=1e-15)
    assert why["ts_weight"] + why["xs_weight"] == pytest.approx(why["target_weight"], abs=1e-15)
    assert why["drifted_prior_weight"] == pytest.approx(why["target_weight"], abs=1e-10)
    assert why["buffer_delta"] == pytest.approx(why["target_weight"] - why["unbuffered_target_weight"])
    legacy = SnapshotAnalytics(replace(snap, diagnostics={}))
    past = snap.portfolio.index[-10]
    np.testing.assert_allclose(legacy.decision_weights(past).drifted_prior_weight, drift.loc[past], atol=1e-14)


def test_suppressed_turnover_uses_drifted_positions(built):
    _, snap = built
    h = snap.ticker_history.copy()
    diag = snap.diagnostics["horizon_diagnostics"].copy()
    day = snap.data_cutoff
    h.loc[day, "held_weight"] = .09
    h.loc[day, "target_weight"] = .1
    diag.loc[day, "drifted_prior_weight"] = .1
    diag.loc[day, "unbuffered_target"] = .101
    diag.loc[day, "buffer_suppressed"] = True
    h.loc[(day, "ETHUSDT"), "target_weight"] = .12
    diag.loc[(day, "ETHUSDT"), "buffer_suppressed"] = False
    a = SnapshotAnalytics(replace(snap, ticker_history=h, diagnostics={"horizon_diagnostics": diag}))
    rebalance = a.rebalance_summary(a.latest)
    assert rebalance["suppressed_count"] == len(a.latest) - 1
    assert rebalance["suppressed_notional"] == pytest.approx((len(a.latest)-1)*.001*a.base)
    assert rebalance["trade_count"] == 1 and rebalance["turnover_pct"] == pytest.approx(2.)
    change = a.changes_decomposed()
    assert change.loc["ETHUSDT", "target_change"] == pytest.approx(.02)
    assert change.loc["BTCUSDT", "driver"] == "Buffer"
    assert change.loc[change.buffer_suppressed, "target_change"].eq(0).all()


def test_staged_snapshot_failure_retry_and_manifest_last(built, monkeypatch):
    service, snap = built
    root = service.cache_dir
    def contents():
        return {p.name: p.read_bytes() for p in root.iterdir() if p.is_file()}
    original = contents()
    with monkeypatch.context() as patch:
        write = pd.DataFrame.to_parquet
        def fail_late(frame, path, **kwargs):
            assert path.parent.parent == root
            if path.name == "horizon_diagnostics.parquet":
                raise OSError("disk full")
            write(frame, path, **kwargs)
        patch.setattr(pd.DataFrame, "to_parquet", fail_late)
        with pytest.raises(OSError, match="disk full"):
            service._persist(snap)
    assert contents() == original and not list(root.glob(".stage-*"))
    moves = []
    move = os.replace
    def capture(src, dest):
        assert src.parent.parent == root and dest.parent == root
        moves.append(dest.name)
        move(src, dest)
    monkeypatch.setattr(os, "replace", capture)
    from threading import Event
    attempted = Event()
    lock = live.producer_lock
    def signal_attempt(path):
        attempted.set()
        return lock(path)
    monkeypatch.setattr(live, "producer_lock", signal_attempt)
    with ThreadPoolExecutor(1) as executor:
        with lock(root / ".snapshot.lock"):
            future = executor.submit(service._persist, replace(snap, isolated_pairs=pd.DataFrame()))
            assert attempted.wait(2) and not future.done()
        future.result()
    assert moves[-1] == "manifest.json"
    assert set(moves[:-1]) == {"ticker_history.parquet", "portfolio_daily.parquet",
                              "standalone_sr.parquet", "horizon_diagnostics.parquet"}
    assert not (root / "isolated_pairs.parquet").exists() and not list(root.glob(".stage-*"))


def test_freeze_validation_and_forward_only_update(tmp_path, monkeypatch):
    service = live.XSec20Service(root=tmp_path)
    cutoff = pd.Timestamp("2026-06-01")
    for value in ("NaT", "2026-02-30", "2026-6-1", "2026-06-01T00:00:00Z", "today"):
        monkeypatch.setattr(live, "settings", replace(live.settings, config_frozen_at=value))
        with pytest.raises(ValueError, match="YYYY-MM-DD"):
            service._freeze_date(cutoff)
    monkeypatch.setattr(live, "settings", replace(live.settings, config_frozen_at=None))
    service._freeze_date(cutoff)
    monkeypatch.setattr(live, "settings", replace(live.settings, config_frozen_at="2026-06-03"))
    assert service._freeze_date(cutoff) == "2026-06-03"
    monkeypatch.setattr(live, "settings", replace(live.settings, config_frozen_at=None))
    assert service._freeze_date(pd.Timestamp("2024-01-01")) == "2026-06-03"
    record = json.loads((service.cache_dir / "forward_tracking.json").read_text())[live.CONFIG_ID]
    assert record["initial_cutoff"] == "2026-06-01"
    assert service.recorded_freeze(live.CONFIG_ID) == "2026-06-03"


def test_drawdown_initial_capital_and_latest_tied_peak(built):
    from momo_bot.chart_theme import performance_figures

    loss = pd.Series([-.5], index=pd.date_range("2026-01-01", periods=1))
    assert live.annual_metrics(loss)["max_drawdown"] == -.5
    assert performance_figures(loss, manifest={"portfolio_value": 4000.})[1].data[0].y[0] == -.5
    assert SnapshotAnalytics._drawdown(loss)[1].index.equals(loss.index)
    _, snap = built
    portfolio = snap.portfolio.copy()
    portfolio.loc[portfolio.index[-4:], "net_return"] = [.25, -.5, 1., -.2]
    result = SnapshotAnalytics(replace(snap, portfolio=portfolio)).attribution(mode="drawdown", days=4)
    assert result["peak_date"] == portfolio.index[-2] and result["observations"] == 1
    assert result["drawdown_pct"] == pytest.approx(-20.)


def test_benchmark_live_then_seed_then_open_and_entry_cost(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "EXECUTION_BASIS", "0100utc")
    service = live.XSec20Service(root=tmp_path)
    paths = service._source_paths()
    dates = pd.date_range("2026-01-01", periods=6)
    for name, values in (("open_prices", [20., 100., 300., 300., 300.]),
                         ("exec_seed", [50., np.nan, 110., 115.]),
                         ("exec_0100utc", [np.nan, np.nan, np.nan, 121., 133.1, 146.41])):
        paths[name].parent.mkdir(exist_ok=True, parents=True)
        pd.DataFrame({"ETHUSDT": values}, index=dates[:len(values)]).to_parquet(paths[name])
    returns = service.benchmark_returns("ETH", start=dates[1], end=dates[-2])
    assert returns.index.equals(dates[1:-1])
    np.testing.assert_allclose(returns, [.099, .1, .1, .1], atol=1e-14, rtol=0)
    sparse = service.benchmark_returns("ETH", start=dates[1], end=dates[-2], portfolio_dates=dates[[2, 4]])
    np.testing.assert_allclose(sparse, [.099, .1], atol=1e-14, rtol=0)
