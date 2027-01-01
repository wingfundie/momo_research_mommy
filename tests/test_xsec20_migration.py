from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from momo_bot import xsec20 as live
from momo_bot.research import carver_v4 as v
from scripts import publish_dashboard_snapshot as publisher
from scripts import refresh_and_publish_dashboard as runner
from scripts import refresh_xsec20_snapshot as refresh


def test_strategy_settings_and_identity(monkeypatch):
    from momo_bot.config import load_settings

    for key in ("ENGINE", "TARGET_VOL", "GROSS_CAP", "PORTFOLIO_VALUE", "FINAL_BUFFER_FRAC",
                "EXECUTION_BASIS", "PAIRS_TARGET_VOL", "TELEMETRY_DB_PATH"):
        monkeypatch.delenv(f"MOMO_{key}", raising=False)
    defaults = load_settings()
    assert defaults.strategy_engine == "carver_v4_bo_two_cont_ex_fast5"
    assert (defaults.target_vol_annual, defaults.gross_cap, defaults.portfolio_value) == (.25, 3., 100000.)
    assert (defaults.execution_basis, defaults.final_buffer_frac, defaults.pairs_target_vol) == ("0100utc", .1, .1)
    assert defaults.telemetry_db_path == defaults.data_dir / "execution_telemetry.sqlite"

    def identity():
        cfg = load_settings()
        return live.strategy_config_id(cfg.strategy_engine, cfg.target_vol_annual, cfg.gross_cap,
                                       cfg.final_buffer_frac, cfg.execution_basis)

    default_id = identity()
    assert default_id == "0e6f40858ae684e9e218"
    monkeypatch.setenv("MOMO_TARGET_VOL", ".18")
    other = identity()
    assert other != default_id and other == identity()
    monkeypatch.setenv("MOMO_GROSS_CAP", "1.5")
    assert identity() not in (default_id, other)


def test_snapshot_and_publish(tmp_path, market, write_inputs, monkeypatch):
    close, opens, volume, events = market
    cutoff = close.index[-1]
    tomorrow = cutoff + pd.Timedelta(days=1)
    # Seed a 01:00 boundary event and check the previous position pays it.
    extra = pd.DataFrame([dict(symbol="BTCUSDT", mark_price=101., funding_rate=.002,
                               funding_time=cutoff + pd.Timedelta(hours=1))])
    inputs = write_inputs(tmp_path, close, opens, volume, pd.concat([events, extra], ignore_index=True))
    volume.to_parquet(inputs / "portfolio_quote_volume.parquet")
    execution = opens * 1.001
    path = inputs / "portfolio_exec_0100utc.parquet"
    execution.iloc[2:].to_parquet(path)
    seed = tmp_path / "carver_v4/exec_0100utc"
    seed.mkdir(parents=True)
    execution.iloc[1:10].to_parquet(seed / "pit_exec_0100utc_open.parquet")
    monkeypatch.setattr(publisher, "expected_last_complete_open_time", lambda _: cutoff)
    service = live.XSec20Service(root=tmp_path)
    pending = service.build_snapshot()
    assert pending.manifest["incomplete_final_open"] and pd.isna(pending.portfolio.net_return.iloc[-1])
    assert np.isfinite(pending.latest[["held_weight", "target_weight"]]).all().all()
    assert pending.manifest["exec_0100utc_coverage"]["seed"] == len(close.columns)
    assert pending.manifest["exec_0100utc_coverage"]["daily_fallback"] == len(close.columns)
    assert runner._open_refresh_due(pending.manifest)
    assert publisher._validate_runtime(service.cache_dir)["config_id"] == live.CONFIG_ID
    execution.loc[tomorrow] = close.iloc[-1] * 1.002
    execution.to_parquet(path)
    with monkeypatch.context() as clock:
        clock.setattr(live, "_open_settled", lambda day, hour: False)
        assert service.get_snapshot().manifest["incomplete_final_open"]
    snapshot = service.get_snapshot()
    assert not snapshot.manifest["incomplete_final_open"]
    refresh.validate_refreshed_snapshot(snapshot, cutoff)
    history = snapshot.ticker_history
    assert {"ts_forecast", "exec_price_0100", "adv_tier", "ts_weight", "xs_weight"} <= set(history)
    assert set(snapshot.latest.index) == set(snapshot.standalone_sr.index) == set(close)
    assert history["rank"].between(0, 1).all()
    assert history.adv_tier.eq(12).all()
    np.testing.assert_allclose(history.ts_weight + history.xs_weight, history.target_weight, atol=1e-14)
    np.testing.assert_allclose(history.xs_weight.groupby(level=0).sum(), 0., atol=1e-14)
    assert history.target_weight.abs().groupby(level=0).sum().max() <= 3. + 1e-10
    daily = snapshot.portfolio
    assert daily.net_return.notna().all()
    np.testing.assert_allclose(daily.sleeve_ts_return + daily.sleeve_xs_return, daily.gross_return, atol=1e-14)
    np.testing.assert_allclose(history.held_weight.abs().groupby(level=0).sum(), daily.gross_exposure)
    np.testing.assert_allclose(history.contribution.groupby(level=0).sum(), daily.net_return, atol=1e-14)
    held = history.held_weight.unstack().reindex(columns=close.columns)
    rates = events[events.funding_time.dt.normalize().eq(cutoff)].set_index("symbol").funding_rate
    expected = -(held.iloc[-1] * rates / 1.001).sum() - held.BTCUSDT.iloc[-2] * .002 * 101 / execution.BTCUSDT.iloc[-3]
    assert daily.funding.iloc[-1] == pytest.approx(expected)
    btc = snapshot.ticker("BTC")
    sigma = v.compute_blended_volatility(close.pct_change(fill_method=None), close.notna()).BTCUSDT * np.sqrt(365)
    w = (btc.absolute_forecast / 10 * .25 / sigma).clip(-3., 3.).shift()
    r = execution.BTCUSDT.pct_change(fill_method=None).shift(-1)
    prev = w.iloc[-2]
    drift = prev * (1 + r.iloc[-3]) / (1 + prev * r.iloc[-3])
    expected = (w.iloc[-1] * (r.iloc[-2] - .0001 / 1.001) - abs(w.iloc[-1] - drift) * .001
                - prev * .002 * 101 / execution.BTCUSDT.iloc[-3])
    assert btc.standalone_return.iloc[-1] == pytest.approx(expected)
    assert snapshot.standalone_sr.BTCUSDT == pytest.approx(live._sharpe(btc.standalone_return))
    pairs = snapshot.isolated_pairs
    today = pairs[pairs.timestamp.eq(cutoff)]
    assert tuple(today.pair) == v.CANONICAL_HINDSIGHT_PAIRS
    np.testing.assert_allclose(today.btc_weight, -today.alt_weight * today.vol_ratio)
    np.testing.assert_allclose(today.net_btc_weight, today.btc_weight.sum())
    np.testing.assert_allclose(today.alt_notional, today.alt_weight * 100000.)
    assert np.isfinite(today.standalone_sr).all()
    pd.testing.assert_frame_equal(service._load_cached().isolated_pairs, pairs)
    bundle = publisher.build_bundle(root=tmp_path)
    assert publisher.validate_bundle(bundle)["model"] == live.MODEL
    assert (bundle / "xsec20/isolated_pairs.parquet").is_file()
    (service.cache_dir / "isolated_pairs.parquet").unlink()
    assert service._load_cached().isolated_pairs.empty
    assert publisher.find_current_bundle(tmp_path) is None
    with pytest.raises(ValueError, match="different runtime files"):
        publisher.build_bundle(root=tmp_path, version=bundle.name)
    monkeypatch.setattr(live, "_pairs", lambda *args: pd.DataFrame())
    no_pairs = service.build_snapshot()
    pd.testing.assert_series_equal(history.target_weight, no_pairs.ticker_history.target_weight)
    pd.testing.assert_frame_equal(daily, no_pairs.portfolio)


def test_retry_seed_append_volume_and_resume(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from requests.exceptions import ReadTimeout

    day = pd.Timestamp("2025-03-12")
    yesterday = day - pd.Timedelta(days=1)
    tomorrow = day + pd.Timedelta(days=1)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    monkeypatch.setattr(refresh, "INPUTS", inputs)
    for key, name in (("PRICE_PATH", "prices.pkl"), ("OPEN_PATH", "opens.parquet"),
                      ("FUNDING_PATH", "funding.parquet")):
        monkeypatch.setattr(refresh, key, inputs / name)
    monkeypatch.setattr(refresh, "expected_last_complete_open_time", lambda _: day)
    symbol = "KNCUSDT"
    pd.DataFrame({"symbol": [symbol], "member": True}).to_csv(inputs / "current_universe_snapshot.csv", index=False)
    prior = pd.DataFrame({symbol: [100.]}, index=[yesterday])
    prior.to_pickle(refresh.PRICE_PATH)
    prior.to_parquet(refresh.OPEN_PATH)
    seed = tmp_path / "carver_v4/exec_0100utc/pit_exec_0100utc_open.parquet"
    seed.parent.mkdir(parents=True)
    prior.to_parquet(seed)
    original = seed.read_bytes()
    pd.DataFrame(dict(symbol=symbol, funding_time=pd.date_range(day, periods=3, freq="8h"),
                      funding_rate=.001, mark_price=100.)).to_parquet(refresh.FUNDING_PATH)
    client = SimpleNamespace(
        futures_exchange_info=lambda: {"symbols": [dict(symbol=symbol, status="TRADING")]},
        futures_v1_get_funding_info=lambda: [], futures_klines=lambda: [], futures_funding_rate=lambda: [])
    monkeypatch.setattr(refresh, "get_binance_client", lambda: client)
    pauses = []
    monkeypatch.setattr(refresh.time, "sleep", pauses.append)
    calls = {"1d": 0, "1h": 0, "funding": 0}

    def attempt(key):
        calls[key] += 1
        if calls[key] == 1:
            raise ReadTimeout(symbol)

    def fetch(name, start, freq, client):
        assert name == symbol
        attempt(freq)
        if freq == "1d":
            return pd.DataFrame({"Close": [102., 888.], "Open": [101., 102.5], "Quote asset volume": [5e7, 1.]},
                                index=[day, tomorrow])
        assert start == day + pd.Timedelta(hours=1)
        return pd.DataFrame({"Open": [103., 999., 104.]},
                            index=[start, start + pd.Timedelta(hours=1), tomorrow + pd.Timedelta(hours=1)])

    def funding(*args):
        attempt("funding")
        return pd.DataFrame()

    monkeypatch.setattr(refresh, "get_fresh_lookback_df", fetch)
    monkeypatch.setattr(refresh, "paginate_funding_history", funding)
    result = refresh.refresh_daily_market_inputs(full_price_universe=True, include_funding=True)
    assert result["coverage"]["next_midnight_opens"] == {symbol: 102.5}
    assert pd.read_pickle(refresh.PRICE_PATH).index[-1] == day
    assert calls == {"1d": 2, "1h": 2, "funding": 2}
    assert len([pause for pause in pauses if 1 <= pause <= 1.25]) == 3
    execution = inputs / "portfolio_exec_0100utc.parquet"
    assert pd.read_parquet(execution)[symbol].tolist() == [100., 103., 104.]
    assert pd.read_parquet(inputs / "portfolio_quote_volume.parquet").loc[day, symbol] == 5e7
    refresh.refresh_daily_market_inputs(full_price_universe=False, include_funding=False)
    assert calls == {"1d": 2, "1h": 2, "funding": 2}
    assert not list(inputs.glob("*.staging"))
    assert seed.read_bytes() == original



@pytest.mark.parametrize("date", ["2023-12-31", "2024-01-01"])
def test_strategy_a_prefix_across_quarter_boundary(market, date):
    close, opens, _, events = market
    cutoff = pd.Timestamp(date)

    def run(c, o):
        execution = o * 1.001
        m = live._Market(c, o, c.notna(), pd.Series(.0005, index=c.columns))
        same, prior = v.build_shifted_funding_coefficients(c, events, exec_prices=execution)
        return live._strategy_a(m, execution, same, prior)

    base = run(close, opens)
    # Keep shocked equity positive. An open-indexed holding is known at
    # that open, but its P&L only becomes observable at the following open.
    rng = np.random.default_rng(83)
    for frame in (close, opens):
        future = frame.index > cutoff
        frame.loc[future] *= rng.lognormal(sigma=.04, size=frame.loc[future].shape)
    changed = run(close, opens)
    for name in ("forecast", "signal", "annual_vol", "held", "xs"):
        pd.testing.assert_frame_equal(getattr(base, name).loc[:cutoff], getattr(changed, name).loc[:cutoff],
                                      check_exact=True)
    pd.testing.assert_frame_equal(base.daily.shift().loc[:cutoff], changed.daily.shift().loc[:cutoff],
                                  check_exact=True)
    assert not base.held.iloc[-1].equals(changed.held.iloc[-1])


def test_strategy_a_frozen_pit_parity():
    """Replay saved daily ledgers at audit scale and the requested production sizing."""
    root = Path(__file__).resolve().parents[1] / "data_store/crypto_momentum_research"
    pit = root / "inputs_pit_v2"
    archive = root / "carver_v4"
    if not (pit / "pit_universe_10m.parquet").exists():
        pytest.skip("Frozen PIT archive unavailable")
    members = pd.read_parquet(pit / "pit_universe_10m.parquet")
    names = sorted(set(members.columns[members.any()]) | set(v.PAIR_SYMBOLS))
    close = pd.read_parquet(pit / "pit_close_prices.parquet", columns=names)
    opens = pd.read_parquet(pit / "pit_open_prices.parquet", columns=names)
    execution = pd.read_parquet(archive / "exec_0100utc/pit_exec_0100utc_open.parquet")[names]
    taker = pd.read_csv(pit / "pit_commission_rates.csv").set_index("symbol").taker[names]
    market = live._Market(close, opens, members[names], taker)
    same, boundary = v.build_shifted_funding_coefficients(
        close, pd.read_parquet(pit / "pit_funding_events.parquet"), exec_prices=execution.ffill(), cutoff_hour=1)
    saved = pd.read_parquet(archive / "t1_plus_1h/daily_diagnostics.parquet",
                            filters=[("book", "=", "bo_two_cont_ex_fast_5"), ("scenario", "=", "t1_1h_flat5")])
    saved = saved.set_index("date")
    audit = live._strategy_a(market, execution, same, boundary, target_vol=.15, gross_cap=2., buffer_frac=.10)
    fields = ["net_return", "gross_return", "fees", "slippage", "funding_return", "turnover", "ex_ante_vol"]
    np.testing.assert_allclose(audit.daily.loc[saved.index, fields], saved[fields], rtol=0, atol=1e-12)
    del audit
    tier = v.compute_tiered_slippage_bps(pd.read_parquet(pit / "pit_quote_volume.parquet", columns=names))
    book = live._strategy_a(market, execution, same, boundary, target_vol=.25, gross_cap=3.,
                            buffer_frac=.10, slippage_bps=tier.shift(fill_value=12.))
    tiered = book.daily.loc["2022":"2026-12-20"]
    flat = tiered.assign(slippage=tiered.turnover * .0005)
    flat["net_return"] = flat.gross_return - flat.fees - flat.slippage + flat.funding_return
    metrics = v.compute_carver_risk_metrics(flat, gross_cap=3.)
    assert metrics["sharpe"] == pytest.approx(.851, abs=.0005)
    assert live._sharpe(tiered.net_return) == pytest.approx(.813, abs=.0005)
    assert metrics["cagr"] == pytest.approx(.242, abs=.0005)
    assert metrics["ann_vol"] == pytest.approx(.312, abs=.0005)
    assert metrics["max_drawdown"] == pytest.approx(-.386, abs=.0005)
    assert metrics["annual_turnover"] == pytest.approx(44.4, abs=.05)
    assert metrics["max_gross"] <= 3. + 1e-10


def test_stale_staging_does_not_override_newer_legacy_pickle(tmp_path, monkeypatch):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    day = pd.Timestamp("2026-01-10")
    idx = pd.date_range("2026-01-08", day, freq="D")
    symbol = "BTCUSDT"
    pd.DataFrame({"symbol": [symbol], "member": [True], "as_of": ["2026-01-01"]}).to_csv(
        inputs / "current_universe_snapshot.csv", index=False
    )
    legacy_path = tmp_path / "crypto_research_prices_1d.pkl"
    new_price_path = inputs / "crypto_research_prices_1d.pkl"
    stale_staging = inputs / "crypto_research_prices_1d.pkl.staging"
    pd.DataFrame({symbol: [99.0, 100.0, 204.0]}, index=idx).to_pickle(stale_staging)
    # Make legacy root pickle strictly newer than stale staging.
    pd.DataFrame({symbol: [99.0, 100.0, 102.0]}, index=idx).to_pickle(legacy_path)
    import os
    old_ns = legacy_path.stat().st_mtime_ns - 10_000_000_000
    os.utime(stale_staging, ns=(old_ns, old_ns))
    pd.DataFrame({symbol: [98.0, 99.0, 101.0]}, index=idx).to_parquet(inputs / "portfolio_open_prices.parquet")
    pd.DataFrame({symbol: [1e7, 1e7, 1e7]}, index=idx).to_parquet(inputs / "portfolio_quote_volume.parquet")
    exec_idx = pd.date_range("2026-01-08", day + pd.Timedelta(days=1), freq="D")
    pd.DataFrame({symbol: [98.5, 99.5, 101.5, 102.5]}, index=exec_idx).to_parquet(
        inputs / "portfolio_exec_0100utc.parquet"
    )
    pd.DataFrame([
        dict(symbol=symbol, funding_time=day.tz_localize("UTC") + pd.Timedelta(hours=h),
             funding_rate=0.0001, mark_price=102.0)
        for h in (0, 8, 16)
    ]).to_parquet(inputs / "funding_events.parquet", index=False)

    class StubClient:
        def futures_exchange_info(self):
            return {"symbols": [{"symbol": symbol, "status": "TRADING"}]}
        def futures_v1_get_funding_info(self):
            return [{"symbol": symbol, "fundingIntervalHours": 8}]

    monkeypatch.setattr(refresh, "INPUTS", inputs)
    monkeypatch.setattr(refresh, "PRICE_PATH", new_price_path)
    monkeypatch.setattr(refresh, "LEGACY_PRICE_PATH", legacy_path)
    monkeypatch.setattr(refresh, "OPEN_PATH", inputs / "portfolio_open_prices.parquet")
    monkeypatch.setattr(refresh, "FUNDING_PATH", inputs / "funding_events.parquet")
    monkeypatch.setattr(refresh, "expected_last_complete_open_time", lambda _: day)
    monkeypatch.setattr(refresh, "get_binance_client", lambda: StubClient())
    refresh.refresh_daily_market_inputs(full_price_universe=False, include_funding=False)
    assert pd.read_pickle(new_price_path).at[day, symbol] == pytest.approx(102.0)


def test_missing_exec_0100utc_fails_after_settlement(tmp_path, monkeypatch):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    day = pd.Timestamp("2026-01-10")
    idx = pd.date_range("2026-01-08", day, freq="D")
    symbol = "BTCUSDT"
    pd.DataFrame({"symbol": [symbol], "member": [True], "as_of": ["2026-01-01"]}).to_csv(
        inputs / "current_universe_snapshot.csv", index=False
    )
    price_path = inputs / "crypto_research_prices_1d.pkl"
    pd.DataFrame({symbol: [99.0, 100.0, 102.0]}, index=idx).to_pickle(price_path)
    pd.DataFrame({symbol: [98.0, 99.0, 101.0]}, index=idx).to_parquet(inputs / "portfolio_open_prices.parquet")
    pd.DataFrame({symbol: [1e7, 1e7, 1e7]}, index=idx).to_parquet(inputs / "portfolio_quote_volume.parquet")
    pd.DataFrame({symbol: [98.5, 99.5, 101.5]}, index=idx).to_parquet(inputs / "portfolio_exec_0100utc.parquet")
    pd.DataFrame([
        dict(symbol=symbol, funding_time=day.tz_localize("UTC") + pd.Timedelta(hours=h),
             funding_rate=0.0001, mark_price=102.0)
        for h in (0, 8, 16)
    ]).to_parquet(inputs / "funding_events.parquet", index=False)

    class EmptyHourlyClient:
        def futures_exchange_info(self):
            return {"symbols": [{"symbol": symbol, "status": "TRADING"}]}
        def futures_v1_get_funding_info(self):
            return [{"symbol": symbol, "fundingIntervalHours": 8}]
        def futures_klines(self, *args, **kwargs):
            return []

    monkeypatch.setattr(refresh, "INPUTS", inputs)
    monkeypatch.setattr(refresh, "PRICE_PATH", price_path)
    monkeypatch.setattr(refresh, "OPEN_PATH", inputs / "portfolio_open_prices.parquet")
    monkeypatch.setattr(refresh, "FUNDING_PATH", inputs / "funding_events.parquet")
    monkeypatch.setattr(refresh, "expected_last_complete_open_time", lambda _: day)
    monkeypatch.setattr(refresh, "get_binance_client", lambda: EmptyHourlyClient())
    monkeypatch.setattr(refresh, "get_fresh_lookback_df", lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(refresh.pd.Timestamp, "now", classmethod(lambda cls, tz=None: pd.Timestamp("2026-01-11 02:00:00", tz="UTC")))
    with pytest.raises(RuntimeError, match="missing_exec_0100utc"):
        refresh.refresh_daily_market_inputs(full_price_universe=False, include_funding=False)


def test_build_snapshot_splices_pit_history_without_survivorship(tmp_path, market, write_inputs, monkeypatch):
    close, opens, volume, events = market
    cutoff = close.index[-1]
    pit_cutoff = close.index[-5]
    # Active universe drops the last column, which remains in frozen PIT history.
    live_cols = list(close.columns[:-1])
    dropped = close.columns[-1]
    inputs = write_inputs(tmp_path, close[live_cols], opens[live_cols], volume[live_cols], events)
    # Build read-only frozen PIT folder alongside inputs/.
    pit = inputs.parent / "inputs_pit_v2"
    pit.mkdir()
    close.loc[:pit_cutoff].to_parquet(pit / "pit_close_prices.parquet")
    opens.loc[:pit_cutoff].to_parquet(pit / "pit_open_prices.parquet")
    volume.loc[:pit_cutoff].to_parquet(pit / "pit_quote_volume.parquet")
    pd.DataFrame(True, index=close.loc[:pit_cutoff].index, columns=close.columns).to_parquet(
        pit / "pit_universe_10m.parquet"
    )
    events.to_parquet(pit / "pit_funding_events.parquet", index=False)
    pd.DataFrame({"symbol": close.columns, "taker": 0.0005}).to_csv(pit / "pit_commission_rates.csv", index=False)
    monkeypatch.setattr(publisher, "expected_last_complete_open_time", lambda _: cutoff)
    service = live.XSec20Service(root=tmp_path)
    snap = service.build_snapshot()
    assert snap.manifest["pit_history_cutoff"] == pit_cutoff.isoformat()
    assert snap.manifest["universe_assets"] == len(live_cols)
    assert snap.manifest["fit_assets"] == len(close.columns)
    assert dropped in snap.ticker_history.index.get_level_values("symbol")
    assert dropped not in snap.latest.index
    assert set(snap.latest.index) == set(snap.standalone_sr.index) == set(live_cols)
    assert publisher._validate_runtime(service.cache_dir)["config_id"] == live.CONFIG_ID
