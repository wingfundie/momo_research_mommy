from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from scripts import refresh_xsec20_snapshot as refresh


@pytest.fixture(params=["generated endpoint method", "older Binance client"])
def inputs(tmp_path, monkeypatch, request):
    day = pd.Timestamp("2026-11-21")
    dates = pd.date_range("2026-11-20", day)
    prices = pd.DataFrame({"BTCUSDT": [100., None], "ETHUSDT": [20., None]}, index=dates)
    prices.to_pickle(tmp_path / "prices.pkl")
    prices.to_parquet(tmp_path / "opens.parquet")
    pd.DataFrame({"symbol": ["BTCUSDT", "ETHUSDT"], "member": [True, True]}).to_csv(tmp_path / "current_universe_snapshot.csv", index=False)
    funding = pd.DataFrame([
        {"symbol": symbol, "funding_time": timestamp, "funding_rate": .0001, "mark_price": 100.}
        for symbol in ("BTCUSDT", "ETHUSDT")
        for timestamp in pd.date_range("2026-11-20", "2026-11-21 16:00", freq="8h", tz="UTC")
    ])
    funding.to_parquet(tmp_path / "funding.parquet", index=False)
    monkeypatch.setattr(refresh, "INPUTS", tmp_path)
    monkeypatch.setattr(refresh, "PRICE_PATH", tmp_path / "prices.pkl")
    monkeypatch.setattr(refresh, "OPEN_PATH", tmp_path / "opens.parquet")
    monkeypatch.setattr(refresh, "FUNDING_PATH", tmp_path / "funding.parquet")
    monkeypatch.setattr(refresh, "expected_last_complete_open_time", lambda _: day)
    monkeypatch.setattr(refresh.time, "sleep", lambda _: None)
    client = SimpleNamespace(
        futures_exchange_info=lambda: {"symbols": [
            {"symbol": "BTCUSDT", "status": "TRADING"},
            {"symbol": "ETHUSDT", "status": "TRADING"},
        ]},
        futures_funding_rate=lambda **kwargs: [],
    )
    if request.param == "generated endpoint method":
        client.futures_v1_get_funding_info = lambda: []
    else:
        def request_futures_api(method, path):
            assert (method, path) == ("get", "fundingInfo")
            return []

        client._request_futures_api = request_futures_api
    monkeypatch.setattr(refresh, "get_binance_client", lambda: client)
    return tmp_path, day


def test_partial_prices_fail_and_next_attempt_repairs_remaining_symbol(inputs, monkeypatch):
    root, day = inputs
    failed = {"ETHUSDT"}
    live = [root / name for name in ("prices.pkl", "opens.parquet", "funding.parquet")]
    original = [(path.stat().st_mtime_ns, path.read_bytes()) for path in live]
    calls = []

    def klines(symbol, *args, **kwargs):
        calls.append(symbol)
        if symbol in failed:
            raise RuntimeError("temporary outage")
        return pd.DataFrame({"Close": [101.], "Open": [100.]}, index=[day])

    monkeypatch.setattr(refresh, "get_fresh_lookback_df", klines)
    with pytest.raises(RuntimeError, match="incomplete"):
        refresh.refresh_daily_market_inputs(full_price_universe=True, include_funding=True)
    assert [(path.stat().st_mtime_ns, path.read_bytes()) for path in live] == original
    prices = pd.read_pickle(root / "prices.pkl.staging")
    assert prices.loc[day, "BTCUSDT"] == 101.
    assert pd.isna(prices.loc[day, "ETHUSDT"])
    report = json.loads((root / "refresh_coverage.json").read_text())
    assert report["missing_close"] == ["ETHUSDT"]
    failed.clear()
    result = refresh.refresh_daily_market_inputs(full_price_universe=True, include_funding=True)
    assert calls == ["BTCUSDT", "ETHUSDT", "ETHUSDT"]
    assert not list(root.glob("*.staging"))
    assert result["coverage"]["status"] == "complete"
    assert pd.read_pickle(root / "prices.pkl").loc[day].notna().all()


def test_empty_funding_response_cannot_hide_missing_settlement(inputs, monkeypatch):
    root, day = inputs
    monkeypatch.setattr(refresh, "get_fresh_lookback_df", lambda *args, **kwargs: pd.DataFrame({"Close": [101.], "Open": [100.]}, index=[day]))
    funding = pd.read_parquet(root / "funding.parquet")
    missing = funding["symbol"].eq("BTCUSDT") & funding["funding_time"].eq(pd.Timestamp("2026-11-21 08:00", tz="UTC"))
    funding.loc[~missing].to_parquet(root / "funding.parquet", index=False)
    with pytest.raises(RuntimeError, match="incomplete"):
        refresh.refresh_daily_market_inputs(full_price_universe=True, include_funding=True)
    report = json.loads((root / "refresh_coverage.json").read_text())
    assert report["missing_funding"] == ["BTCUSDT"]


@pytest.mark.parametrize("interval", [1, 4, 8])
def test_funding_coverage_uses_exchange_interval_and_allows_millisecond_jitter(interval):
    day = pd.Timestamp("2026-11-21")
    times = pd.date_range("2026-11-21", "2026-11-22", freq=f"{interval}h", inclusive="left", tz="UTC")
    funding = pd.DataFrame({
        "symbol": ["BTCUSDT"] * len(times),
        "funding_time": times + pd.Timedelta(milliseconds=1),
        "funding_rate": [.0001] * len(times), "mark_price": [100.] * len(times),
    })
    assert refresh._funding_complete(funding, "BTCUSDT", day, interval)
    assert not refresh._funding_complete(funding.iloc[1:], "BTCUSDT", day, interval)
    funding.loc[0, "mark_price"] = 0.0
    assert not refresh._funding_complete(funding, "BTCUSDT", day, interval)


def test_funding_cadence_change_requires_all_current_settlements():
    day = pd.Timestamp("2026-12-20", tz="UTC")
    history = pd.date_range(day - pd.Timedelta(days=3), day, freq="8h", inclusive="left")
    times = history.append(pd.date_range(day, periods=6, freq="4h"))
    rows = pd.DataFrame(dict(symbol="HYPEUSDT", funding_time=times + pd.Timedelta(milliseconds=3),
                             funding_rate=.0001, mark_price=100., mark_price_source="proxy"))
    def complete(frame):
        return refresh._funding_complete(frame, "HYPEUSDT", day, 4)

    assert complete(rows)
    assert not refresh._historical_gaps(rows.funding_time.dt.round("min"), day, 4).any()
    for i in rows.index[-6:]:
        assert not complete(rows.drop(i))
    assert not complete(rows.drop(2))
    fresh = rows.iloc[[2]].assign(mark_price=float("nan"), funding_rate=.001, mark_price_source=None)
    assert not complete(pd.concat([rows.drop(2), fresh]))
    merged = refresh._merge_funding(rows, [fresh])
    assert complete(merged)
    assert merged.loc[2, ["mark_price", "mark_price_source", "funding_rate"]].tolist() == [100., "proxy", .001]


def test_explicit_failed_rebuild_rejects_fresh_cached_fallback():
    snapshot = SimpleNamespace(manifest={
        "config_id": refresh.CONFIG_ID, "data_cutoff": "2026-11-21T00:00:00", "refresh_error": True,
    })
    with pytest.raises(RuntimeError, match="cached fallback"):
        refresh.validate_refreshed_snapshot(snapshot, pd.Timestamp("2026-11-21"))
