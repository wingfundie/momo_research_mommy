from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from momo_bot import binance_rate_limit as limits


@pytest.fixture(autouse=True)
def isolated_rest_guard(tmp_path, monkeypatch):
    # Imported aliases of the cached factory must also see the temporary path.
    monkeypatch.setattr(limits, "settings", SimpleNamespace(
        data_dir=tmp_path,
        binance_rest_weight_per_minute=limits.settings.binance_rest_weight_per_minute,
        binance_rest_cooldown_buffer_seconds=limits.settings.binance_rest_cooldown_buffer_seconds,
    ))
    limits.get_rest_guard.cache_clear()
    yield
    limits.get_rest_guard.cache_clear()


@pytest.fixture
def market():
    dates = pd.date_range("2022-01-01", periods=820)
    symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "ZECUSDT", "HYPEUSDT"]
    rng = np.random.default_rng(3107)
    shocks = rng.normal(0, .018, (len(dates), len(symbols)))
    shocks[:, 1:] += shocks[:, :1]
    close = pd.DataFrame(100 * np.exp(shocks.cumsum(axis=0)), dates, symbols)
    opens = close.shift(1).fillna(100) * np.exp(rng.normal(0, .003, close.shape))
    volume = pd.DataFrame(rng.uniform(1e7, 5e7, close.shape), dates, symbols)
    events = opens.rename_axis("funding_time").stack().rename("mark_price")
    events = events.rename_axis(["funding_time", "symbol"]).reset_index()
    events.funding_time += pd.Timedelta(hours=8)
    events["funding_rate"] = np.where(events.symbol == "SOLUSDT", .0015, .0001)
    return close, opens, volume, events


@pytest.fixture
def write_inputs():
    def write(root, close, opens, volume, events):
        inputs = root / "inputs"
        inputs.mkdir(parents=True, exist_ok=True)
        close.to_pickle(inputs / "crypto_research_prices_1d.pkl")
        opens.to_parquet(inputs / "portfolio_open_prices.parquet")
        volume.to_parquet(inputs / "quote_volumes.parquet")
        events.to_parquet(inputs / "funding_events.parquet")
        pd.DataFrame({"symbol": close.columns, "member": True}).to_csv(
            inputs / "current_universe_snapshot.csv", index=False)
        pd.DataFrame({"symbol": close.columns, "maker": .0002, "taker": .0005}).to_csv(
            inputs / "commission_rates.csv", index=False)
        return inputs
    return write
