import hashlib
from pathlib import Path

import pandas as pd
import pytest

from momo_bot.research.config import UniverseConfig
from momo_bot.research.models import AssetIdentity
from momo_bot.research.universe import build_monthly_snapshot, import_snapshot, resolve_provider_assets, splice_warmup_history


def test_collision_chooses_highest_fdv_and_hysteresis_retains_incumbent():
    assets = {"ABCUSDT": AssetIdentity("ABCUSDT", "ABC")}
    providers = pd.DataFrame([{"provider_id": "low", "symbol": "ABC", "fdv": 10},
                              {"provider_id": "high", "symbol": "ABC", "fdv": 100}])
    resolved, provenance = resolve_provider_assets(assets, providers)
    assert resolved["ABCUSDT"].provider_id == "high"
    assert provenance.iloc[0]["candidate_count"] == 2

    symbols = [f"C{i}USDT" for i in range(1, 112)]
    assets = {s: AssetIdentity(s, s[:-4], provider_id=s) for s in symbols}
    providers = pd.DataFrame({"provider_id": symbols, "fdv": range(111, 0, -1)})
    snapshot = build_monthly_snapshot(pd.Timestamp("2024-02-01"), assets, providers,
                                      pd.Series(2e6, index=symbols), ["C105USDT", "C111USDT"])
    rows = {r.rank: r for r in snapshot}
    assert rows[90].member and rows[105].member
    assert rows[95].eligible and not rows[95].member
    assert not rows[111].member


def test_universe_filters_stablecoin_and_low_volume():
    assets = {"ABCUSDT": AssetIdentity("ABCUSDT", "ABC", provider_id="abc"),
              "USDCUSDT": AssetIdentity("USDCUSDT", "USDC", provider_id="usdc")}
    providers = pd.DataFrame([{"provider_id": "abc", "symbol": "ABC", "fdv": 100},
                              {"provider_id": "usdc", "symbol": "USDC", "fdv": 200}])
    for base in ("XAUT", "PAXG", "THIN"):
        assets[base+"USDT"] = AssetIdentity(base+"USDT", base, provider_id=base)
        providers.loc[len(providers)] = [base, base, 500]
    volume = pd.Series(2e6, index=list(assets))
    volume["THINUSDT"] = 999999
    result = build_monthly_snapshot(pd.Timestamp("2024-02-01"), assets, providers, volume)
    by_symbol = {r.symbol: r for r in result}
    assert by_symbol["ABCUSDT"].member and by_symbol["PAXGUSDT"].member
    assert not by_symbol["USDCUSDT"].member
    assert "stablecoin" in by_symbol["USDCUSDT"].reasons
    assert "low_volume" in by_symbol["THINUSDT"].reasons
    for symbol in ("THINUSDT", "XAUTUSDT"):
        assert not by_symbol[symbol].member and not by_symbol[symbol].eligible


def test_spliced_warmup_never_becomes_tradable():
    earlier_index = pd.date_range("2024-01-01", periods=20, tz="UTC")
    futures_index = pd.date_range("2024-01-14", periods=20, tz="UTC")
    earlier = pd.Series(range(100, 120), index=earlier_index, dtype=float)
    futures = earlier.reindex(futures_index).combine_first(pd.Series(range(113, 133), index=futures_index)) * 2
    joined, tradable, segment = splice_warmup_history(futures, earlier, symbol="ABCUSDT", source="spot")
    assert not tradable.loc[: futures.index.min() - pd.Timedelta(days=1)].any()
    assert tradable.loc[futures.index.min():].all()
    assert segment.adjustment_ratio == pytest.approx(2)


def test_import_requires_checksum(tmp_path: Path):
    path = tmp_path / "snapshot.csv"; path.write_text("symbol,fdv\nBTC,1\n")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert import_snapshot(path, source="vendor", expected_sha256=digest).attrs["source"] == "vendor"
    with pytest.raises(ValueError): import_snapshot(path, source="vendor", expected_sha256="bad")
