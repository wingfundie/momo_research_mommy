from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from binance.exceptions import BinanceAPIException, BinanceRequestException
from requests.exceptions import RequestException
from urllib3.exceptions import InsecureRequestWarning

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from momo_bot.binance_data import get_fresh_lookback_df
from momo_bot.candles import expected_last_complete_open_time
from momo_bot.data_store import _read_pickle_compat
from momo_bot.research.carver_v4 import PAIR_SYMBOLS
from momo_bot.exchange import get_binance_client
from momo_bot.research.funding import paginate_funding_history
from momo_bot.xsec20 import CONFIG_ID, XSec20Service


INPUTS = ROOT / "data_store/crypto_momentum_research/inputs"
PRICE_PATH = INPUTS / "crypto_research_prices_1d.pkl"
LEGACY_PRICE_PATH = ROOT / "data_store" / PRICE_PATH.name
OPEN_PATH = INPUTS / "portfolio_open_prices.parquet"
FUNDING_PATH = INPUTS / "funding_events.parquet"
warnings.simplefilter("ignore", InsecureRequestWarning)


def _retry(fetch, *args, **kwargs):
    for attempt in range(4):
        try:
            return fetch(*args, **kwargs)
        except (RequestException, BinanceRequestException, BinanceAPIException) as exc:
            if isinstance(exc, BinanceAPIException) and (
                exc.status_code < 500 and exc.status_code not in (408, 429)
                and exc.code not in (-1000, -1001, -1006, -1007, -1008)
            ):
                raise
            if attempt == 3:
                raise
            time.sleep(2**attempt + random.uniform(0, .25))


def _execution_opens(client, path, symbols, prices, required, now, failed):
    seed = INPUTS.parent / "carver_v4/exec_0100utc/pit_exec_0100utc_open.parquet"
    source = path if path.exists() else seed
    frame = _normalise_index(pd.read_parquet(source)) if source.exists() else pd.DataFrame()
    today = now.tz_convert("UTC").tz_localize(None).normalize()
    last = min(required + pd.Timedelta(days=1),
               today if now >= today.tz_localize("UTC") + pd.Timedelta(minutes=61)
               else today - pd.Timedelta(days=1))
    # Older clients without a kline endpoint can still use the seeded panel.
    if not hasattr(client, "futures_klines"):
        return frame
    additions = {}
    for symbol in symbols:
        previous = frame[symbol].last_valid_index() if symbol in frame else None
        first = previous + pd.Timedelta(days=1) if previous is not None else prices[symbol].first_valid_index()
        if first is None or first > last:
            continue
        try:
            bars = _retry(get_fresh_lookback_df, symbol, first + pd.Timedelta(hours=1),
                          freq="1h", client=client)
            if bars.empty:
                failed[f"exec_0100utc:{symbol}"] = f"Binance returned no 1h klines from {first.date()}"
                continue
            bars = _normalise_index(bars)
            opening = bars.loc[bars.index.hour == 1, "Open"].astype(float)
            opening.index = opening.index.normalize()
            series = opening.where(opening.gt(0) & np.isfinite(opening)).loc[first:last]
            if series.empty:
                failed[f"exec_0100utc:{symbol}"] = f"No 01:00 UTC opening bar found through {last.date()}"
                continue
            additions[symbol] = series
        except Exception as exc:
            failed[f"exec_0100utc:{symbol}"] = str(exc)
    if additions:
        frame = frame.combine_first(pd.DataFrame(additions))
    return frame.sort_index()


def _atomic_pickle(frame: pd.DataFrame, destination: Path) -> None:
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    try:
        frame.to_pickle(temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_parquet(frame: pd.DataFrame, destination: Path, *, index: bool = True) -> None:
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    try:
        frame.to_parquet(temporary, index=index)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _members() -> list[str]:
    universe = pd.read_csv(INPUTS / "current_universe_snapshot.csv")
    return sorted(
        universe.loc[
            universe["member"].astype(str).str.lower().isin(["true", "1"]),
            "symbol",
        ].astype(str)
    )


def _normalise_index(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result.index = pd.to_datetime(result.index, utc=True).tz_localize(None)
    return result.loc[~result.index.duplicated(keep="last")].sort_index()


def _historical_gaps(times, start, interval_hours):
    # The current exchange cadence is not a history of interval changes.
    return times.le(start) & times.diff().gt(pd.Timedelta(hours=max(8, interval_hours)))


def _funding_complete(funding: pd.DataFrame, symbol: str, required: pd.Timestamp, interval_hours: int) -> bool:
    if interval_hours <= 0 or 24 % interval_hours:
        raise ValueError(f"Unsupported Binance funding interval for {symbol}: {interval_hours}")
    start = pd.to_datetime(required, utc=True).normalize()
    expected = pd.date_range(start, start + pd.Timedelta(days=1), freq=f"{interval_hours}h", inclusive="left")
    rows = funding.loc[funding["symbol"].eq(symbol)].sort_values("funding_time")
    times = pd.to_datetime(rows["funding_time"], utc=True).dt.round("min")
    rates = pd.to_numeric(rows["funding_rate"], errors="coerce")
    if "mark_price" not in rows:
        return False
    marks = pd.to_numeric(rows["mark_price"], errors="coerce")
    marked = (np.isfinite(marks) & marks.gt(0)).fillna(False)
    valid = marked & np.isfinite(rates).fillna(False)
    history = (times < start) & marked.cummax()
    return (expected.isin(times[valid]).all()
            and valid[history].all()
            and not _historical_gaps(times, start, interval_hours).any())


def _merge_funding(funding, additions):
    keys = ["symbol", "funding_time"]
    rows = pd.concat([funding, *additions], ignore_index=True)
    marks = pd.to_numeric(rows["mark_price"], errors="coerce")
    valid = np.isfinite(marks) & marks.gt(0)
    # Keep the latest rate, but retain the last valid mark and its provenance.
    fields = [c for c in ("mark_price", "mark_price_source") if c in rows]
    repaired = rows.loc[valid].drop_duplicates(keys, keep="last").set_index(keys)
    latest = rows.drop_duplicates(keys, keep="last").set_index(keys)
    latest.loc[repaired.index, fields] = repaired[fields]
    return latest.sort_index().reset_index()


def _coverage_start(frame: pd.DataFrame, symbol: str, required: pd.Timestamp,
                    prices: pd.DataFrame | None = None) -> pd.Timestamp | None:
    if symbol not in frame or frame[symbol].first_valid_index() is None:
        return pd.Timestamp("2019-01-01")
    series = pd.to_numeric(frame[symbol], errors="coerce")
    series = series.where(series.gt(0) & series.lt(float("inf")))
    first = series.first_valid_index()
    if first is None:
        return pd.Timestamp("2019-01-01")
    if prices is not None and symbol in prices:
        first_close = prices[symbol].first_valid_index()
        if first_close is not None and first > first_close:
            return first_close
    expected = pd.date_range(first, required, freq="D")
    missing = series.reindex(expected).isna()
    return expected[missing][0] if missing.any() else None


def validate_refreshed_snapshot(snapshot, required: pd.Timestamp) -> None:
    if snapshot.manifest.get("refresh_error"):
        raise RuntimeError("XSec20 model rebuild failed; refusing cached fallback publication")
    if snapshot.manifest.get("config_id") != CONFIG_ID:
        raise RuntimeError(f"Unexpected XSec20 configuration: {snapshot.manifest.get('config_id')}")
    cutoff = pd.to_datetime(snapshot.manifest["data_cutoff"], utc=True).tz_localize(None)
    required = pd.to_datetime(required, utc=True).tz_localize(None)
    if cutoff != required:
        raise RuntimeError(f"XSec20 rebuild cutoff {cutoff} does not equal required candle {required}")


def refresh_daily_market_inputs(*, full_price_universe: bool, include_funding: bool) -> dict:
    required = expected_last_complete_open_time("1d")
    members = _members()
    quote_path = INPUTS / "portfolio_quote_volume.parquet"
    exec_path = INPUTS / "portfolio_exec_0100utc.parquet"
    staging = {path: path.with_name(path.name + ".staging")
               for path in (PRICE_PATH, OPEN_PATH, FUNDING_PATH, quote_path, exec_path)}

    def source(path):
        live = LEGACY_PRICE_PATH if path == PRICE_PATH and not path.exists() and LEGACY_PRICE_PATH.exists() else path
        partial = staging[path]
        if partial.exists() and (not live.exists() or partial.stat().st_mtime_ns >= live.stat().st_mtime_ns):
            return partial
        return live

    prices = _normalise_index(_read_pickle_compat(source(PRICE_PATH)))
    opens = _normalise_index(pd.read_parquet(source(OPEN_PATH)))
    # Keep the incomplete candle out of the daily panels. Its opening print
    # is already observable and needed for the inner TS drift at T+1.
    report_path = INPUTS / "refresh_coverage.json"
    next_day = required + pd.Timedelta(days=1)
    midnight = {}
    if report_path.exists():
        previous = json.loads(report_path.read_text(encoding="utf-8"))
        if previous.get("required_candle") == required.isoformat():
            midnight = previous.get("next_midnight_opens", {})
    quote_source = source(quote_path)
    volumes = (_normalise_index(pd.read_parquet(quote_source))
               if quote_source.exists() else pd.DataFrame(index=prices.index))
    client = get_binance_client()
    failed: dict[str, str] = {}
    exchange = {row["symbol"]: row for row in _retry(client.futures_exchange_info)["symbols"]}
    members = sorted(set(members) | {s for s in PAIR_SYMBOLS if s in exchange})
    symbols = sorted(set(prices.columns) | set(members)) if full_price_universe else members
    get_funding_info = getattr(client, "futures_v1_get_funding_info", None)
    funding_info = (
        _retry(get_funding_info) if get_funding_info is not None
        else _retry(client._request_futures_api, "get", "fundingInfo")
    )
    funding_intervals = {
        row["symbol"]: int(row["fundingIntervalHours"])
        for row in funding_info
    }
    terminal = {}
    required_symbols = []
    for symbol in symbols:
        status = exchange.get(symbol, {}).get("status")
        if symbol in members and status != "TRADING":
            failed[symbol] = f"Required portfolio contract status is not TRADING: {status}"
            continue
        if symbol not in members and status in {"SETTLING", "CLOSE", "DELIVERED", "PRE_SETTLE"}:
            terminal[symbol] = status
        elif symbol not in members and symbol not in exchange and symbol in prices and pd.to_numeric(prices[symbol], errors="coerce").gt(0).any():
            terminal[symbol] = "NOT_LISTED"
        else:
            required_symbols.append(symbol)
    for number, symbol in enumerate(required_symbols, 1):
        close_start = _coverage_start(prices, symbol, required)
        open_start = _coverage_start(opens, symbol, required, prices) if symbol in members else None
        starts = [value for value in (close_start, open_start) if value is not None]
        # Bootstrap the causal ADV window even if closes are already current.
        if symbol in members and symbol not in volumes:
            starts.append(required - pd.Timedelta(days=29))
        if not starts:
            continue
        start = min(starts)
        try:
            klines = _retry(get_fresh_lookback_df, symbol, start, freq="1d", client=client)
            if klines.empty:
                raise ValueError("Binance returned no daily klines")
            klines = _normalise_index(klines)
            if symbol in members and next_day in klines.index:
                price = float(klines.at[next_day, "Open"])
                if np.isfinite(price) and price > 0:
                    midnight[symbol] = price
            klines = klines.loc[:required]
            prices = prices.reindex(prices.index.union(klines.index))
            opens = opens.reindex(opens.index.union(klines.index))
            volumes = volumes.reindex(volumes.index.union(klines.index))
            if symbol not in volumes:
                volumes[symbol] = np.nan
            if "Quote asset volume" in klines:
                volumes.loc[klines.index, symbol] = klines["Quote asset volume"].astype(float)
            if symbol not in prices:
                prices[symbol] = np.nan
            prices.loc[klines.index, symbol] = klines["Close"].astype(float)
            if symbol in members:
                if symbol not in opens:
                    opens[symbol] = np.nan
                opens.loc[klines.index, symbol] = klines["Open"].astype(float)
        except Exception as exc:
            failed[symbol] = str(exc)
        if number % 50 == 0:
            print(f"daily klines {number}/{len(symbols)}", flush=True)
        time.sleep(0.02)

    prices = prices.apply(pd.to_numeric, errors="coerce").sort_index()
    opens = opens.apply(pd.to_numeric, errors="coerce").sort_index()
    missing_close = [symbol for symbol in required_symbols if _coverage_start(prices, symbol, required) is not None]
    missing_open = [symbol for symbol in members if _coverage_start(opens, symbol, required, prices) is not None]
    now = pd.Timestamp.now(tz="UTC")
    exec_members = [s for s in members if s in required_symbols and s in prices]
    execution = _execution_opens(client, source(exec_path), exec_members,
                                 prices, required, now, failed)
    settled_after_0105 = now >= next_day.tz_localize("UTC") + pd.Timedelta(hours=1, minutes=5)
    exec_required_date = next_day if settled_after_0105 else required
    missing_exec: list[str] = []
    if hasattr(client, "futures_klines"):
        for symbol in exec_members:
            val = (
                execution.at[exec_required_date, symbol]
                if symbol in execution.columns and exec_required_date in execution.index
                else np.nan
            )
            if not (pd.notna(val) and np.isfinite(float(val)) and float(val) > 0):
                missing_exec.append(symbol)
    funding_added = 0
    funding = pd.read_parquet(source(FUNDING_PATH))
    funding["funding_time"] = pd.to_datetime(funding["funding_time"], utc=True)
    if include_funding:
        additions = []
        for number, symbol in enumerate(members, 1):
            if symbol not in required_symbols:
                continue
            existing = funding.loc[funding["symbol"].eq(symbol), "funding_time"]
            ordered = existing.sort_values().dt.round("min")
            gaps = _historical_gaps(ordered, required.tz_localize("UTC"), funding_intervals.get(symbol, 8))
            gap_start = ordered.shift(1).loc[gaps].min() if gaps.any() else pd.NaT
            start = (
                gap_start + pd.Timedelta(milliseconds=1) if pd.notna(gap_start)
                else existing.max() + pd.Timedelta(milliseconds=1) if not existing.empty
                else pd.Timestamp("2019-01-01", tz="UTC")
            )
            start = min(start, required.tz_localize("UTC"))
            if start >= now:
                continue
            try:
                fresh = _retry(
                    paginate_funding_history, client.futures_funding_rate,
                    symbol,
                    start,
                    now,
                )
                if not fresh.empty:
                    additions.append(fresh)
            except Exception as exc:
                failed[f"funding:{symbol}"] = str(exc)
            if number % 25 == 0:
                print(f"funding {number}/{len(members)}", flush=True)
            time.sleep(0.02)
        if additions:
            funding_added = sum(len(frame) for frame in additions)
            funding = _merge_funding(funding, additions)

    _atomic_parquet(volumes.sort_index(), staging[quote_path])
    _atomic_parquet(execution, staging[exec_path])
    _atomic_pickle(prices, staging[PRICE_PATH])
    _atomic_parquet(opens, staging[OPEN_PATH])
    if include_funding:
        _atomic_parquet(funding, staging[FUNDING_PATH], index=False)
    funding_missing = [
        symbol for symbol in members
        if not _funding_complete(funding, symbol, required, funding_intervals.get(symbol, 8))
    ]
    report = {
        "required_candle": required.isoformat(),
        "next_midnight_opens": midnight,
        "missing_close": missing_close,
        "exec_0100utc_through": str(execution.index.max()) if not execution.empty else None,
        "exec_0100utc_required_date": exec_required_date.isoformat(),
        "missing_exec_0100utc": missing_exec,
        "missing_open": missing_open,
        "missing_funding": funding_missing,
        "terminal_symbols": terminal,
        "funding_interval_hours": {symbol: funding_intervals.get(symbol, 8) for symbol in members},
        "failures": failed,
        "status": "incomplete" if missing_close or missing_open or missing_exec or funding_missing or failed else "complete",
    }
    temporary = report_path.with_name(f".{report_path.name}.{os.getpid()}.tmp")
    if report["status"] == "complete":
        # Readers must reject an interrupted multi-file promotion.
        temporary.write_text(json.dumps({**report, "status": "promoting"}), encoding="utf-8")
        os.replace(temporary, report_path)
        for live, partial in staging.items():
            if live != FUNDING_PATH or include_funding or source(live) == partial:
                os.replace(partial, live)
            else:
                partial.unlink(missing_ok=True)
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(temporary, report_path)
    if report["status"] != "complete":
        raise RuntimeError(f"Daily XSec20 inputs are incomplete; partial progress retained: {json.dumps(report)}")
    return {
        "required_candle": required.isoformat(),
        "model_symbols": len(members),
        "price_symbols": len(symbols),
        "funding_events_added": funding_added,
        "coverage": report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Refresh completed daily XSec20 inputs and rebuild the Telegram runtime snapshot."
    )
    parser.add_argument(
        "--model-universe-only",
        action="store_true",
        help="Refresh current portfolio members only. The default refreshes the full calibration panel.",
    )
    parser.add_argument("--skip-funding", action="store_true")
    parser.add_argument(
        "--refresh-universe",
        action="store_true",
        help="Rebuild the point-in-time universe first; intended for the monthly scheduled run.",
    )
    args = parser.parse_args()

    if args.refresh_universe:
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/build_crypto_research_inputs.py"),
                "--prices",
                str(PRICE_PATH if PRICE_PATH.exists() else LEGACY_PRICE_PATH),
                "--output",
                str(INPUTS),
            ],
            cwd=ROOT,
            check=True,
            timeout=3600,
        )

    refresh = refresh_daily_market_inputs(
        full_price_universe=not args.model_universe_only,
        include_funding=not args.skip_funding,
    )
    snapshot = XSec20Service(root=ROOT).get_snapshot(refresh=True)
    validate_refreshed_snapshot(snapshot, pd.Timestamp(refresh["required_candle"]))
    output = {
        **refresh,
        "config_id": snapshot.manifest["config_id"],
        "data_cutoff": snapshot.manifest["data_cutoff"],
        "validation_net_sharpe": snapshot.manifest["validation_net_sharpe"],
        "holdout_net_sharpe": snapshot.manifest["holdout_net_sharpe"],
    }
    print(json.dumps(output, indent=2, default=str))


if __name__ == "__main__":
    main()
