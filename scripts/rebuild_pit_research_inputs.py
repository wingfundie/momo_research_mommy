"""Rebuild Binance USD-M research panels using completed UTC candles only.

Run without arguments to build. --collect warms the local public data cache.
--membership reapplies the exclusion rule to the archived panels without network access.
--verify checks the published price archives and causal monthly membership.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import shutil
import sys
import threading
import time
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from momo_bot.data_store import _read_pickle_compat
from momo_bot.research.universe import build_pit_liquidity_universe, EXCLUDED_BASES
from scripts.backfill_funding_mark_prices import fetch_symbol_marks

DATA = ROOT / "data_store"
BASE = DATA / "crypto_momentum_research"
INPUT = BASE / "inputs"
PIT = BASE / "inputs_pit_v2"
CACHE = PIT / "_cache"
CLOSE = DATA / "crypto_research_prices_1d.pkl"
OPEN = INPUT / "portfolio_open_prices.parquet"
FUND = INPUT / "funding_events.parquet"
FEES = INPUT / "commission_rates.csv"
START = pd.Timestamp("2019-09-08")
DAY = pd.Timedelta(days=1)
API = "https://fapi.binance.com/fapi/v1/"
S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/"
VISION = "https://data.binance.vision/"
KEY = "LUNA FTT FTM MATIC WAVES OMG EOS REN OCEAN AGIX RNDR".split()
SEEDS = set(KEY + """SRM RAY LINA UNFI LOOM BOND FRONT STRAX KLAY REEF BAL ANT DGB SC BTS MIR ANC
WOO TOMO CVC BLZ DAR AMB STMX KEY LIT ORBS COMBO BUSD COQ FLM HNT TLM AKRO LEVER BADGER ALPHA NULS
TROY VIDT BURGER ALPACA NEIROETH UXLINK 1000X BNX MKR COMP SNX KNC BAND RLC SXP KAVA ZRX IOST ONT
ZIL BAT ENJ CHZ MANA SAND AXS GALA APE GMT STEPN C98 DYDX IMX LRC ROSE CELR CHR COTI CTK CTSI DUSK
GTC HBAR HOT ICP IOTA KSM MASK MTL NKN OGN ONE PEOPLE QNT RSR RUNE SKL STORJ SUSHI THETA TRB XTZ YFI""".split())
CHECK = "BTCUSDT ETHUSDT SOLUSDT XRPUSDT HYPEUSDT ZECUSDT".split()
local = threading.local()


def backup():
    dest = BASE / "inputs_backup_pre_v2"
    dest.mkdir(exist_ok=True)
    for src in (CLOSE, OPEN, FUND, FEES):
        target = dest / src.name
        if not target.exists():
            with src.open("rb") as reader, target.open("xb") as writer:
                shutil.copyfileobj(reader, writer)
        if target.stat().st_size == 0:
            raise ValueError(f"Empty backup {target}")


def ms(ts):
    return pd.Timestamp(ts).value // 1_000_000


class Pace:
    def __init__(self):
        self.lock = threading.Lock()
        self.next = 0

    def wait(self, seconds):
        with self.lock:
            time.sleep(max(0, self.next - time.monotonic()))
            self.next = time.monotonic() + seconds


weight, funding = Pace(), Pace()


def request(url, path, params=None, *, allow_missing=False):
    if path.exists():
        return path.read_bytes()
    if not hasattr(local, "client"):
        local.client = requests.Session()
    for attempt in range(6):
        try:
            if url.endswith("/fundingRate"):
                funding.wait(0.63)
            elif url.startswith(API):
                limit = (params or {}).get("limit", 1)
                weight.wait((10 if limit > 1000 else 5 if limit >= 500 else 2) / 35)
            r = local.client.get(url, params=params, timeout=(10, 40))
            if allow_missing and (r.status_code == 404 or
                                  (r.status_code == 400 and r.json().get("code") in (-1121, -1122))):
                if path.suffix == ".json":
                    path.write_bytes(b"[]")
                return None
            if r.status_code in (418, 429):
                delay = max(int(r.headers.get("Retry-After", 60)), 5)
                print("throttled", r.status_code, delay, flush=True)
                time.sleep(delay)
            r.raise_for_status()
            if path.suffix == ".json":
                r.json()
            elif path.suffix == ".xml":
                ET.fromstring(r.content)
            elif path.suffix == ".zip":
                with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                    z.read(z.namelist()[0])
            tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
            tmp.write_bytes(r.content)
            tmp.replace(path)
            return r.content
        except (requests.RequestException, ValueError, ET.ParseError, zipfile.BadZipFile):
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)


def listing(prefix, label):
    params = {"list-type": 2, "prefix": prefix, "delimiter": "/"}
    keys = []
    for i in range(100):
        doc = ET.fromstring(request(S3, CACHE / f"{label}_{cut.date()}_{i}.xml", params))
        keys.extend(e.text for e in doc.findall(".//{*}CommonPrefixes/{*}Prefix"))
        keys.extend(e.text for e in doc.findall(".//{*}Contents/{*}Key"))
        if doc.findtext("{*}IsTruncated") != "true":
            return keys
        params["continuation-token"] = doc.findtext("{*}NextContinuationToken")
    raise ValueError(prefix)


def discover():
    info = json.loads(request(API + "exchangeInfo", CACHE / f"info_{cut.date()}.json"))
    status = {r["symbol"]: r["status"] for r in info["symbols"]
              if r["quoteAsset"] == "USDT" and r["contractType"] == "PERPETUAL"}
    archived = {k.rstrip("/").split("/")[-1] for k in listing("data/futures/um/monthly/klines/", "um")}
    all_names = (archived | set(status) | set(_read_pickle_compat(CLOSE))
                 | set(_read_pickle_compat(DATA / "crypto_tickers_1d.pkl"))
                 | {b + "USDT" for b in SEEDS})
    tradfi = {r["symbol"] for r in info["symbols"] if r["contractType"] == "TRADIFI_PERPETUAL"}
    names = {s for s in all_names - tradfi if s.endswith("USDT") and s.isalnum()}
    print("discovery", len(status), len(archived & names), len(names), flush=True)
    return status, archived & names, names


def pages(symbol, is_funding=False, start=START):
    endpoint = "fundingRate" if is_funding else "klines"
    limit = 1000 if is_funding else 1500
    lo, hi = ms(start), ms(cut + DAY) - 1
    rows = []
    while lo <= hi:
        params = dict(symbol=symbol, limit=limit, startTime=lo, endTime=hi)
        if not is_funding:
            params["interval"] = "1d"
        path = CACHE / f"{endpoint}_{symbol}_{lo}_{hi}.json"
        data = request(API + endpoint, path, params, allow_missing=True)
        page = json.loads(data) if data else []
        if not page:
            break
        rows.extend(page)
        cursor = page[-1]["fundingTime" if is_funding else 0]
        if cursor < lo:
            raise ValueError(symbol)
        lo = cursor + 1
        if len(page) < limit:
            break
    return rows


def collect():
    status, archived, names = discover()
    existing = pd.read_parquet(FUND)
    last = existing.groupby("symbol").funding_time.max()
    order = sorted(names, key=lambda s: (s not in last, s[:-4] not in KEY, s))
    def rates(s):
        start = last[s].tz_localize(None).floor("D") if s in last else START
        return len(pages(s, True, start))
    def batch(label, worker, n):
        with ThreadPoolExecutor(n) as pool:
            for i, (s, size) in enumerate(zip(order, pool.map(worker, order)), 1):
                if not size or i % 50 == 0:
                    print(label, i, s, size, flush=True)
    with ThreadPoolExecutor(2) as pool:
        task = pool.submit(batch, "funding", rates, 2)
        batch("prices", lambda s: len(pages(s)), 4)
        task.result()


def archive_rows(s, kind, need, frequency="monthly"):
    prefix = f"data/futures/um/{frequency}/{kind}/{s}/"
    if kind == "klines":
        prefix += "1d/"
    daily = frequency == "daily"
    files = listing(prefix, f"daily_{s}" if daily else f"{kind}_{s}")
    for key in files:
        if not key.endswith(".zip") or not need(key[-14:-4] if daily else key[-11:-4]):
            continue
        blob = request(VISION + key, CACHE / key.split("/")[-1])
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            with z.open(z.namelist()[0]) as source:
                for row in csv.reader(io.TextIOWrapper(source, encoding="utf-8-sig")):
                    if row and row[0].isdigit():
                        yield row


def read_bars(rows):
    lo, hi = ms(START), ms(cut + DAY)
    records = [(int(r[0]), float(r[1]), float(r[4]), float(r[7])) for r in rows
               if lo <= int(r[0]) < hi and float(r[7]) > 0]
    df = pd.DataFrame(records, columns=["date", "open", "close", "volume"])
    df.index = pd.to_datetime(df.pop("date"), unit="ms")
    if not (df > 0).all().all() or df.index.has_duplicates:
        raise ValueError("Invalid daily bars")
    return df.sort_index()


def daily_panels():
    status, archived, candidates = discover()
    names = sorted(candidates)
    def load(s):
        rows = pages(s)
        bars = read_bars(rows)
        if s in archived:
            # Relisted contracts can lose their entire earlier listing on fapi.
            # Inspect the archive even when the REST response is nonempty.
            raw_days = pd.to_datetime([r[0] for r in rows], unit="ms")
            missing = set(pd.date_range(START, cut).difference(raw_days).strftime("%Y-%m"))
            if not bars.empty:
                last = bars.index.max()
                gaps = pd.date_range(bars.index.min(), last).difference(bars.index)
                missing.update(gaps.strftime("%Y-%m"))
                if status.get(s) != "TRADING":
                    missing.add(last.strftime("%Y-%m"))
            archive = list(archive_rows(s, "klines", missing.__contains__))
            # Vision can stop publishing monthly files before the final
            # trading day. Check daily archives for missing boundary months
            # and holes inside older listings, including zero-volume stubs.
            available = raw_days.union(pd.to_datetime([int(r[0]) for r in archive], unit="ms"))
            if archive and (not rows or available.to_series().diff().gt(DAY).any()):
                end = cut if not rows else available.max()
                absent = set(pd.date_range(available.min(), end).difference(available).strftime("%Y-%m-%d"))
                if absent:
                    archive.extend(archive_rows(s, "klines", absent.__contains__, "daily"))
            extra = read_bars(archive)
            if not extra.empty:
                bars = extra if bars.empty else pd.concat(
                    [bars, extra.loc[~extra.index.isin(bars.index)]]).sort_index()
        return bars
    with ThreadPoolExecutor(4) as pool:
        data = {}
        for i, (s, bars) in enumerate(zip(names, pool.map(load, names)), 1):
            if not bars.empty:
                data[s] = bars
            if i % 50 == 0 or bars.empty:
                print("archive check", i, s, len(bars), flush=True)
    days = pd.date_range(START, cut)
    close, op, volume = (pd.DataFrame({s: b[k] for s, b in data.items()}, index=days)
                         for k in ("close", "open", "volume"))
    missing = [s for s in status if status[s] == "TRADING" and s not in close.loc[cut].dropna()]
    if missing:
        raise ValueError(f"Active symbols missing cutoff candle: {missing}")
    return close, op, volume, status, sorted(set(names) - set(data))


def fees(names):
    out = pd.read_csv(FEES).set_index("symbol").reindex(names)
    fallback = out.error.notna() | out.maker.isna() | out.taker.isna() | out.source.ne("binance_api")
    out.loc[fallback, ["maker", "taker", "source"]] = [0.0002, 0.0005, "public_default"]
    out["error"] = ""
    return out.rename_axis("symbol").reset_index()


class Hourly:
    def __init__(self, endpoint):
        self.endpoint = endpoint

    def futures_mark_price_klines(self, **params):
        path = CACHE / (self.endpoint + "_" + "_".join(map(str, params.values())) + ".json")
        return json.loads(request(API + self.endpoint, path, params, allow_missing=True) or b"[]")


def repair_marks(events):
    events = events.copy()
    events["mark_price_source"] = events.mark_price_source.fillna("binance_funding_history")
    events.loc[~events.mark_price.gt(0), "mark_price"] = np.nan
    for endpoint, source in [("markPriceKlines", "binance_mark_price_kline_1h_open"),
                             ("klines", "kline_proxy")]:
        for s, group in events[events.mark_price.isna()].groupby("symbol"):
            times = group.funding_time.dt.floor("h")
            marks = fetch_symbol_marks(Hourly(endpoint), s, times.min(), times.max())
            mapped = times.map(marks)
            idx = mapped[mapped.gt(0)].index
            events.loc[idx, "mark_price"] = mapped.loc[idx]
            events.loc[idx, "mark_price_source"] = source
            print("mark repair", s, source, len(idx), "/", len(times), flush=True)
    # A pre-listing settlement has no causal price. Preserve the reported rate
    # in canonical history with an explicit non-tradable label, never in PIT.
    for s, group in events[events.mark_price.isna()].groupby("symbol"):
        t = group.funding_time.min().floor("h")
        marks = fetch_symbol_marks(Hourly("markPriceKlines"), s, t, t + DAY)
        if len(group) != 1 or marks.empty or marks.index[0] <= t or t != events.loc[
                events.symbol.eq(s), "funding_time"].min().floor("h"):
            raise ValueError(f"Unresolved mark {s} {t}")
        events.loc[group.index, "mark_price"] = marks.iloc[0]
        events.loc[group.index, "mark_price_source"] = "prelisting_first_mark_not_tradable"
    return events


def api_events(s, start):
    rows = pages(s, True, start)
    frame = pd.DataFrame([(r["fundingTime"], float(r["fundingRate"]), float(r.get("markPrice") or 0))
                          for r in rows if r["symbol"] == s],
                         columns=["funding_time", "funding_rate", "mark_price"])
    frame["funding_time"] = pd.to_datetime(frame.funding_time, unit="ms", utc=True)
    frame["symbol"] = s
    frame["mark_price_source"] = "binance_funding_history"
    return frame


def canonical_events():
    existing = pd.read_parquet(FUND)
    existing = existing[existing.funding_time < (cut + DAY).tz_localize("UTC")]
    last = existing.groupby("symbol").funding_time.max()
    new = [api_events(s, t.tz_localize(None).normalize()) for s, t in last.items()
           if t.date() <= cut.date()]
    result = pd.concat([existing] + new, ignore_index=True)
    result = result.drop_duplicates(["symbol", "funding_time"], keep="last")
    return repair_marks(result.sort_values(["symbol", "funding_time"]).reset_index(drop=True))


EXCLUSIONS = EXCLUDED_BASES | {"USTC"}


def _split_spells(close, volumes):
    # Distinct trading spells can represent unrelated assets with the same
    # ticker. Give each new spell its own warmup and no incumbent privilege.
    prices = close.copy()
    turnover = volumes.copy()
    aliases = {}
    starts = close.notna() & close.shift().isna()
    for s in starts.columns[starts.sum() > 1]:
        if s[:-4] in EXCLUSIONS:
            continue
        for i, t in enumerate(starts.index[starts[s]][1:], 1):
            label = f"{s}#{i}"
            prev = aliases.get(s, [s])[-1]
            for panel in (prices, turnover):
                panel[label] = panel[prev].where(panel.index >= t)
                panel.loc[t:, prev] = np.nan
            aliases.setdefault(s, []).append(label)
    return prices, turnover, aliases


def universe(close, volumes, floor):
    prices, turnover, aliases = _split_spells(close, volumes)
    chosen = build_pit_liquidity_universe(
        prices, turnover, min_median_quote_volume_usd=floor, excluded_bases=EXCLUSIONS,
    )
    chosen &= prices.notna()
    for s, labels in aliases.items():
        chosen[s] = chosen[[s, *labels]].any(axis=1)
    return chosen[close.columns]


def static_members():
    frame = pd.read_csv(INPUT / "current_universe_snapshot.csv")
    return frame.loc[frame.member.astype(str).str.lower().isin(["1", "true"]), "symbol"].tolist()


def performance(close, members, static):
    daily = close.pct_change(fill_method=None)
    series = pd.DataFrame({
        "pit_universe_10m": daily.where(members).mean(axis=1),
        "static_top100_fdv": static[static_members()].pct_change(fill_method=None).mean(axis=1),
    })
    result = {}
    for year, frame in series.loc["2021":].groupby(lambda day: day.year):
        if frame.isna().any().any():
            raise ValueError(f"Missing benchmark days in {year}")
        returns = (1 + frame).prod().pow(365 / len(frame)) - 1
        result[str(year)] = dict(days=len(frame), **returns.to_dict(),
                                 pit_minus_static_pp=float(100 * (returns.iloc[0] - returns.iloc[1])))
    return result


def additional_events(s, prices):
    days = prices.dropna().index
    df = api_events(s, START)
    dates = df.funding_time.dt.tz_localize(None).dt.normalize()
    df = df[dates.isin(days)].copy()
    # REST sometimes retains only a relisting. Fetch missing months by key
    # and merge by scheduled hour (source clocks can differ by milliseconds).
    gaps = days.difference(dates)
    if len(gaps):
        months = set(gaps.strftime("%Y-%m"))
        rows = [(int(r[0]), float(r[2])) for r in archive_rows(s, "fundingRate", months.__contains__)]
        if rows:
            extra = pd.DataFrame(rows, columns=["funding_time", "funding_rate"])
            extra["funding_time"] = pd.to_datetime(extra.funding_time, unit="ms", utc=True)
            extra["symbol"] = s
            extra["mark_price"] = np.nan
            extra["mark_price_source"] = "kline_proxy"
            extra = extra[extra.funding_time.dt.tz_localize(None).dt.normalize().isin(days)]
            df = pd.concat([df, extra], ignore_index=True)
    df = df[~df.funding_time.dt.floor("h").duplicated()].copy()
    proxy = ~df.mark_price.gt(0)
    df.loc[proxy, "mark_price"] = df.loc[proxy, "funding_time"].dt.tz_localize(None).dt.normalize().map(prices)
    df.loc[proxy, "mark_price_source"] = "kline_proxy"
    return df


def pit_events(canonical, op):
    canonical = canonical[canonical.mark_price_source.ne("prelisting_first_mark_not_tradable")]
    groups = dict(tuple(canonical.groupby("symbol")))
    def load(s):
        if s not in groups:
            return additional_events(s, op[s])
        df = groups[s]
        days = df.funding_time.dt.tz_localize(None).dt.normalize()
        valid = op[s].dropna().index
        if len(valid[valid >= days.min()].difference(days)) or valid.min() < days.min() - 2 * DAY:
            supplement = additional_events(s, op[s])
            supplement = supplement[~supplement.funding_time.dt.floor("h").isin(df.funding_time.dt.floor("h"))]
            return pd.concat([df[days.isin(valid)], supplement], ignore_index=True)
        return df[days.isin(valid)]
    with ThreadPoolExecutor(6) as pool:
        frames = []
        for i, frame in enumerate(pool.map(load, op.columns), 1):
            if len(frame):
                frames.append(frame)
            if i % 50 == 0:
                print("assembled funding", i, flush=True)
    return pd.concat(frames, ignore_index=True)[canonical.columns].sort_values(
        ["symbol", "funding_time"], ignore_index=True)


def coverage(events, close, members):
    days = events.funding_time.dt.tz_localize(None).dt.normalize()
    counts = events.groupby([days, "symbol"]).size().unstack(fill_value=0)
    counts = counts.reindex(index=close.index, columns=close.columns, fill_value=0)
    trading = close.notna()
    result = {}
    for year in close.index.year.unique():
        t, m, n = (d.loc[str(year)] for d in (trading, members, counts))
        data = pd.DataFrame(dict(traded_days=t.sum(), covered_days=(t & n.gt(0)).sum(),
                                 events=n.sum(), member_days=m.sum(),
                                 covered_member_days=(m & n.gt(0)).sum()))
        for s, row in data[data.traded_days.gt(0)].iterrows():
            result.setdefault(s, {})[str(year)] = {
                **{k: int(v) for k, v in row.items()},
                "coverage_pct": float(100 * row.covered_days / row.traded_days),
                "member_coverage_pct": float(100 * row.covered_member_days / row.member_days)
                if row.member_days else None,
            }
    total = int(trading.sum().sum())
    valid = int((counts.gt(0) & trading).sum().sum())
    missing = members & counts.eq(0)
    uncovered = trading & counts.eq(0)
    return dict(events=len(events), traded_days=total, covered_days=valid,
                coverage_pct=100 * valid / total, member_days=int(members.sum().sum()),
                uncovered_member_days=int(missing.sum().sum()),
                dates_without_settlements={s: list(uncovered.index[uncovered[s]].strftime("%Y-%m-%d"))
                                           for s in uncovered.columns[uncovered.any()]},
                uncovered_members=missing.sum()[missing.any()].to_dict(),
                mark_sources=events.mark_price_source.value_counts().to_dict(),
                definition="Share of traded UTC days with >=1 reported settlement. Member days use the 10m mask.",
                by_symbol_year=result)


def spans(close, members):
    out = {}
    for s in close:
        x = close[s].dropna()
        out[s] = dict(first=str(x.index[0].date()), last=str(x.index[-1].date()),
                      days=len(x), member_days=int(members[s].sum()),
                      terminal_return=float(x.iloc[-1] / x.iloc[-2] - 1)
                      if len(x) >= 2 and x.index[-1] - x.index[-2] == DAY else None)
    return out


def canonical_prices(close, op):
    original = _read_pickle_compat(CLOSE)
    if original.index.max() > cut:
        raise ValueError("Refusing to shorten the canonical history")
    # Preserve canonical identities and inception dates. Prior contracts that
    # reused the ticker are available only in the historical research panels.
    current = close[original.columns].copy()
    for s in original:
        start = original[s].first_valid_index()
        if start is not None:
            current.loc[current.index < start, s] = np.nan
    opens = op[pd.read_parquet(OPEN).columns].where(current.notna())
    return current, opens


def invalid_marks(frame):
    return int((~np.isfinite(frame.mark_price) | frame.mark_price.le(0)).sum())


def check_data(canonical, opens, rates, costs, close, op, volume, pit_rates, pit_costs, members, low):
    static = static_members()
    if len(static) != 100 or not set(static).issubset(opens):
        raise ValueError("Static benchmark must use all 100 snapshot members")
    days = pd.date_range(START, cut)
    for panel in (canonical, opens, close, op, volume, members, low):
        if not panel.index.equals(days) or panel.columns.has_duplicates:
            raise ValueError("Misaligned daily dates or duplicate symbols")
    for mask in (members, low):
        if not mask.columns.equals(close.columns) or mask.sum(axis=1).max() > 100:
            raise ValueError("Membership axis or size error")
    for panel in (close, op, volume, canonical, opens):
        if (panel.le(0) | np.isinf(panel)).any().any():
            raise ValueError("Invalid price or volume")
    for frame in (rates, pit_rates):
        if (not np.isfinite(frame.funding_rate).all() or frame.funding_time.isna().any()
                or frame.duplicated(["symbol", "funding_time"]).any()
                or frame.funding_time.max().date() != cut.date()):
            raise ValueError("Invalid funding rows or cutoff")
    exclusions = [s for s in close.columns if s[:-4] in EXCLUSIONS]
    latest = rates.groupby("symbol").funding_time.max().dt.date
    stats = {
        "canonical_invalid_marks": invalid_marks(rates),
        "pit_invalid_marks": invalid_marks(pit_rates),
        "canonical_missing_opens": int((canonical[opens.columns].notna() & opens.isna()).sum().sum()),
        "pit_missing_opens": int((close.notna() & op.isna()).sum().sum()),
        "pit_missing_volume": int((close.notna() & volume.isna()).sum().sum()),
        "pit_10m_missing_member_opens": int((members & op.isna()).sum().sum()),
        "pit_1m_missing_member_opens": int((low & op.isna()).sum().sum()),
        "excluded_member_days_10m": int(members[exclusions].sum().sum()),
        "excluded_member_days_1m": int(low[exclusions].sum().sum()),
        "static_missing_cutoff_funding": int(latest.reindex(static).ne(cut.date()).sum()),
        "static_missing_cutoff_prices": int(canonical.loc[cut, static].isna().sum()),
    }
    if any(stats.values()):
        raise ValueError(stats)
    days_with_funding = pit_rates.groupby(
        [pit_rates.funding_time.dt.tz_localize(None).dt.normalize(), "symbol"]
    ).size().unstack(fill_value=0).reindex(index=days, columns=close.columns, fill_value=0).gt(0)
    for name, mask in [("10m", members), ("1m", low)]:
        stats[f"pit_{name}_uncovered_funding_days"] = int((mask & ~days_with_funding).sum().sum())
    if (members | low).any().loc[~days_with_funding.any()].any():
        raise ValueError("A selected contract has no funding history")
    for frame, symbols in [(costs, opens.columns), (pit_costs, close.columns)]:
        if (frame.symbol.duplicated().any() or set(symbols).difference(frame.symbol)
                or not np.isfinite(frame[["maker", "taker"]]).all().all()):
            raise ValueError("Missing or invalid commissions")
    stats["HUSDT_gap"] = float(opens.loc["2025-07-04", "HUSDT"] / canonical.loc["2025-07-03", "HUSDT"] - 1)
    if not abs(stats["HUSDT_gap"]) < 0.01:
        raise ValueError(stats)
    majors = [b + "USDT" for b in KEY]
    for s in majors:
        if s not in close or s not in op or close[s].count() < 2 or not close[s].notna().equals(op[s].notna()):
            raise ValueError(f"Incomplete opening/closing price archive for {s}")
    stats["key_member_days"] = {s: int(members[s].sum()) for s in majors}
    stats["min_eligible_rank"] = minimum_eligible_ranks(close, volume, majors)
    stats["rule_consistent_exclusions"] = []
    stats["failed_membership_checks"] = []
    for s, rank in stats["min_eligible_rank"].items():
        held = stats["key_member_days"][s] > 0
        if rank is None or (rank <= 90) != held:
            stats["failed_membership_checks"].append(s)
        elif not held:
            stats["rule_consistent_exclusions"].append(s)
    stats["continuous"] = {}
    for s in CHECK:
        start = canonical[s].first_valid_index()
        times = rates.loc[rates.symbol == s, "funding_time"].dt.tz_localize(None).dt.floor("h")
        expected = pd.date_range(start, cut)
        fdays = pd.date_range(times.min().normalize(), cut)
        actual = pd.DatetimeIndex(times.dt.normalize().unique()).sort_values()
        if (not fdays.equals(actual) or times.diff().max() > pd.Timedelta(hours=8)
                or times.max() < cut + pd.Timedelta(hours=16)
                or not canonical[s].dropna().index.equals(expected)
                or not opens[s].dropna().index.equals(expected)
                or not op[s].dropna().index.equals(expected)
                or not close[s].dropna().index.equals(expected)
                or not pit_rates.loc[pit_rates.symbol.eq(s), "funding_time"].reset_index(drop=True).equals(
                    rates.loc[rates.symbol.eq(s), "funding_time"].reset_index(drop=True))):
            raise ValueError(f"Continuity check failed for {s}")
        stats["continuous"][s] = dict(price_days=len(expected), funding_days=len(fdays),
                                      events=len(times), first_funding=str(times.min()),
                                      last_funding=str(times.max()), daily_coverage_pct=100)
    stats.update(canonical_events=len(rates), pit_events=len(pit_rates),
                 canonical_open_symbols=len(opens.columns), static_members=len(static),
                 grass_first_open=str(opens.GRASSUSDT.first_valid_index().date()),
                 pit_symbols=len(close.columns), delisted_symbols=int(close.iloc[-1].isna().sum()),
                 member_days_10m=int(members.sum().sum()), member_days_1m=int(low.sum().sum()))
    return stats


PIT_FILES = ["pit_close_prices.parquet", "pit_open_prices.parquet", "pit_quote_volume.parquet",
             "pit_funding_events.parquet", "pit_commission_rates.csv",
             "pit_universe_10m.parquet", "pit_universe_1m.parquet"]
# Masks and manifest behind the gold-free v2 studies, kept so those runs stay reproducible.
NO_GOLD = PIT / "membership_no_gold"


def read(path):
    return pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)


def canonical_through_cutoff():
    """The live refresh keeps appending to these files. Compare only the archived span."""
    rates = read(FUND)
    return (_read_pickle_compat(CLOSE).loc[:cut], read(OPEN).loc[:cut],
            rates[rates.funding_time < (cut + DAY).tz_localize("UTC")], read(FEES))


def membership_fields(close, volume, rates, members, current):
    """Every manifest entry that depends on the monthly masks."""
    histories = spans(close, members)
    return dict(
        symbol_history=histories,
        key_delisted={s: histories[s] for s in [b + "USDT" for b in KEY]},
        membership=dict(floors_usdt=[10_000_000, 1_000_000], median_days=30, minimum_history=90,
                        entry_rank=90, exit_rank=110, cap=100, excluded_bases=sorted(EXCLUSIONS),
                        method="Phase 1 monthly selection using completed history. Reset at trading gaps. Mask non-trading days.",
                        ftt_eligible_months=rank_audit(close, volume, "FTTUSDT"),
                        paxg_eligible_months=rank_audit(close, volume, "PAXGUSDT")),
        funding_coverage=coverage(rates, close, members),
        annualized_equal_weight=performance(close, members, current),
    )


def rebuild_membership():
    manifest = json.loads((PIT / "pit_manifest.json").read_bytes())
    if "PAXG" in manifest["membership"]["excluded_bases"]:
        NO_GOLD.mkdir(exist_ok=True)
        for name in (*PIT_FILES[5:], "pit_manifest.json"):
            shutil.copy2(PIT / name, NO_GOLD / name)
    current, opens, canonical_rates, costs = canonical_through_cutoff()
    close, op, volume, rates, pit_costs = (read(PIT / name) for name in PIT_FILES[:5])
    masks = [universe(close, volume, floor) for floor in (10_000_000, 1_000_000)]
    stats = check_data(current, opens, canonical_rates, costs, close, op, volume, rates, pit_costs, *masks)
    manifest.update(membership_fields(close, volume, rates, masks[0], current), verification=stats)
    save_frames({PIT / name: mask for name, mask in zip(PIT_FILES[5:], masks)}, manifest)
    print(json.dumps(stats, indent=2))


def verify():
    current, opens, canonical_rates, costs = canonical_through_cutoff()
    frames = [read(PIT / name) for name in PIT_FILES]
    close, _, volume, rates, _, members, low = frames
    meta = json.loads((PIT / "pit_manifest.json").read_bytes())
    majors = [b + "USDT" for b in KEY]
    if spans(close[majors], members) != meta["key_delisted"]:
        raise ValueError("Historical major spans or terminal returns differ from the archive")
    if performance(close, members, current) != meta["annualized_equal_weight"]:
        raise ValueError("Benchmark returns differ from the manifest")
    if coverage(rates, close, members) != meta["funding_coverage"]:
        raise ValueError("Funding coverage differs from the manifest")
    for mask, floor in [(members, 10_000_000), (low, 1_000_000)]:
        pd.testing.assert_frame_equal(mask, universe(close, volume, floor), check_freq=False)
    return check_data(current, opens, canonical_rates, costs, *frames)


def minimum_eligible_ranks(close, volume, symbols):
    prices, turnover, aliases = _split_spells(close, volume)
    allowed = [s for s in prices if s.removesuffix("USDT") not in EXCLUSIONS]
    history = prices[allowed].gt(0).cumsum()
    best = dict.fromkeys(symbols)
    for first in pd.date_range(close.index.min() + DAY, close.index.max(), freq="MS"):
        prior = history.loc[first - DAY]
        median = turnover.loc[first - 30 * DAY:first - DAY, allowed].median()
        rank = median[prior.ge(90) & median.ge(10_000_000)].rank(method="first", ascending=False)
        for symbol in symbols:
            for label in [symbol, *aliases.get(symbol, [])]:
                if label in rank and pd.notna(prices.at[first, label]):
                    best[symbol] = min(best[symbol] or np.inf, int(rank[label]))
    return best


def rank_audit(close, volume, symbol):
    result = {}
    for first in pd.date_range(close[symbol].first_valid_index(), close[symbol].last_valid_index(), freq="MS"):
        history = close.loc[:first - DAY].count()
        if history[symbol] < 90:
            continue
        median = volume.loc[first - 30 * DAY:first - DAY].median()
        allowed = [s for s in median.index if s[:-4] not in EXCLUSIONS and history[s] >= 90]
        rank = median[allowed].rank(method="first", ascending=False)
        if pd.notna(rank[symbol]):
            result[str(first.date())] = dict(rank=int(rank[symbol]), median_usdt=float(median[symbol]),
                                            prior_days=int(history[symbol]))
    return result


def save_frames(data, manifest):
    pending = []
    for target, frame in data.items():
        path = target.with_name(target.name + ".phase4.tmp")
        if target.suffix == ".pkl":
            frame.to_pickle(path)
        elif target.suffix == ".csv":
            frame.to_csv(path, index=False)
        else:
            frame.to_parquet(path, index=False if "funding" in target.name else True)
        pending.append((path, target))
    meta = PIT / "pit_manifest.json"
    stage = meta.with_suffix(".tmp")
    stage.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    for path, target in pending:
        path.replace(target)
    stage.replace(meta)


def build():
    close, op, volume, status, skipped = daily_panels()
    current, opens = canonical_prices(close, op)
    rates = canonical_events()
    costs = fees(opens.columns)
    pit_costs = fees(close.columns)
    members = universe(close, volume, 10_000_000)
    low = universe(close, volume, 1_000_000)
    pit_rates = pit_events(rates, op)
    frames = (close, op, volume, pit_rates, pit_costs, members, low)
    stats = check_data(current, opens, rates, costs, *frames)
    delisted = [s for s in close if status.get(s) != "TRADING" and pd.isna(close[s].iloc[-1])]
    fields = membership_fields(close, volume, pit_rates, members, current)
    summary = fields["funding_coverage"]
    manifest = dict(
        cutoff=str(cut.date()), start=str(START.date()), timezone="UTC",
        total_symbols=len(close.columns), delisted_symbols=len(delisted),
        delisted=delisted, unavailable_candidates=skipped, **fields,
        sources=[API + p for p in ("klines", "exchangeInfo", "fundingRate", "markPriceKlines")]
                + [S3, VISION],
        price_policy="Positive-volume USD-M USDT crypto perpetual days only. REST preferred, then Vision monthly and daily. No zero-volume post-settlement carry. Terminal return is last daily close over preceding close minus one.",
        canonical_mark_sources=rates.mark_price_source.value_counts().to_dict(),
        funding_notes=[
            "Reported settlements only. Timestamp matching uses the nominal UTC hour. No synthetic funding rates.",
            "kline_proxy uses the 1h trade open for canonical pre-mark history and the UTC daily open for remaining PIT events.",
            "The first FFUSDT settlement precedes the first hourly mark. Canonical labels the first available mark as non-tradable. PIT excludes that event.",
            "BTCUSDT starts trading 2019-09-08. First reported funding is 2019-09-10 08:00 UTC.",
            "HYPEUSDT has no 2026-06-24 04:00 settlement in the Vision monthly archive.",
        ],
        static_members=static_members(),
        return_method="Gross daily equal-weight close-to-close returns on adjacent observations. PIT uses the month's mask on the return day. Static uses canonical histories of the 100 FDV snapshot members. Compound over each calendar year and raise to 365 / observed days. Spread is PIT minus static in percentage points. Different selection rules also contribute to the spread.",
        verification=stats,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "by_symbol_year"}, indent=2))
    print(json.dumps(stats, indent=2))
    print(json.dumps(manifest["annualized_equal_weight"], indent=2))
    save_frames({CLOSE: current, OPEN: opens, FUND: rates, FEES: costs,
                 **{PIT / name: frame for name, frame in zip(PIT_FILES, frames)}}, manifest)
    print("Saved panels through", cut.date(), flush=True)


def main():
    global cut
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoff", type=pd.Timestamp)
    parser.add_argument("--collect", action="store_true", help="Warm the public API cache only")
    parser.add_argument("--membership", action="store_true",
                        help="Rebuild the monthly masks from archived panels without network")
    parser.add_argument("--verify", action="store_true", help="Audit existing outputs without network or writes")
    args = parser.parse_args()
    latest = pd.Timestamp.now("UTC").tz_localize(None).normalize() - DAY
    if args.membership:
        cut = pd.Timestamp(json.loads((PIT / "pit_manifest.json").read_bytes())["cutoff"])
        rebuild_membership()
        return
    if args.verify:
        manifest = json.loads((PIT / "pit_manifest.json").read_bytes())
        cut = pd.Timestamp(manifest["cutoff"])
        stats = verify()
        persisted = manifest["verification"].copy()
        if "min_eligible_rank" not in persisted:
            # Older manifests recorded all zero-day names as failures. Verify
            # that legacy observation before comparing the new audit fields.
            zero_days = [s for s, n in stats["key_member_days"].items() if not n]
            if persisted["failed_membership_checks"] != zero_days:
                raise ValueError("Legacy zero-day membership list differs from the archive")
            for key in ("min_eligible_rank", "rule_consistent_exclusions", "failed_membership_checks"):
                persisted[key] = stats[key]
        if stats != persisted:
            raise ValueError("Persisted files differ from the manifest")
        print(json.dumps(stats, indent=2))
        print(json.dumps(manifest["annualized_equal_weight"], indent=2))
        if stats["failed_membership_checks"]:
            raise SystemExit(2)
        return
    cut = args.cutoff or latest
    if cut > latest or cut != cut.normalize():
        parser.error("cutoff must be a completed UTC day")
    if os.name == "nt":
        try:
            import truststore
            truststore.inject_into_ssl()
        except ImportError:
            pass
    CACHE.mkdir(parents=True, exist_ok=True)
    backup()
    if args.collect:
        collect()
        return
    build()


if __name__ == "__main__":
    main()
