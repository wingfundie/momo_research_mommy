"""Build UTC execution panels from Binance USD-M hourly trade candles.

Run without arguments. Interrupted runs reuse compact per-month checkpoints.
No exchange credentials, raw archives or writes to the PIT inputs are needed.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import random
import sqlite3
import ssl
import threading
import time
import zipfile
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1] / "data_store/crypto_momentum_research"
PIT = ROOT / "inputs_pit_v2"
OUT = ROOT / "carver_v4/exec_0100utc"
CHECKPOINT = OUT / ".months.sqlite"
MANIFEST = OUT / "exec_0100utc_manifest.json"
FILES = ["pit_exec_0000utc_open_check.parquet", "pit_exec_0000_0100utc_close.parquet",
         "pit_exec_0000_0100utc_vwap.parquet", "pit_exec_0000_0100utc_quote_vol.parquet",
         "pit_exec_0100utc_open.parquet"]
VISION = "https://data.binance.vision/data/futures/um"
API = "https://fapi.binance.com/fapi/v1/klines"
LEGS = "BTCUSDT ETHUSDT SOLUSDT XRPUSDT HYPEUSDT ZECUSDT".split()
EPOCH = date(1970, 1, 1)
DAY, HOUR = 86_400_000, 3_600_000
LOCAL = threading.local()


class SystemTLS(requests.adapters.HTTPAdapter):
    """Include the machine's trusted roots alongside the requests CA bundle."""

    def init_poolmanager(self, *args, **kwargs):
        super().init_poolmanager(*args, ssl_context=ssl.create_default_context(), **kwargs)


class Pace:
    def __init__(self):
        self.lock = threading.Lock()
        self.next = 0.0

    def wait(self, spacing):
        while True:
            with self.lock:
                now = time.monotonic()
                delay = self.next - now
                if delay <= 0:
                    self.next = now + spacing
                    return
            time.sleep(delay)

    def pause(self, seconds):
        with self.lock:
            self.next = max(self.next, time.monotonic() + seconds)


rest, vision = Pace(), Pace()


def request(url, params=None):
    if not hasattr(LOCAL, "client"):
        LOCAL.client = requests.Session()
        LOCAL.client.mount("https://", SystemTLS())
    for attempt in range(6):
        try:
            if params:
                rest.wait(5 / 35)  # limit=1000, including retries
            else:
                vision.wait(0)
            r = LOCAL.client.get(url, params=params, timeout=(10, 35))
            if r.status_code == 404 or (r.status_code == 400 and params
                                        and r.json().get("code") in (-1121, -1122)):
                return []
            if r.status_code in (418, 429):
                (rest if params else vision).pause(max(5, int(r.headers.get("Retry-After", 60))))
            r.raise_for_status()
            if params:
                rows = r.json()
                if not isinstance(rows, list):
                    raise ValueError("Unexpected REST response")
                return rows
            with zipfile.ZipFile(io.BytesIO(r.content)) as archive:
                name, = [n for n in archive.namelist() if n.endswith(".csv")]
                data = archive.read(name).decode("utf-8-sig")
            return csv.reader(io.StringIO(data))
        except (requests.RequestException, ValueError, zipfile.BadZipFile, zlib.error):
            if attempt == 5:
                raise
            time.sleep(2 ** attempt + random.random())


def parse(rows, wanted):
    """Return first-hour fields, 01 open, and earliest observed candle for gap audits."""
    result = {}
    for i, row in enumerate(rows):
        if not row or (i == 0 and row[0] == "open_time"):
            continue
        ts = int(row[0])
        day, offset = divmod(ts, DAY)
        if day not in wanted:
            continue
        if offset % HOUR or int(row[6]) != ts + HOUR - 1:
            raise ValueError(f"Unexpected hourly interval at {ts}")
        rec = result.setdefault(day, {})
        if offset < rec.get("first", DAY):
            rec["first"], rec["first_open"] = offset, float(row[1])
        if offset == 0:
            op, hi, lo, close, base = map(float, row[1:6])
            quote = float(row[7])
            if "midnight" in rec or min(base, quote) < 0:
                raise ValueError(f"Invalid midnight candle at {ts}")
            vwap = quote / base if base > 0 else (op + hi + lo + close) / 4
            rec["midnight"] = [op, close, vwap, quote]
            rec["zero_base"] = base == 0
        elif offset == HOUR:
            if "open" in rec:
                raise ValueError(f"Duplicate 01 candle at {ts}")
            rec["open"] = float(row[1])
    return result


def fetch(symbol, month, days):
    stats = Counter()
    records = {}

    def add(source, rows, wanted):
        stats[source + "_requests"] += 1
        parsed = parse(rows, wanted)
        for day, bar in parsed.items():
            saved = records.setdefault(day, {})
            for field in ("midnight", "open"):
                if field in bar and field not in saved:
                    saved[field] = bar[field]
                    stats[source + "_" + field] += 1
                    if field == "midnight":
                        saved["zero_base"] = bar["zero_base"]
            if bar["first"] < saved.get("first", DAY):
                saved.update(first=bar["first"], first_open=bar["first_open"])

    def missing():
        return {d for d in days if not {"midnight", "open"} <= records.get(d, {}).keys()}

    def api(wanted):
        params = dict(symbol=symbol, interval="1h", limit=1000,
                      startTime=min(wanted) * DAY, endTime=(max(wanted) + 1) * DAY - 1)
        add("rest", request(API, params), wanted)

    def archive(freq, stamp, wanted):
        url = f"{VISION}/{freq}/klines/{symbol}/1h/{symbol}-1h-{stamp}.zip"
        add(freq, request(url), wanted)

    if month == "2026-12":
        api(days)
    else:
        archive("monthly", month, days)
    for day in sorted(missing()):
        archive("daily", EPOCH + timedelta(days=day), {day})
    if month != "2026-12" and missing():
        api(missing())
    return zlib.compress(json.dumps([records, stats], allow_nan=False).encode())


def inputs():
    opens = pd.read_parquet(PIT / "pit_open_prices.parquet")
    member = pd.read_parquet(PIT / "pit_universe_10m.parquet")
    if not opens.index.equals(pd.date_range("2019-09-08", "2026-12-21")) or not (
        member.index.equals(opens.index) and member.columns.is_unique and opens.columns.is_unique
    ):
        raise ValueError("Unexpected PIT axes")
    symbols = sorted(set(member.columns[member.any()]) | set(LEGS))
    return opens[symbols], member.reindex(columns=symbols, fill_value=False)


def collect(opens):
    jobs = {}
    for month, frame in opens.groupby(opens.index.strftime("%Y-%m")):
        days = frame.index.asi8 // (DAY * 1_000_000)
        for symbol, valid in zip(opens, frame.notna().to_numpy().T):
            if valid.any():
                jobs[symbol, month] = set(days[valid].tolist())
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with closing(sqlite3.connect(CHECKPOINT)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS months (symbol, month, data, PRIMARY KEY(symbol,month))")
        db.execute("CREATE TABLE IF NOT EXISTS timing (elapsed REAL)")
        done = set(db.execute("SELECT symbol, month FROM months"))
        if done - jobs.keys():
            raise ValueError("Checkpoint contains unexpected symbol-months")
        todo = sorted(jobs.keys() - done)
        print(f"{len(jobs)} symbol-months, {len(todo)} pending", flush=True)
        errors = []
        with ThreadPoolExecutor(max_workers=20) as pool:
            pending = {pool.submit(fetch, *key, jobs[key]): key for key in todo}
            for n, future in enumerate(as_completed(pending), 1):
                key = pending.pop(future)
                try:
                    data = future.result()
                except Exception as err:
                    errors.append(key)
                    if len(errors) <= 10:
                        print(ascii(key), ascii(err), flush=True)
                    continue
                db.execute("INSERT INTO months VALUES (?, ?, ?)", (*key, data))
                if n % 50 == 0:
                    db.commit()
                if n % 500 == 0 or n == len(todo) or n == 50:
                    print(f"{n}/{len(todo)} in {time.monotonic()-start:.1f}s, errors={len(errors)}", flush=True)
        db.execute("INSERT INTO timing VALUES (?)", (time.monotonic() - start,))
        db.commit()
        if errors:
            raise RuntimeError(f"{len(errors)} failed symbol-months. Rerun to resume.")
    return len(jobs)


def load_bars(opens):
    """Only align bars to tradable PIT daily opens, excluding zero-volume daily stubs."""
    values = np.full((5, *opens.shape), np.nan)
    symbols = {sym: j for j, sym in enumerate(opens)}
    start = (opens.index[0].date() - EPOCH).days
    totals = Counter()
    gaps = {}
    zero_base = set()
    reference = opens.to_numpy()
    with closing(sqlite3.connect(CHECKPOINT)) as db:
        for sym, month, data in db.execute("SELECT * FROM months"):
            rows, counts = json.loads(zlib.decompress(data))
            totals.update(counts)
            j = symbols[sym]
            for day, row in rows.items():
                i = int(day) - start
                if i < 0 or i >= len(opens) or not np.isfinite(reference[i, j]):
                    raise ValueError(f"Unexpected checkpoint day {sym} {month} {day}")
                if "midnight" in row:
                    values[:4, i, j] = row["midnight"]
                    if row["zero_base"]:
                        zero_base.add((i, j))
                if "open" in row:
                    values[4, i, j] = row["open"]
                if "midnight" not in row or "open" not in row:
                    gaps[i, j] = (row["first"] // HOUR, row["first_open"])
    return values, totals, gaps, zero_base


def location(opens, i, j):
    return {"symbol": opens.columns[j], "date": str(opens.index[i].date())}


def parity(values, ref):
    both = np.isfinite(ref) & np.isfinite(values)
    diff = np.abs(values[both] / ref[both] - 1) * 1e4
    exact = int(np.count_nonzero(values[both] == ref[both]))
    return dict(compared=len(diff), exact=exact, pct_exact=100 * exact / len(diff),
                missing_midnight=int(np.isfinite(ref).sum()) - len(diff),
                abs_relative_bps=dict(median=float(np.median(diff)), p99=float(np.quantile(diff, .99)),
                                      max=float(diff.max())))


def recheck(opens, values, zero_base):
    """Vision can contain partial hours. Check both bars afresh on a daily-open conflict."""
    ref = opens.to_numpy()
    conflicts = np.argwhere(np.isfinite(values[0]) & (values[0] != ref))
    details = []
    for i, j in conflicts:
        day = (opens.index[i].date() - EPOCH).days
        params = dict(symbol=opens.columns[j], interval="1h", limit=1000,
                      startTime=day * DAY, endTime=(day + 1) * DAY - 1)
        rows = request(API, params)
        alt = parse(rows, {day}).get(day, {})
        rest_open, _, _, rest_quote = alt.get("midnight", [None] * 4)
        use = "open" in alt and "midnight" in alt and alt["midnight"][0] == ref[i, j]
        evidence = {}
        if use:
            reason = "Conflicting hourly sources. REST pair agrees with the frozen daily open."
        else:
            reason = "Hourly and daily opens differ. No matching REST pair available."
            daily = request(API, {**params, "interval": "1d"})
            traded = next((r for r in rows if float(r[5]) > 0), None)
            if daily:
                evidence.update(rest_daily_open=float(daily[0][1]), rest_daily_quote_vol=float(daily[0][7]))
                if rest_quote is not None and rest_quote > evidence["rest_daily_quote_vol"]:
                    reason = ("Inconsistent Binance aggregation. The hourly bar has more quote volume "
                              "than the full REST daily candle. Retained hourly prices.")
            if (i, j) in zero_base and traded and float(traded[1]) == ref[i, j]:
                evidence.update(first_traded_hour=int(traded[0]) % DAY // HOUR)
                reason = ("Zero-volume midnight candle. The frozen daily open matches the "
                          "first subsequent hour with trades.")
        details.append(dict(**location(opens, i, j), frozen_open=ref[i, j], reason=reason,
                            original_open=values[0, i, j], original_quote_vol=values[3, i, j],
                            rest_open=rest_open, rest_quote_vol=rest_quote, **evidence,
                            action="used_verified_rest_pair" if use else "kept_original"))
        if use:
            values[:4, i, j] = alt["midnight"]
            values[4, i, j] = alt["open"]
            zero_base.discard((i, j))
            if alt["zero_base"]:
                zero_base.add((i, j))
    return details


def describe_gaps(opens, values, gaps, member):
    ref = opens.to_numpy()
    output = []
    for i, j in np.argwhere(np.isfinite(ref) & (np.isnan(values[0]) | np.isnan(values[4]))):
        hour, price = gaps.get((i, j), (None, None))
        first_day = i == 0 or np.isnan(ref[i - 1, j])
        reason = "no hourly rows returned"
        if hour is not None:
            if hour == 0:
                reason = "01 bar absent after midnight bar"
            elif first_day:
                reason = "first available hour after midnight on first PIT trading day or relisting"
            else:
                reason = "first available hour after midnight during existing listing"
        output.append(dict(**location(opens, i, j), reason=reason, first_hour_utc=hour,
                           first_hour_open=price, frozen_open=ref[i, j],
                           missing_0000=bool(np.isnan(values[0, i, j])),
                           missing_0100=bool(np.isnan(values[4, i, j])),
                           pit_member=bool(member.iat[i, j]), pair_leg=opens.columns[j] in LEGS))
    return output


def drift(panel, midnight, mask):
    valid = mask & np.isfinite(panel) & np.isfinite(midnight)
    x = (panel[valid] / midnight[valid] - 1) * 10_000
    return dict(count=len(x), median=float(np.median(x)), mean=float(x.mean()),
                std=float(x.std(ddof=0)), p05=float(np.quantile(x, .05)),
                p95=float(np.quantile(x, .95)))


def coverage(opens, values, mask):
    _, close, vwap, _, op = values
    n = int(mask.sum())

    def metric(valid):
        covered = int((mask & valid).sum())
        return dict(covered=covered, missing=n - covered, pct=100 * covered / n)

    return dict(member_days=n, open_0100utc=metric(np.isfinite(op)),
                open_or_close=metric(np.isfinite(op) | np.isfinite(close)),
                vwap=metric(np.isfinite(vwap)),
                missing_0100utc=[location(opens, i, j) for i, j in np.argwhere(mask & np.isnan(op))])


def audit(opens, member, values, counts, gaps, zero_base):
    ref = opens.to_numpy()
    initial = parity(values[0], ref)
    conflicts = recheck(opens, values, zero_base)
    midnight, close, vwap, volume, op = values
    for k, panel in enumerate(values):
        valid = ~np.isnan(panel)
        if np.any(valid & ~np.isfinite(ref)) or not np.isfinite(panel[valid]).all():
            raise ValueError(f"Unexpected bars in {FILES[k]}")
        if np.any(panel[valid] < 0) or (k != 3 and np.any(panel[valid] == 0)):
            raise ValueError(f"Invalid amounts in {FILES[k]}")
        if k < 4 and not np.array_equal(valid, np.isfinite(midnight)):
            raise ValueError("Inconsistent first-hour fields")
    pit = member.to_numpy()
    legs = np.isfinite(ref) & opens.columns.isin(LEGS)
    active = pit | legs
    windows = {}
    for start in ("2019-09-08", "2022-01-01"):
        period = (opens.index >= start)[:, None]
        windows[start] = {label: coverage(opens, values, mask & period) for label, mask in
                          [("pit_plus_legs", active), ("pit_only", pit), ("legs_only", legs)]}
    if windows["2022-01-01"]["pit_plus_legs"]["open_0100utc"]["pct"] <= 99.5:
        raise ValueError("Insufficient raw 01:00 coverage. Retaining checkpoints.")
    return dict(
        initial_source_counts=counts, zero_base_ohlc4_count=len(zero_base),
        zero_base_ohlc4_days=[location(opens, i, j) for i, j in sorted(zero_base)],
        midnight_parity=parity(midnight, ref), initial_midnight_parity=initial,
        source_conflicts=conflicts, daily_open_gaps=describe_gaps(opens, values, gaps, member),
        coverage=windows,
        drift_bps={label: {"open_0100utc": drift(op, midnight, mask),
                           "vwap_0000_0100utc": drift(vwap, midnight, mask)}
                   for label, mask in [("all_available", np.isfinite(ref)), ("pit_plus_legs", active)]})


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def input_hashes():
    return {name: sha256(PIT / name) for name in ["pit_open_prices.parquet", "pit_universe_10m.parquet"]}


def save(opens, values, report, start, prior_seconds):
    report["parquets"] = {}
    for name, panel in zip(FILES, values):
        temp = OUT / (name + ".tmp")
        frame = pd.DataFrame(panel, index=opens.index, columns=opens.columns)
        frame.to_parquet(temp, engine="pyarrow", compression="zstd", use_dictionary=False)
        if not frame.equals(pd.read_parquet(temp)):
            raise ValueError(f"Parquet round trip failed: {name}")
        report["parquets"][name] = dict(bytes=temp.stat().st_size, sha256=sha256(temp),
                                        nonnull=int(np.isfinite(panel).sum()))
    if report["input_sha256"] != input_hashes():
        raise ValueError("Frozen inputs changed during run")
    report["parquet_bytes"] = sum(item["bytes"] for item in report["parquets"].values())
    report["runtime_seconds"] = round(time.monotonic() - start + prior_seconds, 3)
    report["prior_collection_seconds"] = round(prior_seconds, 3)
    report["generated_utc"] = datetime.now(timezone.utc).isoformat()
    report["total_disk_bytes"] = 0
    # Include the byte length of this field itself in the total.
    while True:
        data = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
        size = len(data) + report["parquet_bytes"]
        if report["total_disk_bytes"] == size:
            break
        report["total_disk_bytes"] = size
    temp = MANIFEST.with_suffix(".tmp")
    temp.write_bytes(data)
    for name in FILES:
        (OUT / (name + ".tmp")).replace(OUT / name)
    temp.replace(MANIFEST)


def verify(report):
    if report["input_sha256"] != input_hashes():
        raise ValueError("PIT input hash mismatch")
    size = MANIFEST.stat().st_size
    for name in FILES:
        path = OUT / name
        if sha256(path) != report["parquets"][name]["sha256"]:
            raise ValueError(f"Hash mismatch: {name}")
        size += path.stat().st_size
    if size != report["total_disk_bytes"]:
        raise ValueError("Output size mismatch")
    print("Verified", size, "bytes in", report["runtime_seconds"], "seconds")
    print("Midnight parity", report["midnight_parity"])
    for window, results in report["coverage"].items():
        print(window, {k: v for k, v in results["pit_plus_legs"].items() if k != "missing_0100utc"})


def main():
    start = time.monotonic()
    if not MANIFEST.exists():
        hashes = input_hashes()
        opens, member = inputs()
        months = collect(opens)
        with closing(sqlite3.connect(CHECKPOINT)) as db:
            prior = db.execute("SELECT COALESCE(SUM(elapsed), 0) FROM timing "
                               "WHERE rowid < (SELECT MAX(rowid) FROM timing)").fetchone()[0]
        values, counts, gaps, zero_base = load_bars(opens)
        report = dict(
            symbol_count=len(opens.columns), rows=len(opens), symbol_months=months,
            date_start=str(opens.index[0].date()), date_end=str(opens.index[-1].date()),
            input_sha256=hashes, pair_legs=LEGS, sources=[VISION, API],
            definitions={
                "scope": "Sorted ever-members of the 10m universe plus pair legs, on non-null PIT open dates.",
                "data": "USD-M trade klines, interval 1h. Monthly Vision then daily then REST. "
                        "For 2026-12, REST then daily Vision. No raw archive retention.",
                "conflicts": "Recheck midnight mismatches via REST. Accept both hours together only "
                             "if the fresh midnight open matches the frozen daily open.",
                "prices": "UTC candle date, no shift. Raw 01:00 open unfilled. Close is at 00:59:59.999. "
                          "VWAP = first-hour quote volume / base volume, OHLC4 for zero base.",
                "coverage": "Inclusive start through date_end. Union counts each symbol-day once. "
                            "Legs count on all dates with a frozen daily open. Open or close uses "
                            "the first-hour close only when the 01 open is missing.",
                "drift": "10000 * (price / observed midnight open - 1), finite pairs, population std.",
                "runtime": "Elapsed seconds through validation and serialization, including recorded "
                           "prior collection time, excluding downtime between runs.",
            })
        report.update(audit(opens, member, values, counts, gaps, zero_base))
        save(opens, values, report, start, prior)
    verify(json.loads(MANIFEST.read_bytes()))
    CHECKPOINT.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
