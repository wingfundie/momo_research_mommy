"""Append-only execution observations. SQLite is authoritative, JSONL is a mirror."""
from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
from statistics import fmean, median
from uuid import uuid4

Timestamp = datetime | str
BENCHMARK_COLUMNS = {
    "benchmark_open_ts": "TEXT", "benchmark_open_price": "REAL", "execution_basis": "TEXT",
    "midnight_to_benchmark_bps": "REAL", "benchmark_drift_bps": "REAL", "benchmark_shortfall_bps": "REAL",
}
METRICS = ("latency_drift_bps", "execution_shortfall_bps", "total_slippage_bps", "fee_bps",
           "midnight_to_benchmark_bps", "benchmark_drift_bps", "benchmark_shortfall_bps")


def _with_benchmark(row: dict) -> dict:
    midnight = row["midnight_open_price"]
    benchmark = row.get("benchmark_open_price") or midnight
    scale = row["side"] * 1e4
    defaults = dict(
        benchmark_open_price=benchmark, benchmark_open_ts=row["midnight_open_ts"], execution_basis="0000utc",
        midnight_to_benchmark_bps=scale * (benchmark - midnight) / midnight,
        benchmark_drift_bps=scale * (row["submit_mid_price"] - benchmark) / benchmark,
        benchmark_shortfall_bps=scale * (row["vwap_fill_price"] - benchmark) / benchmark,
    )
    row.update({key: value for key, value in defaults.items() if row.get(key) is None})
    return row


def load_records_readonly(db_path: str | Path, *, strategy_id: str | None = None,
                          adv_tier: str | None = None) -> list[dict]:
    """Read either schema without creating, upgrading or writing the database."""
    path = Path(db_path)
    if not path.is_file():
        return []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        if not db.execute("PRAGMA table_info(executions)").fetchone():
            return []
        query = """SELECT * FROM executions WHERE (? IS NULL OR strategy_id=?)
                   AND (? IS NULL OR adv_tier=?) ORDER BY rowid"""
        return [_with_benchmark(dict(r)) for r in db.execute(query, (strategy_id, strategy_id, adv_tier, adv_tier))]


def _utc(value: Timestamp) -> str:
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


def _summary(rows: list[dict]) -> dict:
    result = {"count": len(rows)}
    for key in METRICS:
        values = sorted(row[key] for row in rows)
        if not values:
            result[key] = dict(mean=None, median=None, p95=None)
            continue
        pos = .95*(len(values)-1)
        low = int(pos)
        p95 = values[low] + (pos-low)*(values[math.ceil(pos)]-values[low])
        result[key] = dict(mean=fmean(values), median=median(values), p95=p95)
    return result


class ExecutionTelemetryStore:
    """File-backed store. Naive timestamps denote UTC. Positive bps are adverse."""

    def __init__(self, db_path: str | Path, jsonl_path: str | Path | None = None, *, readonly: bool = False):
        self.db_path = Path(db_path)
        self.readonly = readonly
        self.jsonl_path = Path(jsonl_path) if jsonl_path is not None else None
        if self.jsonl_path and self.jsonl_path.resolve() == self.db_path.resolve():
            raise ValueError("Mirror must be a separate file")
        if not readonly:
            self.init_schema()

    def init_schema(self) -> None:
        if self.readonly:
            raise PermissionError("Read-only telemetry store")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if self.jsonl_path:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.db_path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS executions (
                event_id TEXT PRIMARY KEY NOT NULL, recorded_at_utc TEXT NOT NULL,
                strategy_id TEXT NOT NULL, symbol TEXT NOT NULL, side INTEGER NOT NULL CHECK(side in (-1,1)),
                target_qty REAL NOT NULL, filled_qty REAL NOT NULL,
                signal_close_ts TEXT NOT NULL, signal_close_price REAL NOT NULL,
                midnight_open_ts TEXT NOT NULL, midnight_open_price REAL NOT NULL,
                submit_ts TEXT NOT NULL, submit_mid_price REAL NOT NULL,
                fill_ts TEXT NOT NULL, vwap_fill_price REAL NOT NULL,
                fee_bps REAL NOT NULL, adv_tier TEXT NOT NULL, latency_drift_bps REAL NOT NULL,
                execution_shortfall_bps REAL NOT NULL, total_slippage_bps REAL NOT NULL, notes TEXT
            )""")
            existing = {row[1] for row in db.execute("PRAGMA table_info(executions)")}
            for name, kind in BENCHMARK_COLUMNS.items():
                if name not in existing:
                    db.execute(f"ALTER TABLE executions ADD COLUMN {name} {kind}")

    def log_execution(self, *, strategy_id: str, symbol: str, side: int,
                      target_qty: float, filled_qty: float, signal_close_ts: Timestamp,
                      signal_close_price: float, midnight_open_ts: Timestamp, midnight_open_price: float,
                      submit_ts: Timestamp, submit_mid_price: float, fill_ts: Timestamp,
                      vwap_fill_price: float, fee_bps: float, adv_tier: str, notes: str = "",
                      event_id: str | None = None, recorded_at_utc: Timestamp | None = None,
                      benchmark_open_ts: Timestamp | None = None, benchmark_open_price: float | None = None,
                      execution_basis: str = "0100utc") -> dict:
        """Insert once by event_id. Mirror writes follow the SQLite commit."""
        if self.readonly:
            raise PermissionError("Read-only telemetry store")
        if side not in (-1, 1) or isinstance(side, bool):
            raise ValueError("side must be +1 or -1")
        if benchmark_open_price is None:
            benchmark_open_price, benchmark_open_ts = midnight_open_price, midnight_open_ts
        prices = signal_close_price, midnight_open_price, submit_mid_price, vwap_fill_price, benchmark_open_price
        if not all(math.isfinite(p) and p > 0 for p in prices):
            raise ValueError("Require finite positive prices")
        if not all(map(math.isfinite, (target_qty, filled_qty, fee_bps))):
            raise ValueError("Nonfinite quantity or fee")
        row = dict(event_id=event_id or str(uuid4()), recorded_at_utc=_utc(recorded_at_utc or datetime.now(timezone.utc)),
                   strategy_id=strategy_id, symbol=symbol, side=int(side), target_qty=float(target_qty),
                   filled_qty=float(filled_qty), signal_close_ts=_utc(signal_close_ts),
                   signal_close_price=float(signal_close_price), midnight_open_ts=_utc(midnight_open_ts),
                   midnight_open_price=float(midnight_open_price), submit_ts=_utc(submit_ts),
                   submit_mid_price=float(submit_mid_price), fill_ts=_utc(fill_ts),
                   vwap_fill_price=float(vwap_fill_price), fee_bps=float(fee_bps), adv_tier=str(adv_tier),
                   latency_drift_bps=side*1e4*(submit_mid_price-midnight_open_price)/midnight_open_price,
                   execution_shortfall_bps=side*1e4*(vwap_fill_price-submit_mid_price)/submit_mid_price,
                   total_slippage_bps=side*1e4*(vwap_fill_price-midnight_open_price)/midnight_open_price,
                   notes=notes, benchmark_open_ts=_utc(benchmark_open_ts or midnight_open_ts),
                   benchmark_open_price=float(benchmark_open_price), execution_basis=execution_basis)
        _with_benchmark(row)
        payload = json.dumps(row, allow_nan=False)
        with closing(sqlite3.connect(self.db_path)) as db, db:
            db.execute(f"INSERT INTO executions ({','.join(row)}) VALUES ({','.join(':'+k for k in row)})", row)
        if self.jsonl_path:
            with self.jsonl_path.open("a", encoding="utf-8") as mirror:
                mirror.write(payload+"\n")
        return row

    def load_records(self, *, strategy_id: str | None = None, adv_tier: str | None = None) -> list[dict]:
        return load_records_readonly(self.db_path, strategy_id=strategy_id, adv_tier=adv_tier)

    def summarize(self, *, strategy_id: str | None = None, adv_tier: str | None = None) -> dict:
        rows = self.load_records(strategy_id=strategy_id, adv_tier=adv_tier)
        result = {"overall": _summary(rows)}
        for key in ("strategy_id", "adv_tier"):
            groups = {}
            for row in rows:
                groups.setdefault(row[key], []).append(row)
            result["by_"+key] = {k: _summary(v) for k, v in groups.items()}
        return result
