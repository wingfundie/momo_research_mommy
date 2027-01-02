from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sqlite3
import sys
import time
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

try:
    import truststore
except ImportError:  # Optional on platforms that already use the system CA store.
    truststore = None


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from momo_bot.analytics import get_analytics
from momo_bot.candles import expected_last_complete_open_time
from momo_bot.config import settings
from momo_bot.execution_telemetry import ExecutionTelemetryStore, _summary as _fill_stats
from momo_bot.xsec20 import CONFIG_ID, HORIZONS, MODEL, SLIPPAGE_BPS, XSecSnapshot

RUNTIME_REQUIRED = (
    "manifest.json",
    "ticker_history.parquet",
    "portfolio_daily.parquet",
    "standalone_sr.parquet",
)
RUNTIME_OPTIONAL = ("isolated_pairs.parquet", "horizon_diagnostics.parquet")


def _runtime_files(runtime):
    return RUNTIME_REQUIRED + tuple(name for name in RUNTIME_OPTIONAL if (runtime / name).is_file())


RESEARCH_FILES = (
    "tested_configurations.parquet",
    "default_daily_returns.parquet",
    "default_daily_funding.parquet",
    "modeled_funding_summary.csv",
    "latest_signal_records.csv",
    "group_attribution.parquet",
    "ticker_attribution.parquet",
    "capacity_analysis.csv",
    "actual_funding_reconciliation.parquet",
    "expected_funding_snapshot.csv",
    "selected_configurations.json",
    "study_manifest.json",
)
WALKFORWARD_FILES = (
    "study_manifest.json",
    "methodology_config.json",
    "configurations/selected_deployable_configurations.json",
    "configurations/selected_outer_fold_rosters.json",
    "metrics/rolling_selection_ledger.csv",
    "metrics/outer_fold_metrics.csv",
    "metrics/stitched_oos_metrics.csv",
)
RESEARCH_INPUT_FILES = (
    "symbol_mappings.csv",
    "coingecko_asset_metadata.json",
)
CHUNK_SIZE = 8 * 1024 * 1024
STORAGE_HEADROOM_BYTES = int(os.getenv("REFRESH_MIN_FREE_BYTES", str(256 * 1024 * 1024)))
RISK_GRID_COLUMNS = (
    "family",
    "model",
    "target_vol",
    "gross_cap",
    "ticker_risk_cap",
    "rebalance",
    "taker_share",
    "slippage_bps",
    "validation_net_sharpe",
    "holdout_2026_net_sharpe",
    "validation_max_drawdown",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def _validate_runtime(runtime: Path) -> dict[str, object]:
    missing = [name for name in RUNTIME_REQUIRED if not (runtime / name).is_file()]
    if missing:
        raise ValueError(f"Missing XSec20 runtime files: {', '.join(missing)}")
    manifest = json.loads((runtime / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 3:
        raise ValueError(f"Unsupported XSec20 schema: {manifest.get('schema_version')}")
    if manifest.get("refresh_error") or manifest.get("refresh_failures") or manifest.get("refresh_status") in {"failed", "partial"}:
        raise ValueError("XSec20 refresh failed; cached fallback cannot be published")
    if manifest.get("config_id") != CONFIG_ID or manifest.get("model") != MODEL:
        raise ValueError("XSec20 runtime does not match the pinned production configuration")
    for field, expected in (("gross_cap", settings.gross_cap), ("target_vol", settings.target_vol_annual),
                            ("execution_basis", settings.execution_basis), ("portfolio_value", settings.portfolio_value),
                            ("final_buffer_frac", settings.final_buffer_frac), ("pairs_target_vol", settings.pairs_target_vol)):
        if field in manifest and manifest[field] != expected:
            raise ValueError(f"XSec20 runtime {field} differs from active settings")
    cutoff = pd.to_datetime(manifest["data_cutoff"], utc=True).tz_localize(None)
    required = expected_last_complete_open_time("1d")
    if cutoff != required:
        raise ValueError(f"XSec20 cutoff {cutoff} must equal latest complete UTC candle {required}")
    ticker = pd.read_parquet(runtime / "ticker_history.parquet", columns=["timestamp", "symbol", "target_weight", "held_weight", "price", "absolute_forecast"])
    portfolio = pd.read_parquet(runtime / "portfolio_daily.parquet", columns=["timestamp", "net_return", "gross_exposure"])
    standalone = pd.read_parquet(runtime / "standalone_sr.parquet", columns=["symbol", "standalone_sr"])
    if ticker.empty or portfolio.empty or standalone.empty:
        raise ValueError("XSec20 runtime tables must be non-empty")
    if ticker[["timestamp", "symbol"]].duplicated().any():
        raise ValueError("Ticker history contains duplicate timestamp/symbol rows")
    ticker_times = pd.to_datetime(ticker["timestamp"], utc=True).dt.tz_localize(None)
    portfolio_times = pd.to_datetime(portfolio["timestamp"], utc=True).dt.tz_localize(None)
    latest = ticker_times.max()
    if latest != cutoff or portfolio_times.max() != cutoff:
        raise ValueError("Ticker and portfolio cutoffs must match the runtime manifest")
    if portfolio_times.duplicated().any() or not set(portfolio_times).issubset(set(ticker_times)):
        raise ValueError("Portfolio timestamps are duplicated or absent from ticker history")
    for frame, columns in (
        (ticker, ["target_weight", "held_weight"]),
        (portfolio, ["net_return", "gross_exposure"]),
    ):
        values = frame[columns].apply(pd.to_numeric, errors="raise")
        if frame is portfolio and manifest.get("incomplete_final_open") is True:
            gross = pd.read_parquet(runtime / "portfolio_daily.parquet", columns=["gross_return"])["gross_return"]
            final = portfolio_times.eq(cutoff)
            if not gross[final].isna().all() or not values.loc[final, "net_return"].isna().all():
                raise ValueError("Incomplete final open must have unavailable returns")
            values.loc[final, "net_return"] = 0.0  # validate remaining observations
        if values.isna().any().any() or values.isin([float("inf"), float("-inf")]).any().any():
            raise ValueError("XSec20 runtime contains non-finite required values")
    gross_by_day = ticker.assign(timestamp=ticker_times).groupby("timestamp")["held_weight"].apply(lambda weights: weights.abs().sum())
    expected_gross = portfolio.assign(timestamp=portfolio_times).set_index("timestamp")["gross_exposure"]
    if (gross_by_day.reindex(expected_gross.index).sub(expected_gross).abs() > 1e-6).any():
        raise ValueError("Portfolio gross exposure does not match ticker held weights")
    if ticker_times.isna().any() or portfolio_times.isna().any():
        raise ValueError("Runtime timestamps cannot be missing")
    for symbols in (ticker["symbol"], standalone["symbol"]):
        if symbols.isna().any() or symbols.astype(str).str.strip().eq("").any():
            raise ValueError("Runtime symbols cannot be missing or blank")
    # Historical constituents can leave the universe before the cutoff.
    current = ticker.loc[ticker_times.eq(cutoff)]
    current_symbols = set(current["symbol"])
    if len(current_symbols) != int(manifest.get("universe_assets", 0)):
        raise ValueError("Latest ticker coverage does not match universe_assets")
    if current_symbols != set(standalone["symbol"]):
        raise ValueError("Cutoff ticker and standalone symbols are inconsistent")
    if standalone["symbol"].duplicated().any():
        raise ValueError("Standalone table contains duplicate symbols")
    price = pd.to_numeric(current["price"], errors="coerce")
    forecast = pd.to_numeric(current["absolute_forecast"], errors="coerce")
    active = current[["target_weight", "held_weight"]].abs().sum(axis=1).gt(0)
    if not (price.gt(0) & price.lt(float("inf"))).fillna(False).all():
        raise ValueError("Cutoff members require finite positive prices")
    if not forecast[active].abs().lt(float("inf")).fillna(False).all():
        raise ValueError("Active cutoff members require finite absolute forecasts")
    cap = float(manifest["gross_cap"])
    target_gross = ticker.target_weight.abs().groupby(ticker_times).sum()
    if (target_gross > cap + 1e-6).any() or (gross_by_day > cap + 1e-6).any():
        raise ValueError("Target or held weights exceed the declared gross cap")
    return manifest


def _json_ready(value):
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return round(value, 6) if math.isfinite(value) else None
    return value


def _write_summary(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(_json_ready(payload), allow_nan=False, separators=(",", ":")), encoding="utf-8")


def _buffer_daily(panel: pd.DataFrame, target: pd.Series) -> list[dict]:
    prior = panel["drifted_prior_weight"]
    raw = (panel["unbuffered_target"] - prior).abs()
    suppressed = panel["buffer_suppressed"].astype(bool)
    daily = pd.DataFrame({
        "unbuffered_turnover": raw,
        "buffered_turnover": (target - prior).abs(),
        "suppressed_count": suppressed.astype(int),
        "suppressed_notional_frac": raw.where(suppressed, 0.0),
        "active_count": panel["active"].astype(int),
    }).groupby(level="timestamp").sum(min_count=1)
    daily["turnover_saved"] = (daily.unbuffered_turnover - daily.buffered_turnover).clip(lower=0)
    daily.index = daily.index.strftime("%Y-%m-%d")
    return daily.reset_index().to_dict("records")


def _horizon_summary(runtime: Path, manifest: dict) -> dict:
    # Read the staged copy so a concurrent refresh cannot mix two snapshots.
    panel = pd.read_parquet(runtime / "horizon_diagnostics.parquet")
    if panel.attrs.get("generated_at", manifest["generated_at"]) != manifest["generated_at"]:
        raise ValueError("Horizon diagnostics belong to a different runtime")
    if "timestamp" in panel:
        panel["timestamp"] = pd.to_datetime(panel["timestamp"])
        panel = panel.set_index(["timestamp", "symbol"])
    # Only legacy panels without forward returns need the ticker price history.
    columns = ["timestamp", "symbol", "target_weight"] if "execution_return" in panel else None
    ticker = pd.read_parquet(runtime / "ticker_history.parquet", columns=columns)
    ticker["timestamp"] = pd.to_datetime(ticker["timestamp"])
    ticker = ticker.set_index(["timestamp", "symbol"]).sort_index()
    if not panel.index.equals(ticker.index):
        panel = panel.sort_index()
        if not panel.index.equals(ticker.index):
            raise ValueError("Horizon diagnostics do not match runtime ticker rows")
    portfolio = pd.read_parquet(runtime / "portfolio_daily.parquet", columns=["timestamp", "net_return"])
    portfolio["timestamp"] = pd.to_datetime(portfolio["timestamp"])
    snapshot = XSecSnapshot(
        manifest=manifest, ticker_history=ticker, portfolio=portfolio.set_index("timestamp").sort_index(),
        standalone_sr=pd.read_parquet(runtime / "standalone_sr.parquet").set_index("symbol")["standalone_sr"],
        diagnostics={"horizon_diagnostics": panel},
    )
    analytics = get_analytics(snapshot)
    performance = {}
    for label, days in (("365d", 365), ("all", None)):
        report = analytics.speeds_performance(days)
        performance[label] = {
            "horizons": report["horizons"],
            "correlation_matrix": report["correlation_matrix"].to_dict(orient="index"),
        }
    eligibility = analytics.eligibility_universe()
    return {
        "schema_version": 1, "generated_at": manifest["generated_at"], "data_cutoff": manifest["data_cutoff"],
        "horizons": HORIZONS, "performance": performance,
        "eligibility": {
            "universe_size": eligibility["universe_size"], "avg_fdm": eligibility["avg_fdm"],
            "counts": eligibility["counts"],
            "cost_gated_counts": {h: len(rows) for h, rows in eligibility["cost_gated"].items()},
            "history_gated_counts": {h: len(rows) for h, rows in eligibility["history_gated"].items()},
        },
        "buffer_daily": _buffer_daily(panel, ticker["target_weight"]),
    }


def _execution_stats(rows: list[dict]) -> dict:
    legacy = _fill_stats(rows)
    benchmark = _fill_stats([row for row in rows if row["measured_0100"]])
    return {
        "benchmark": {
            "count": benchmark["count"],
            "overnight_drift_bps": benchmark["midnight_to_benchmark_bps"],
            "submit_drift_bps": benchmark["benchmark_drift_bps"],
            "benchmark_shortfall_bps": benchmark["benchmark_shortfall_bps"],
        },
        "legacy": {key: legacy[key] for key in (
            "count", "latency_drift_bps", "execution_shortfall_bps", "total_slippage_bps", "fee_bps"
        )},
    }


def _execution_summary(root: Path) -> dict | None:
    path = Path(settings.telemetry_db_path)
    if path == ROOT / "data_store/execution_telemetry.sqlite":
        path = path.relative_to(ROOT)
    path = root / path
    if not path.is_file() or not path.stat().st_size:
        return None
    try:
        rows = ExecutionTelemetryStore(path, readonly=True).load_records()
    except sqlite3.DatabaseError as exc:
        if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_NOTADB:
            return None
        raise
    if not rows:
        return None
    # Older records can have a synthetic midnight benchmark even with a 01:00 basis.
    midnight = pd.to_datetime([r["midnight_open_ts"] for r in rows], utc=True, format="ISO8601", errors="coerce")
    benchmark = pd.to_datetime([r["benchmark_open_ts"] for r in rows], utc=True, format="ISO8601", errors="coerce")
    measured = (midnight == midnight.normalize()) & (benchmark == midnight + pd.Timedelta(hours=1))
    tiers = {}
    for row, valid in zip(rows, measured):
        row["measured_0100"] = row["execution_basis"] == "0100utc" and valid
        tiers.setdefault(row["adv_tier"], []).append(row)
    overall = _execution_stats(rows)
    return _json_ready({
        "schema_version": 1, "total_fills": len(rows), "measured_0100_fills": overall["benchmark"]["count"],
        "modeled_slippage_bps": SLIPPAGE_BPS, "overall": overall,
        "by_adv_tier": {tier: _execution_stats(group) for tier, group in tiers.items()},
    })


def _build_research_extracts(source: Path, destination: Path) -> list[str]:
    written: list[str] = []
    configurations_path = source / "tested_configurations.parquet"
    if configurations_path.is_file():
        configurations = pd.read_parquet(configurations_path, columns=list(RISK_GRID_COLUMNS))
        eligible = configurations.loc[
            configurations["taker_share"].fillna(1).eq(1)
            & configurations["slippage_bps"].fillna(5).eq(5)
        ]
        headline = eligible.sort_values("validation_net_sharpe", ascending=False).head(250)
        headline_path = destination / "headline_risk_grid.parquet"
        headline_path.parent.mkdir(parents=True, exist_ok=True)
        headline.to_parquet(headline_path, index=False)
        summary_path = destination / "research_summary.json"
        summary_path.write_text(
            json.dumps({"tested_configurations": len(configurations)}, indent=2),
            encoding="utf-8",
        )
        written.extend([headline_path.name, summary_path.name])

    actual_path = source / "actual_funding_reconciliation.parquet"
    if actual_path.is_file():
        actual = pd.read_parquet(
            actual_path,
            columns=["timestamp", "symbol", "income_usd", "match_status"],
        ).sort_values("timestamp", ascending=False).head(100)
        output = destination / "actual_funding_reconciliation_head.parquet"
        actual.to_parquet(output, index=False)
        written.append(output.name)

    expected_path = source / "expected_funding_snapshot.csv"
    if expected_path.is_file():
        expected = pd.read_csv(
            expected_path,
            usecols=[
                "model",
                "symbol",
                "position_weight",
                "reference_funding_rate",
                "next_settlement_expected_return",
                "next_24h_expected_return",
            ],
            nrows=100,
        )
        output = destination / "expected_funding_snapshot_head.csv"
        expected.to_csv(output, index=False)
        written.append(output.name)

    modeled_path = source / "modeled_funding_summary.csv"
    if modeled_path.is_file():
        modeled = pd.read_csv(
            modeled_path,
            usecols=["period", "model", "paid", "received", "net"],
        )
        modeled_all = (
            modeled.loc[modeled["period"].eq("ALL")]
            .groupby("model", as_index=False)[["paid", "received", "net"]]
            .sum()
        )
        output = destination / "modeled_funding_all.csv"
        modeled_all.to_csv(output, index=False)
        written.append(output.name)
    return written


def validate_bundle(bundle: Path) -> dict[str, object]:
    manifest = json.loads((bundle / "bundle_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or manifest.get("version") != bundle.name:
        raise ValueError("Invalid immutable bundle identity")
    actual = {path.relative_to(bundle).as_posix() for path in bundle.rglob("*") if path.is_file()}
    actual.discard("bundle_manifest.json")
    declared = set()
    for row in manifest["files"]:
        relative = str(row["path"])
        path = (bundle / relative).resolve()
        if bundle.resolve() not in path.parents or relative in declared:
            raise ValueError(f"Unsafe or duplicate bundle path: {relative}")
        if relative not in actual:
            raise ValueError(f"Missing bundle file: {relative}")
        declared.add(relative)
        if path.stat().st_size != int(row["size"]) or _sha256(path) != row["sha256"]:
            raise ValueError(f"Immutable bundle content changed: {relative}")
    if not {f"xsec20/{name}" for name in RUNTIME_REQUIRED}.issubset(declared):
        raise ValueError("Bundle omits required runtime files")
    if actual != declared:
        raise ValueError(f"Undeclared bundle files: {sorted(actual - declared)}")
    runtime = _validate_runtime(bundle / "xsec20")
    for key in ("config_id", "model", "data_cutoff"):
        if manifest.get(key) != runtime.get(key):
            raise ValueError(f"Bundle/runtime {key} mismatch")
    return manifest


def _extracts_match(runtime: Path, copied: Path, execution: dict | None) -> bool:
    diagnostics = (runtime / "horizon_diagnostics.parquet").is_file()
    if diagnostics != (copied / "horizon_summary.json").is_file():
        return False
    path = copied / "execution_summary.json"
    if not path.is_file():
        return execution is None
    previous = json.loads(path.read_text(encoding="utf-8"))
    return isinstance(previous, dict) and bool(previous.pop("generated_at", None)) and previous == execution


def find_current_bundle(root: Path = ROOT, output_root: Path | None = None) -> Path | None:
    exports = output_root or root / "data_store/dashboard_exports"
    runtime = root / "data_store/xsec20_runtime"
    execution = _execution_summary(root)
    for candidate in sorted(exports.glob("*/bundle_manifest.json"), reverse=True):
        try:
            copied = candidate.parent / "xsec20"
            if not _extracts_match(runtime, copied, execution):
                continue
            if _runtime_files(runtime) != _runtime_files(copied) or any(
                _sha256(runtime / name) != _sha256(copied / name) for name in _runtime_files(runtime)
            ):
                continue
            validate_bundle(candidate.parent)
        except (ValueError, OSError, KeyError):
            continue
        return candidate.parent
    return None


def build_bundle(*, root: Path = ROOT, output_root: Path | None = None, version: str | None = None) -> Path:
    runtime = root / "data_store/xsec20_runtime"
    runtime_manifest = _validate_runtime(runtime)
    generated = pd.Timestamp(str(runtime_manifest["generated_at"]))
    automatic = version is None
    version = version or generated.strftime("%Y%m%dT%H%M%SZ")
    if not version or version in {".", ".."} or "/" in version or "\\" in version:
        raise ValueError("Invalid immutable snapshot version")
    execution = _execution_summary(root)
    destination = (output_root or root / "data_store/dashboard_exports") / version
    # An existing timestamp may predate the extracts or have fewer fills.
    # Never overwrite it or silently change an explicitly requested version.
    base_version = version
    revision = 0
    while automatic and destination.exists() and not _extracts_match(runtime, destination / "xsec20", execution):
        revision += 1
        version = f"{base_version}-diag{revision}"
        destination = destination.with_name(version)
    if destination.exists():
        validate_bundle(destination)
        if _runtime_files(runtime) != _runtime_files(destination / "xsec20"):
            raise ValueError(f"Version {version} already exists with different runtime files")
        for name in _runtime_files(runtime):
            if _sha256(runtime / name) != _sha256(destination / "xsec20" / name):
                raise ValueError(f"Version {version} already exists with different runtime content")
        if not _extracts_match(runtime, destination / "xsec20", execution):
            raise ValueError(f"Version {version} already exists with different diagnostics")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    final_destination = destination
    with tempfile.TemporaryDirectory(prefix=f".{version}.", suffix=".staging", dir=destination.parent) as temporary:
        destination = Path(temporary)
        for name in _runtime_files(runtime):
            _copy(runtime / name, destination / "xsec20" / name)
        copied_runtime = _validate_runtime(destination / "xsec20")
        if copied_runtime != runtime_manifest:
            raise ValueError("Runtime changed during immutable export creation")
        staged = destination / "xsec20"
        if (staged / "horizon_diagnostics.parquet").is_file():
            _write_summary(staged / "horizon_summary.json", _horizon_summary(staged, copied_runtime))
        if execution is not None:
            _write_summary(staged / "execution_summary.json", {
                **execution, "generated_at": datetime.now(timezone.utc).isoformat(),
            })

        research = root / "data_store/crypto_momentum_research/complete_results"
        copied_research: list[str] = []
        for name in RESEARCH_FILES:
            source = research / name
            if source.is_file():
                _copy(source, destination / "research/complete" / name)
                copied_research.append(name)
        copied_research.extend(
            _build_research_extracts(research, destination / "research/complete")
        )

        inputs = root / "data_store/crypto_momentum_research/inputs"
        copied_inputs: list[str] = []
        for name in RESEARCH_INPUT_FILES:
            source = inputs / name
            if source.is_file():
                _copy(source, destination / "research/inputs" / name)
                copied_inputs.append(name)

        walkforward = root / "reports/production_like_walkforward_v1"
        copied_walkforward: list[str] = []
        for name in WALKFORWARD_FILES:
            source = walkforward / name
            if source.is_file():
                _copy(source, destination / "research/walkforward" / name)
                copied_walkforward.append(name)

        file_rows = []
        for path in sorted(destination.rglob("*")):
            if path.is_file():
                file_rows.append(
                    {
                        "path": path.relative_to(destination).as_posix(),
                        "size": path.stat().st_size,
                        "sha256": _sha256(path),
                    }
                )
        manifest = {
            "schema_version": 1,
            "version": version,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "model": runtime_manifest["model"],
            "config_id": runtime_manifest["config_id"],
            "data_cutoff": runtime_manifest["data_cutoff"],
            "runtime_schema_version": runtime_manifest["schema_version"],
            "research_files": copied_research,
            "research_input_files": copied_inputs,
            "walkforward_files": copied_walkforward,
            "files": file_rows,
        }
        (destination / "bundle_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        destination.rename(final_destination)
    return final_destination


def _remote_size(session: requests.Session, url: str) -> int:
    response = session.head(url, timeout=60)
    if response.status_code == 404:
        return 0
    response.raise_for_status()
    size = int(response.headers["content-length"])
    if size < 0:
        raise ValueError("Server returned a negative upload offset")
    return size


def _verify_remote_prefix(session: requests.Session, url: str, source: Path, size: int) -> None:
    if not size:
        return
    digest = hashlib.sha256()
    count = 0
    with session.get(url, stream=True, timeout=180) as response:
        response.raise_for_status()
        for chunk in response.iter_content(1024 * 1024):
            count += len(chunk)
            if count > size:
                raise ValueError(f"Remote file changed during identity check: {source.name}")
            digest.update(chunk)
    local = hashlib.sha256()
    with source.open("rb") as input_file:
        remaining = size
        while remaining:
            chunk = input_file.read(min(1024 * 1024, remaining))
            if not chunk:
                raise ValueError("Remote file exceeds local content")
            local.update(chunk)
            remaining -= len(chunk)
    if count != size or digest.digest() != local.digest():
        raise ValueError(f"Remote content differs for {source.name}; use a new immutable version")


def _upload_file(session: requests.Session, base_url: str, source: Path, remote_path: str, *, offset: int = 0) -> None:
    url = f"{base_url}/api/storage/files/{quote(remote_path, safe='/')}"
    local_size = source.stat().st_size
    if not 0 <= offset <= local_size:
        raise ValueError("Remote upload offset exceeds local size")
    with source.open("rb") as input_file:
        while offset < local_size:
            input_file.seek(offset)
            chunk = input_file.read(min(CHUNK_SIZE, local_size - offset))
            for attempt in range(5):
                try:
                    response = session.put(url, params={"offset": offset}, data=chunk, timeout=180)
                    response.raise_for_status()
                    new_offset = int(response.json()["size"])
                    if new_offset != offset + len(chunk):
                        raise ValueError(f"Upload did not make exact forward progress for {remote_path}")
                    offset = new_offset
                    break
                except requests.RequestException:
                    reconciled = _remote_size(session, url)
                    if not offset <= reconciled <= offset + len(chunk) or reconciled > local_size:
                        raise ValueError(f"Invalid reconciled upload offset for {remote_path}: {reconciled}")
                    if reconciled > offset:
                        _verify_remote_prefix(session, url, source, reconciled)
                        offset = reconciled
                        break
                    if attempt == 4:
                        raise
                    time.sleep(2**attempt)
    if offset != local_size:
        raise RuntimeError(f"Upload size mismatch for {remote_path}")


def _health(session: requests.Session, base_url: str, *, allow_missing: bool = False) -> dict[str, object]:
    response = session.get(f"{base_url}/api/systematic/crypto/momentum/health", timeout=60)
    if allow_missing and response.status_code == 404:
        return {}
    response.raise_for_status()
    return response.json()["meta"]


def _matches_health(health: dict[str, object], manifest: dict[str, object]) -> bool:
    return (
        all(health.get(key) == manifest.get(key) for key in ("version", "config_id", "data_cutoff", "bundle_manifest_sha256"))
        and health.get("status") == "fresh"
    )


def publish_bundle(bundle: Path, *, base_url: str, token: str, headroom_bytes: int = STORAGE_HEADROOM_BYTES) -> dict[str, object]:
    manifest = validate_bundle(bundle)
    manifest["bundle_manifest_sha256"] = _sha256(bundle / "bundle_manifest.json")
    if headroom_bytes < 0:
        raise ValueError("Storage headroom cannot be negative")
    if manifest.get("refresh_error") or manifest.get("refresh_failures") or manifest.get("refresh_status") in {"failed", "partial"}:
        raise ValueError("Bundle records a failed refresh")
    if truststore is not None:
        truststore.inject_into_ssl()
    base_url = base_url.rstrip("/")
    with requests.Session() as session:
        session.headers["Authorization"] = f"Bearer {token}"
        health = _health(session, base_url, allow_missing=True)
        active = health.get("version") == bundle.name
        if not active:
            storage = session.get(f"{base_url}/api/storage/status", timeout=60)
            storage.raise_for_status()
            if int(storage.json()["free_bytes"]) <= 0:
                raise RuntimeError("Destination storage exhausted: free_bytes=0; no uploads attempted")
        remote_root = f"systematic/crypto/momentum/versions/{bundle.name}"
        paths = [bundle / "bundle_manifest.json", *[bundle / str(row["path"]) for row in manifest["files"]]]
        uploads = []
        for path in paths:
            remote_path = f"{remote_root}/{path.relative_to(bundle).as_posix()}"
            url = f"{base_url}/api/storage/files/{quote(remote_path, safe='/')}"
            size = _remote_size(session, url)
            if size > path.stat().st_size:
                raise ValueError(f"Remote immutable file is larger than candidate: {remote_path}")
            _verify_remote_prefix(session, url, path, size)
            uploads.append((path, remote_path, size))
        if active:
            if any(size != path.stat().st_size for path, _, size in uploads) or not _matches_health(health, manifest):
                raise ValueError("Active bundle identity differs; refusing to mutate active files")
            return {"status": "confirmed", **health, "bundle_manifest_sha256": _sha256(bundle / "bundle_manifest.json")}
        storage = session.get(f"{base_url}/api/storage/status", timeout=60)
        storage.raise_for_status()
        free = int(storage.json()["free_bytes"])
        missing = sum(path.stat().st_size - size for path, _, size in uploads)
        if free <= 0 or free < missing + headroom_bytes:
            raise RuntimeError(
                f"Destination storage exhausted or insufficient: free_bytes={free}, "
                f"missing_upload_bytes={missing}, headroom_bytes={headroom_bytes}; no uploads attempted"
            )
        for path, remote_path, size in uploads:
            _upload_file(session, base_url, path, remote_path, offset=size)
        last_error = ""
        for attempt in range(5):
            try:
                response = session.post(
                    f"{base_url}/api/systematic/crypto/momentum/snapshots/activate",
                    params={"version": bundle.name},
                    timeout=180,
                )
                response.raise_for_status()
            except requests.RequestException as exc:
                last_error = str(exc)
            try:
                health = _health(session, base_url)
                if _matches_health(health, manifest):
                    return {"status": "confirmed", **health, "bundle_manifest_sha256": _sha256(bundle / "bundle_manifest.json")}
                last_error = f"Consumer identity/freshness mismatch: {health}"
            except requests.RequestException as exc:
                last_error = str(exc)
            if attempt < 4:
                time.sleep(2**attempt)
        raise RuntimeError(f"Publication not confirmed after bounded activation/readback attempts: {last_error}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and optionally publish the dashboard momentum snapshot.")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--version")
    parser.add_argument("--bundle", type=Path, help="Publish an existing immutable export without rebuilding it.")
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--base-url", default=os.getenv("MOMO_DASHBOARD_URL", ""))
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--headroom-bytes", type=int)
    args = parser.parse_args()
    if args.env_file:
        load_dotenv(args.env_file)
    else:
        load_dotenv(args.root / ".env")
    bundle = args.bundle.resolve() if args.bundle else (
        (find_current_bundle(args.root.resolve(), args.output_root) if args.version is None else None)
        or build_bundle(root=args.root.resolve(), output_root=args.output_root, version=args.version)
    )
    validate_bundle(bundle)
    print(json.dumps({"bundle": str(bundle), "version": bundle.name}, indent=2))
    if args.publish:
        if not args.base_url:
            raise ValueError("--base-url or MOMO_DASHBOARD_URL is required for publishing")
        token = os.environ.get("RENDER_DATA_UPLOAD_TOKEN", "")
        if not token:
            raise ValueError("RENDER_DATA_UPLOAD_TOKEN is required for publishing")
        result = publish_bundle(
            bundle,
            base_url=args.base_url,
            token=token,
            headroom_bytes=args.headroom_bytes if args.headroom_bytes is not None else int(
                os.getenv("REFRESH_MIN_FREE_BYTES", str(STORAGE_HEADROOM_BYTES))
            ),
        )
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
