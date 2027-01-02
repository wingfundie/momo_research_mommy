from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import threading
import time
import weakref
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from momo_bot.binance_data import get_fresh_lookback_df
from momo_bot.config import settings
from momo_bot.data_store import _read_pickle_compat
from momo_bot.process_lock import producer_lock
from momo_bot.research import carver_v4 as v
from momo_bot.research.pairs import build_pair_forecasts, pair_ratio_prices
from scripts.phase5 import BUFFER, Market

try:
    import win32con
    import win32event
    import win32file
except ImportError:
    win32file = None


def strategy_config_id(model, target_vol, gross_cap, final_buffer, execution_basis):
    spec = (model, float(target_vol), float(gross_cap), float(final_buffer), execution_basis)
    return hashlib.sha256(json.dumps(spec, separators=(",", ":"), allow_nan=False).encode()).hexdigest()[:20]


MODEL = settings.strategy_engine
TARGET_VOL = settings.target_vol_annual
GROSS_CAP = settings.gross_cap
FINAL_BUFFER_FRAC = settings.final_buffer_frac
EXECUTION_BASIS = settings.execution_basis
CONFIG_ID = strategy_config_id(MODEL, TARGET_VOL, GROSS_CAP, FINAL_BUFFER_FRAC, EXECUTION_BASIS)
TICKER_RISK_CAP = 0.25
VOLATILITY_WINDOW = 60
PORTFOLIO_VALUE = settings.portfolio_value
TAKER_SHARE = 1.0
SLIPPAGE_BPS = 5.0
SNAPSHOT_SCHEMA_VERSION = 3
HORIZONS = (20, 40, 80, 160, 320)
_BUFFER_COLUMNS = {"ts_unbuffered_weight", "drifted_prior_weight", "buffer_suppressed"}


class _FreezeError(ValueError):
    """A tracking configuration error must not be hidden by stale-cache fallback."""


def _freeze_timestamp(value):
    try:
        stamp = pd.Timestamp(value)
        if pd.isna(stamp) or stamp.date().isoformat() != value:
            raise ValueError
        return stamp
    except (TypeError, ValueError, OverflowError) as exc:
        raise _FreezeError("Expected YYYY-MM-DD for MOMO_CONFIG_FROZEN_AT") from exc


@dataclass(frozen=True)
class XSecSnapshot:
    manifest: dict[str, Any]
    ticker_history: pd.DataFrame
    portfolio: pd.DataFrame
    standalone_sr: pd.Series
    isolated_pairs: pd.DataFrame | None = field(default_factory=pd.DataFrame)
    diagnostics: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)
    source_root: Path | None = field(default=None, repr=False, compare=False)
    _cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False, compare=False)

    @property
    def data_cutoff(self) -> pd.Timestamp:
        return pd.Timestamp(self.manifest["data_cutoff"])

    @property
    def latest(self) -> pd.DataFrame:
        if self.ticker_history.empty:
            return pd.DataFrame()
        with self._lock:
            if "latest" not in self._cache:
                stamp = self.ticker_history.index.get_level_values("timestamp").max()
                self._cache["latest"] = self.ticker_history.xs(stamp, level="timestamp")
            return self._cache["latest"].copy()

    def ticker(self, symbol: str) -> pd.DataFrame:
        canonical = normalize_symbol(symbol)
        with self._lock:
            if "positions" not in self._cache:
                self._cache["positions"] = self.ticker_history.groupby(level="symbol", sort=False).indices
            positions = self._cache["positions"].get(canonical)
            if positions is None:
                raise KeyError(f"No XSec20 history is available for {canonical}")
            if canonical not in self._cache:
                self._cache[canonical] = self.ticker_history.take(positions).droplevel("symbol")
            return self._cache[canonical].copy()


def normalize_symbol(value: str) -> str:
    symbol = value.strip().upper().replace("/", "").replace("-", "")
    if not symbol.endswith("USDT"):
        symbol += "USDT"
    return symbol


def round_quantity(quantity: float, *, step_size: float | None, min_qty: float | None = None) -> float:
    if not np.isfinite(quantity):
        return 0.0
    if step_size and step_size > 0:
        rounded = math.floor(abs(quantity) / step_size + 1e-12) * step_size
        quantity = math.copysign(rounded, quantity)
        decimals = max(0, -int(math.floor(math.log10(step_size)))) if step_size < 1 else 0
        quantity = round(quantity, decimals + 1)
    if min_qty and abs(quantity) < min_qty:
        return 0.0
    return float(quantity)


def annual_metrics(returns: pd.Series) -> dict[str, float]:
    clean = returns.replace([np.inf, -np.inf], np.nan).dropna()
    if clean.empty:
        return {
            "cumulative_return": np.nan,
            "annual_return": np.nan,
            "annual_volatility": np.nan,
            "sharpe": np.nan,
            "max_drawdown": np.nan,
        }
    growth = (1.0 + clean).cumprod()
    peak = growth.cummax().clip(lower=1.0)
    annual_return = float(clean.mean() * 365)
    annual_volatility = float(clean.std(ddof=1) * np.sqrt(365)) if len(clean) > 1 else np.nan
    return {
        "cumulative_return": float(growth.iloc[-1] - 1.0),
        "annual_return": annual_return,
        "annual_volatility": annual_volatility,
        "sharpe": annual_return / annual_volatility if annual_volatility and np.isfinite(annual_volatility) else np.nan,
        "max_drawdown": float((growth / peak - 1.0).min()),
    }


def compare_returns(portfolio: pd.Series, benchmark: pd.Series) -> tuple[pd.DataFrame, dict[str, Any]]:
    aligned = pd.concat(
        [portfolio.rename("portfolio"), benchmark.rename("benchmark")], axis=1
    ).replace([np.inf, -np.inf], np.nan).dropna()
    if aligned.empty:
        raise ValueError("Portfolio and benchmark have no overlapping observations")
    portfolio_metrics = annual_metrics(aligned["portfolio"])
    benchmark_metrics = annual_metrics(aligned["benchmark"])
    benchmark_variance = float(aligned["benchmark"].var(ddof=1))
    beta = (
        float(aligned["portfolio"].cov(aligned["benchmark"]) / benchmark_variance)
        if benchmark_variance > 0
        else np.nan
    )
    metrics = {
        "start": aligned.index.min(),
        "end": aligned.index.max(),
        "observations": len(aligned),
        "portfolio": portfolio_metrics,
        "benchmark": benchmark_metrics,
        "excess_cumulative_return": portfolio_metrics["cumulative_return"] - benchmark_metrics["cumulative_return"],
        "correlation": float(aligned["portfolio"].corr(aligned["benchmark"])),
        "beta": beta,
    }
    return aligned, metrics


def _daily(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame.index = pd.to_datetime(frame.index, utc=True).tz_localize(None).normalize()
    return frame.loc[~frame.index.duplicated(keep="last")].sort_index().astype(float)


def _positive(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.where(frame.gt(0) & np.isfinite(frame))


def _open_settled(day, hour):
    return pd.Timestamp.now(tz="UTC").tz_localize(None) >= day + pd.Timedelta(hours=hour, minutes=5)


class _Market(Market):
    """Use the audited Phase 5 controls and lagged covariance on supplied live panels.

    Market.__init__ is specific to frozen files and a fixed research cutoff.
    Compact slots include yesterday's names so exits survive membership changes.
    """

    def __init__(self, close, opens, members, taker):
        self.c, self.o, self.members = close, opens, members
        self.index, self.names = close.index, list(close.columns)
        self.commission = taker.rename("taker").to_frame()
        self.returns = close.pct_change(fill_method=None)
        available = (members | members.shift(fill_value=False)).to_numpy()
        n = len(self.names)
        width = int(available.sum(axis=1).max())
        self.ids = np.full((len(close), width), n, dtype=int)
        for row, valid in zip(self.ids, available):
            row[:valid.sum()] = np.flatnonzero(valid)
        self.rows = np.arange(len(close))[:, None]
        lookup = np.full((len(close), n+1), width, dtype=int)
        lookup[self.rows, self.ids] = np.arange(width)
        lookup[:, -1] = width
        self.prev = np.vstack([np.full((1, width), width), lookup[self.rows[:-1], self.ids[1:]]])
        self.live = self.pack(members & opens.notna())
        terminal = opens.notna() & opens.shift(-1).isna() & close.notna()
        terminal.iloc[-1] = False
        self.forward = opens.shift(-1).mask(terminal, close) / opens - 1
        self.r = self.pack(self.forward.fillna(0))
        self.terminal = self.pack(terminal)
        self.covariance = self._covariance()

    def dense(self, packed):
        values = np.zeros((len(self.index), len(self.names)+1))
        values[self.rows, self.ids] = packed
        return pd.DataFrame(values[:, :-1], self.index, self.names)


def _execution_returns(close, opens, execution):
    opened = execution.notna()
    later = opened.iloc[::-1].cummax().iloc[::-1].shift(-1, fill_value=False)
    terminal = opened & ~later & opens.shift(-1).isna() & close.notna()
    terminal.iloc[-1] = False
    levels = execution.ffill()
    return levels.shift(-1).mask(terminal, close) / levels - 1, terminal


@dataclass
class _Book:
    forecast: pd.DataFrame
    signal: pd.DataFrame
    annual_vol: pd.DataFrame
    held: pd.DataFrame
    xs: pd.DataFrame
    daily: pd.DataFrame
    rules: dict
    eligibility: dict
    unbuffered: pd.DataFrame
    half_width: pd.DataFrame
    ts_unbuffered_weight: pd.DataFrame
    drifted_prior_weight: pd.DataFrame
    buffer_suppressed: pd.DataFrame


def _strategy_a(m: _Market, execution, same, boundary, *, target_vol=TARGET_VOL,
                gross_cap=GROSS_CAP, buffer_frac=FINAL_BUFFER_FRAC, cutoff_hour=1,
                slippage_bps=SLIPPAGE_BPS) -> _Book:
    """Compute open-indexed weights. Row t uses only signals through close t-1."""
    sigma = v.compute_blended_volatility(m.returns, m.members)
    eligibility = v.compute_rule_eligibility(
        m.c, sigma, "breakout", active_pit=m.members, fee_rate=m.commission.taker,
        slippage_bps=SLIPPAGE_BPS, turnover_basis="one_way", schedule="quarterly", max_cost_sr=.13)
    rules = v.select_forecast_subset(v.compute_breakout_forecasts(m.c), "breakout", "ex_fast_5")
    fc, _ = v.combine_forecasts_hierarchical({"breakout": rules}, eligibility={"breakout": eligibility})
    signal = v.compute_continuous_demeaned_xs(fc, m.members)
    annual = sigma * np.sqrt(365)
    vol = m.pack(annual.shift())

    def component(forecast, directional):
        f = m.pack(forecast.shift())
        valid = m.live & np.isfinite(f) & (vol > 0)
        raw = np.divide(f, vol, out=np.zeros_like(f), where=valid)
        if directional:
            # The audited inner control drifts on midnight opens. Only the
            # net book's outer buffer and trade ledger use shifted execution.
            normal = np.divide(.05, vol, out=np.zeros_like(vol), where=valid)
            raw = m.control(.005 * raw, valid, BUFFER, normal=normal)
        else:
            raw -= valid * (raw.sum(1) / valid.sum(1).clip(min=1))[:, None]
        return raw / m.risk(raw).clip(min=1e-12)[:, None]

    ts, xs = component(fc, True), component(signal, False)
    raw = ts + xs
    multiplier = target_vol / m.risk(raw).clip(min=1e-12)
    multiplier[~raw.any(axis=1)] = 0
    base = m.dense(raw)
    active = base.ne(0) & m.o.notna()
    normal = base.abs().sum(axis=1) / active.sum(axis=1).clip(lower=1)
    mult = pd.Series(multiplier, m.index)
    forward, term_exec = _execution_returns(m.c, m.o, execution)
    if buffer_frac:
        held = v.apply_final_layer_buffer(
            base, active, buffer_frac=buffer_frac, avg_abs_weight=active.mul(normal, axis=0),
            vol_multiplier=mult, vol_deadband=.10, forward_returns=forward, gross_cap=gross_cap)
        mult = v._hold_multiplier(mult, .10)
    else:
        held = base.mul(mult, axis=0)
        held = held.div((held.abs().sum(axis=1)/gross_cap).clip(lower=1), axis=0)
    # Keep XS dollar neutral. Attribute the net trade buffer residual to TS.
    scale = np.minimum(mult, gross_cap / base.abs().sum(axis=1).clip(lower=1e-12))
    xs_weight = m.dense(xs).mul(scale, axis=0)
    daily = v.dense_account_at_execution_prices(
        m, held, execution, cutoff_hour=cutoff_hour, same_funding=same,
        boundary_funding=boundary, execution_lag=0, slippage_bps=slippage_bps)
    # Match dense_account_at_execution_prices' realized held matrix across gaps
    # so ticker_history held weights and portfolio gross_exposure agree identically.
    opened_arr = execution.notna().to_numpy()
    term_arr = term_exec.to_numpy()
    r_arr = forward.fillna(0.0).to_numpy()
    # The outer buffer drifts its own previous output, before the ledger
    # independently carries positions across missing execution opens.
    prior = held.to_numpy()
    drift = np.zeros_like(prior)
    for t in range(1, len(prior)):
        q, r = prior[t - 1], r_arr[t - 1]
        drift[t] = q * (1 + r) / (1 + q @ r)
    drifted = pd.DataFrame(drift, index=held.index, columns=held.columns)
    q_arr = np.where(opened_arr, held.to_numpy(float), 0.0)
    for t in range(1, len(q_arr)):
        gap = ~opened_arr[t] & ~term_arr[t - 1] & (q_arr[t - 1] != 0.0)
        if gap.any():
            q_arr[t, gap] = q_arr[t - 1, gap] * (1.0 + r_arr[t - 1, gap]) / (1.0 + q_arr[t - 1] @ r_arr[t - 1])
    realized_held = pd.DataFrame(q_arr, index=held.index, columns=held.columns)
    unbuffered = base.mul(mult, axis=0)
    suppressed = (unbuffered - drifted).abs().gt(1e-10) & (realized_held - drifted).abs().le(1e-10)
    return _Book(fc, signal, annual, realized_held, xs_weight, daily, rules, eligibility,
                 unbuffered, active.mul(normal * mult * buffer_frac, axis=0),
                 unbuffered - xs_weight, drifted, suppressed)


def _contributions(weights, forward, terminal, same, boundary, taker, *, independent=False, components=None):
    """Per-leg decomposition of the dense ledger, including drift and exit trades."""
    r = forward.fillna(0.)
    gross = weights * r
    retained = weights.mask(terminal, 0.)
    exposure = retained * (1 + r)
    if independent:
        drift = exposure / (1 + gross)
    else:
        drift = exposure.div(1 + gross.sum(axis=1), axis=0)
    trades = (weights - drift.shift(fill_value=0)).abs() + weights.abs() * (1 + r) * terminal
    funding = weights * same + retained.shift(fill_value=0) * boundary
    cost = trades.mul(taker + SLIPPAGE_BPS / 1e4, axis=1)
    if components is not None:
        components.update(gross_contrib=gross, funding_contrib=funding, cost_contrib=cost)
    return gross + funding - cost


def _sharpe(returns):
    vol = returns.std()
    return returns.mean() * np.sqrt(365) / vol if vol > 0 else np.nan


def _pairs(close, execution, forward, terminal, same, boundary, taker, incomplete):
    names = list(v.PAIR_SYMBOLS)
    c, o = close[names], execution[names]
    weights = v.build_isolated_pairs_sleeve(
        c, o, sizing_mode="blended_vol_buffered", hedge_mode="vol_ratio",
        buffer_frac=.10, vol_target=settings.pairs_target_vol, gross_cap=2.,
        active_pairs=v.CANONICAL_HINDSIGHT_PAIRS)
    forecasts, _ = build_pair_forecasts(pair_ratio_prices(c), family="divergent_blend")
    sigma = v.compute_blended_volatility(c.pct_change(fill_method=None), c.notna())
    total = _contributions(weights, forward[names], terminal[names], same[names],
                           boundary[names], taker[names]).sum(axis=1).iloc[:-1]
    if incomplete:
        total.iloc[-1] = np.nan
    frames = []
    for pair in v.CANONICAL_HINDSIGHT_PAIRS:
        alt = pair[:-3] + "USDT"
        ratio = sigma[alt] / sigma.BTCUSDT
        legs = weights[[alt, "BTCUSDT"]].copy()
        legs["BTCUSDT"] = -legs[alt] * ratio.shift().fillna(0)
        cols = legs.columns
        pnl = _contributions(legs, forward[cols], terminal[cols], same[cols],
                             boundary[cols], taker[cols]).sum(axis=1).iloc[:-1]
        if incomplete:
            pnl.iloc[-1] = np.nan
        valid = forecasts[pair].shift().notna() & ratio.shift().notna()
        sr = _sharpe(pnl.where(valid))
        frames.append(pd.DataFrame({
            "pair": pair, "alt_symbol": alt, "forecast": forecasts[pair], "vol_ratio": ratio,
            "alt_weight": legs[alt].shift(-1), "btc_weight": legs.BTCUSDT.shift(-1),
            "net_btc_weight": weights.BTCUSDT.shift(-1), "standalone_sr": sr,
            "net_return": pnl, "alt_return": forward[alt], "btc_return": forward.BTCUSDT,
            "sleeve_net_return": total,
        }).iloc[:-1])
    result = pd.concat(frames).rename_axis("timestamp").reset_index()
    for leg in ("alt", "btc", "net_btc"):
        result[leg+"_notional"] = result[leg+"_weight"] * PORTFOLIO_VALUE
    return result.sort_values("timestamp", kind="stable", ignore_index=True)


def research_periods(daily: pd.DataFrame, frozen_at: str, cutoff: pd.Timestamp) -> dict:
    """Independent research samples stop at the freeze. Only the aggregate may overlap."""
    freeze = pd.Timestamp(frozen_at)
    settled = daily.loc[:cutoff].dropna(subset=["net_return"])

    def stats(label, role, window):
        returns = window.net_return
        equity = (1 + returns).cumprod()
        turnover = window.get("turnover", pd.Series(dtype=float))
        result = dict(label=label, role=role, observations=len(window),
                      start=str(window.index[0].date()) if len(window) else None,
                      end=str(window.index[-1].date()) if len(window) else None,
                      net_sharpe=_sharpe(returns),
                      cumulative_return=equity.iloc[-1] - 1 if len(window) else None,
                      annual_volatility=returns.std() * np.sqrt(365),
                      max_drawdown=(equity / equity.cummax().clip(lower=1) - 1).min(),
                      annual_turnover=turnover.mean() * 365)
        return {key: (None if isinstance(x, float) and not np.isfinite(x) else x)
                for key, x in result.items()}

    historical = settled.loc[:freeze]
    forward = stats("Forward live", "forward_live", settled.loc[settled.index > freeze])
    n = forward["observations"]
    forward["status"] = "tracking" if n < 2 else "early" if n < 30 else "active"
    return {
        "design": stats("Design 2022–2024", "in_sample", historical.loc["2022":"2024"]),
        "confirmation_2025": stats("Confirmation 2025", "oos_disjoint", historical.loc["2025":"2025"]),
        "holdout_2026": stats("Holdout 2026", "oos_disjoint", historical.loc["2026":"2026"]),
        "forward": forward,
        "full_research": stats("Full research aggregate since 2022", "aggregate", settled.loc["2022":]),
    }


def horizon_panels(close, annual, members, taker, rules, eligibility):
    """Expose the actual rule gates and reproduce their quarterly one-way cost inputs."""
    quarter = close.index.year * 4 + close.index.quarter
    ratio = (taker + SLIPPAGE_BPS / 1e4) / annual.where(members & close.notna() & annual.gt(0))
    first = ratio.notna().groupby(quarter).cumsum().eq(1)
    ratio = ratio.where(first).groupby(quarter).ffill()
    panels = dict(annual_vol=annual, history_days=close.notna().cumsum(), active=members)
    count = np.zeros(close.shape, dtype=np.uint8)
    for h in HORIZONS:
        panels[f"fc_{h}"] = rules[h]
        panels[f"el_{h}"] = eligibility[h]
        panels[f"cost_sr_{h}"] = ratio * v.turnover_per_365(v.BREAKOUT_TURNOVER[h])
        count += (eligibility[h] & rules[h].notna()).to_numpy()
    panels["fdm"] = pd.DataFrame(np.array([np.nan, *v.BREAKOUT_FDM.values()])[count],
                                 index=close.index, columns=close.columns)
    return panels


def _compact_diagnostics(book, market, keep, index, components, forward, incomplete):
    panels = horizon_panels(market.c, book.annual_vol, market.members, market.commission.taker,
                            book.rules, book.eligibility)
    panels.update(unbuffered_target=book.unbuffered.shift(-1), buffer_half_width=book.half_width.shift(-1),
                  ts_unbuffered_weight=book.ts_unbuffered_weight.shift(-1),
                  drifted_prior_weight=book.drifted_prior_weight.shift(-1),
                  buffer_suppressed=book.buffer_suppressed.shift(-1, fill_value=False),
                  execution_return=forward, **components)
    # The same sorted dates and symbols as _ticker_history, excluding the extra sizing open.
    mask = keep.to_numpy()
    columns = {}
    for key, frame in panels.items():
        values = frame.to_numpy()[:-1][mask]
        if key in _BUFFER_COLUMNS or key == "unbuffered_target":
            # Keep decisions in float64 to preserve the bridge and 1e-10 trade threshold.
            columns[key] = values
            continue
        dtype = np.uint16 if key == "history_days" else bool if values.dtype == bool else np.float32
        columns[key] = values.astype(dtype, copy=False)
    result = pd.DataFrame(columns, index=index)
    if incomplete:
        result.loc[index[-1][0], [*components, "execution_return"]] = np.nan
    return result


class XSec20Service:
    def __init__(self, *, root: Path | None = None) -> None:
        self.root = Path(root or settings.base_dir)
        self.inputs = self.root / "data_store/crypto_momentum_research/inputs"
        if not self.inputs.exists() and (self.root / "inputs").is_dir():
            self.inputs = self.root / "inputs"
        self.cache_dir = self.root / "data_store/xsec20_runtime"
        self.benchmark_dir = self.cache_dir / "benchmarks"
        self._lock = threading.Lock()
        self._snapshot: XSecSnapshot | None = None
        self._coverage_cache = None
        self._sector_cache = None
        self._sector_lock = threading.Lock()
        self._sector_watch = None
        self._sector_paths = (self.inputs / "symbol_mappings.csv", self.inputs / "coingecko_asset_metadata.json")

    @contextmanager
    def _snapshot_lock(self):
        deadline = time.monotonic() + 5
        with ExitStack() as stack:
            while True:
                try:
                    stack.enter_context(producer_lock(self.cache_dir / ".snapshot.lock"))
                    break
                except RuntimeError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(.05)
            yield

    def recorded_freeze(self, config_id: str) -> str | None:
        path = self.cache_dir / "forward_tracking.json"
        if not path.is_file():
            return None
        with self._snapshot_lock():
            records = json.loads(path.read_text(encoding="utf-8"))
            return records.get(config_id, {}).get("frozen_at")

    def _freeze_date(self, cutoff: pd.Timestamp) -> str:
        path = self.cache_dir / "forward_tracking.json"
        with self._snapshot_lock():
            records = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
            record = records.get(CONFIG_ID, {})
            previous = record.get("frozen_at")
            initial = record.get("initial_cutoff", previous or cutoff.date().isoformat())
            frozen = settings.config_frozen_at or previous or initial
            stamp = _freeze_timestamp(frozen)
            if previous and stamp < _freeze_timestamp(previous) and os.getenv("MOMO_CONFIG_FROZEN_AT_FORCE") != "1":
                raise _FreezeError("Backdating MOMO_CONFIG_FROZEN_AT requires MOMO_CONFIG_FROZEN_AT_FORCE=1")
            if previous != frozen or "initial_cutoff" not in record:
                records[CONFIG_ID] = dict(config_id=CONFIG_ID, frozen_at=frozen, initial_cutoff=initial,
                                          recorded_at_utc=pd.Timestamp.now(tz="UTC").isoformat())
                with tempfile.TemporaryDirectory(dir=self.cache_dir) as stage:
                    staging = Path(stage) / path.name
                    staging.write_text(json.dumps(records, indent=2), encoding="utf-8")
                    os.replace(staging, path)
            return frozen

    @property
    def manifest_path(self) -> Path:
        return self.cache_dir / "manifest.json"

    def _source_paths(self) -> dict[str, Path]:
        close = self.inputs / "crypto_research_prices_1d.pkl"
        if not close.exists():
            close = self.root / "data_store" / close.name
        return {
            "close_prices": close,
            "exec_0100utc": self.inputs / "portfolio_exec_0100utc.parquet",
            "exec_seed": self.inputs.parent / "carver_v4/exec_0100utc/pit_exec_0100utc_open.parquet",
            "quote_volume": self.inputs / "portfolio_quote_volume.parquet",
            "coverage": self.inputs / "refresh_coverage.json",
            "universe": self.inputs / "current_universe_snapshot.csv",
            "open_prices": self.inputs / "portfolio_open_prices.parquet",
            "funding": self.inputs / "funding_events.parquet",
            "commissions": self.inputs / "commission_rates.csv",
        }

    def _source_mtimes(self) -> dict[str, int | None]:
        return {
            name: path.stat().st_mtime_ns if path.exists() else None
            for name, path in self._source_paths().items()
        }

    def get_snapshot(self, *, refresh: bool = False) -> XSecSnapshot:
        with self._lock:
            if (
                self._snapshot is not None
                and not refresh
                and self._cache_matches_sources(self._snapshot)
            ):
                return self._snapshot
            try:
                cached = self._load_cached()
            except (OSError, ValueError, KeyError):
                # An explicit rebuild can repair an unreadable runtime from validated inputs.
                if not refresh:
                    raise
                cached = None
            if cached is not None and not refresh and self._cache_matches_sources(cached):
                self._snapshot = cached
                return cached
            try:
                self._snapshot = self.build_snapshot()
            except _FreezeError:
                raise
            except Exception:
                if cached is not None and self._matches_config(cached):
                    stale_manifest = dict(cached.manifest)
                    stale_manifest["refresh_error"] = True
                    self._snapshot = replace(cached, manifest=stale_manifest)
                else:
                    raise
            return self._snapshot

    def _load_cached(self) -> XSecSnapshot | None:
        if not self.manifest_path.is_file():
            return None
        with self._snapshot_lock():
            return self._read_cached()

    def _read_cached(self) -> XSecSnapshot | None:
        paths = {
            "manifest": self.manifest_path,
            "ticker": self.cache_dir / "ticker_history.parquet",
            "portfolio": self.cache_dir / "portfolio_daily.parquet",
            "sr": self.cache_dir / "standalone_sr.parquet",
        }
        if not all(path.exists() for path in paths.values()):
            return None
        manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
        ticker = pd.read_parquet(paths["ticker"])
        ticker["timestamp"] = pd.to_datetime(ticker["timestamp"])
        ticker = ticker.set_index(["timestamp", "symbol"]).sort_index()
        portfolio = pd.read_parquet(paths["portfolio"])
        portfolio["timestamp"] = pd.to_datetime(portfolio["timestamp"])
        portfolio = portfolio.set_index("timestamp").sort_index()
        sr_frame = pd.read_parquet(paths["sr"])
        sr = sr_frame.set_index("symbol")["standalone_sr"]
        path = self.cache_dir / "isolated_pairs.parquet"
        pairs = pd.read_parquet(path) if path.is_file() else pd.DataFrame()
        diagnostics = {}
        path = self.cache_dir / "horizon_diagnostics.parquet"
        if path.is_file():
            try:
                panel = pd.read_parquet(path)
                if panel.attrs.get("generated_at") == manifest.get("generated_at") and panel.index.equals(ticker.index):
                    diagnostics["horizon_diagnostics"] = panel
            except (OSError, ValueError):
                pass  # Optional sidecar. Older snapshots can reconstruct the panels.
        return XSecSnapshot(manifest, ticker, portfolio, sr, pairs, diagnostics, self.root)

    def _coverage_complete(self) -> bool:
        path = self.inputs / "refresh_coverage.json"
        try:
            stamp = path.stat().st_mtime_ns
            cached = self._coverage_cache
            if cached is None or cached[0] != stamp:
                complete = json.loads(path.read_text(encoding="utf-8")).get("status") == "complete"
                self._coverage_cache = (stamp, complete)
                return complete
            return cached[1]
        except FileNotFoundError:
            self._coverage_cache = None
            return True
        except (OSError, ValueError, AttributeError):
            return False

    @staticmethod
    def _matches_config(snapshot: XSecSnapshot) -> bool:
        manifest = snapshot.manifest
        return (manifest.get("config_id") == CONFIG_ID and manifest.get("model") == MODEL
                and manifest.get("portfolio_value") == PORTFOLIO_VALUE
                and manifest.get("pairs_target_vol") == settings.pairs_target_vol)

    def _cache_matches_sources(self, snapshot: XSecSnapshot) -> bool:
        if (
            not self._coverage_complete()
            or snapshot.manifest.get("refresh_error")
            or not self._matches_config(snapshot)
            or snapshot.manifest.get("schema_version") != SNAPSHOT_SCHEMA_VERSION
            or "research_periods" not in snapshot.manifest
            or not _BUFFER_COLUMNS.issubset(snapshot.diagnostics.get("horizon_diagnostics", ()))
            or (settings.config_frozen_at and settings.config_frozen_at != snapshot.manifest.get("config_frozen_at"))
        ):
            return False
        coverage = snapshot.manifest.get("exec_0100utc_coverage", {})
        if (snapshot.manifest.get("incomplete_final_open") and coverage.get("missing_final") == []
                and _open_settled(snapshot.data_cutoff + pd.Timedelta(days=1), int(EXECUTION_BASIS[:2]))):
            return False
        return snapshot.manifest.get("source_mtimes") == self._source_mtimes()

    def build_snapshot(self) -> XSecSnapshot:
        if not self._coverage_complete():
            raise RuntimeError("Cannot build XSec20 from incomplete market inputs")
        if MODEL != "carver_v4_bo_two_cont_ex_fast5" or EXECUTION_BASIS not in ("0100utc", "0000utc"):
            raise ValueError(f"Unsupported strategy or execution basis: {MODEL}, {EXECUTION_BASIS}")
        if not all(np.isfinite(x) and x > 0 for x in (TARGET_VOL, GROSS_CAP, PORTFOLIO_VALUE,
                                                       settings.pairs_target_vol)) or not 0 <= FINAL_BUFFER_FRAC <= 1:
            raise ValueError("Invalid Strategy A risk settings")
        source_mtimes = self._source_mtimes()
        paths = self._source_paths()
        universe = pd.read_csv(paths["universe"])
        symbols = sorted(universe.loc[
            universe["member"].astype(str).str.lower().isin(["true", "1"]), "symbol"])
        if not symbols or len(set(symbols)) != len(symbols):
            raise ValueError("Empty or duplicate portfolio membership")
        prices = _positive(_daily(_read_pickle_compat(paths["close_prices"])))
        if prices.reindex(columns=symbols).iloc[-1].isna().any():
            raise ValueError("Missing cutoff prices for current members")
        cutoff = prices.index[-1]
        next_day = cutoff + pd.Timedelta(days=1)

        # Splice read-only frozen PIT history through its cutoff so historical
        # portfolio returns and weights remain free of survivorship bias.
        pit_dir = self.inputs.parent / "inputs_pit_v2"
        pit_cutoff = None
        pit_members = None
        pit_close = pit_open = pit_qvol = pit_funding = pit_comm = None
        if (pit_dir / "pit_universe_10m.parquet").is_file() and (pit_dir / "pit_close_prices.parquet").is_file():
            pit_members = _daily(pd.read_parquet(pit_dir / "pit_universe_10m.parquet")).astype(bool)
            pit_cutoff = min(pit_members.index.max(), cutoff)
            pit_members = pit_members.loc[:pit_cutoff]
            pit_close = _positive(_daily(pd.read_parquet(pit_dir / "pit_close_prices.parquet"))).loc[:pit_cutoff]
            pit_open = _positive(_daily(pd.read_parquet(pit_dir / "pit_open_prices.parquet"))).loc[:pit_cutoff]
            if (pit_dir / "pit_quote_volume.parquet").is_file():
                pit_qvol = _positive(_daily(pd.read_parquet(pit_dir / "pit_quote_volume.parquet"))).loc[:pit_cutoff]
            if (pit_dir / "pit_funding_events.parquet").is_file():
                pit_funding = pd.read_parquet(pit_dir / "pit_funding_events.parquet")
            if (pit_dir / "pit_commission_rates.csv").is_file():
                pit_comm = pd.read_csv(pit_dir / "pit_commission_rates.csv").set_index("symbol").taker
            pit_active_syms = sorted(pit_members.columns[pit_members.any(axis=0)])
            model_symbols = sorted(set(symbols) | set(pit_active_syms))
        else:
            model_symbols = list(symbols)

        # One extra execution row makes today's signals tradable immediately.
        # A provisional close proxy is used only for sizing until the open settles.
        names = sorted(set(model_symbols) | set(v.PAIR_SYMBOLS))
        base_index = prices.index.union([next_day])
        if pit_close is not None:
            base_index = base_index.union(pit_close.index)
        base_index = base_index[base_index <= next_day].sort_values()
        close = prices.reindex(index=base_index, columns=names)
        if pit_close is not None:
            pit_c = pit_close.reindex(index=base_index, columns=names)
            close.loc[:pit_cutoff] = pit_c.loc[:pit_cutoff].combine_first(close.loc[:pit_cutoff])

        def panel(key):
            if not paths[key].exists():
                return pd.DataFrame(np.nan, close.index, close.columns)
            return _positive(_daily(pd.read_parquet(paths[key])).reindex_like(close))

        opens = panel("open_prices")
        if pit_open is not None:
            pit_o = pit_open.reindex(index=base_index, columns=names)
            opens.loc[:pit_cutoff] = pit_o.loc[:pit_cutoff].combine_first(opens.loc[:pit_cutoff])
        pit_only_symbols = [s for s in model_symbols if s not in symbols]
        post_pit_dates = close.index[close.index > pit_cutoff] if pit_cutoff is not None else pd.DatetimeIndex([])
        if pit_only_symbols and len(post_pit_dates):
            # Retire PIT-only symbols cleanly at pit_cutoff close instead of carrying
            # untracked symbols across post-cutoff live dates.
            opens.loc[post_pit_dates, pit_only_symbols] = np.nan
        if paths["coverage"].exists():
            report = json.loads(paths["coverage"].read_text(encoding="utf-8"))
            if report.get("required_candle") == cutoff.isoformat():
                midnight = pd.Series(report.get("next_midnight_opens", {}), dtype=float)
                opens.loc[next_day] = opens.loc[next_day].fillna(midnight)
        live = panel("exec_0100utc")
        seed = panel("exec_seed").where(live.isna())
        exact = live.fillna(seed)
        if pit_only_symbols and len(post_pit_dates):
            exact.loc[post_pit_dates, pit_only_symbols] = np.nan
        hour = int(EXECUTION_BASIS[:2])
        observed = exact if hour else opens
        last = observed.loc[next_day, symbols]
        incomplete = bool(last.isna().any() or not _open_settled(next_day, hour))
        execution = observed.fillna(opens)
        # At the extra open there is no completed daily candle yet.
        # Only populate provisional next-day opens for active live symbols and pair legs.
        live_names = sorted(set(symbols) | set(v.PAIR_SYMBOLS))
        opens.loc[next_day, live_names] = opens.loc[next_day, live_names].fillna(close.loc[cutoff, live_names])
        execution.loc[next_day, live_names] = observed.loc[next_day, live_names].fillna(opens.loc[next_day, live_names])
        required = close[symbols].notna()
        required.loc[next_day] = True

        def count(mask):
            return int((mask[symbols] & required).sum().sum())

        exact_count = count(exact.notna())
        required_count = int(required.sum().sum())
        coverage = {
            "required": required_count, "live": count(live.notna()),
            "seed": count(seed.notna()), "exact": exact_count,
            "exact_fraction": exact_count / required_count,
            "daily_fallback": count(exact.isna() & opens.notna() & close.notna()),
            "missing_final": sorted(last.index[last.isna()]),
            "final_open_date": next_day.date().isoformat(),
        }
        events = pd.read_parquet(paths["funding"])
        if pit_funding is not None:
            pit_ev = pit_funding.loc[pit_funding["symbol"].isin(names)].copy()
            pit_ev["funding_time"] = pd.to_datetime(pit_ev["funding_time"], utc=True)
            pit_end_utc = (pit_cutoff + pd.Timedelta(days=1)).tz_localize("UTC")
            pit_ev = pit_ev.loc[pit_ev["funding_time"] < pit_end_utc]
            live_ev = events.loc[events["symbol"].isin(names)].copy()
            live_ev["funding_time"] = pd.to_datetime(live_ev["funding_time"], utc=True)
            live_ev = live_ev.loc[live_ev["funding_time"] >= pit_end_utc]
            events = pd.concat([pit_ev, live_ev], ignore_index=True)
            events = events.drop_duplicates(["symbol", "funding_time"], keep="last")
        taker = pd.read_csv(paths["commissions"]).set_index("symbol").taker.reindex(names)
        if pit_comm is not None:
            taker = taker.combine_first(pit_comm.reindex(names))
        taker = taker.fillna(.0005)
        same, boundary = v.build_shifted_funding_coefficients(
            close, events, exec_prices=execution.ffill(), cutoff_hour=hour)
        forward, terminal = _execution_returns(close, opens, execution)
        if pit_members is not None:
            members = pd.DataFrame(False, index=close.index, columns=model_symbols)
            members.loc[:pit_cutoff] = pit_members.reindex(
                index=members.loc[:pit_cutoff].index, columns=model_symbols, fill_value=False)
            post_dates = members.index[members.index > pit_cutoff]
            if len(post_dates):
                live_active = close.loc[post_dates, symbols].notna()
                members.loc[post_dates, symbols] = live_active
                members.loc[next_day, :] = False
                members.loc[next_day, symbols] = members.loc[cutoff, symbols]
        else:
            members = close[model_symbols].notna()
            members.loc[next_day] = members.loc[cutoff]
        market = _Market(close[model_symbols], opens[model_symbols], members, taker[model_symbols])
        book = _strategy_a(market, execution[model_symbols], same[model_symbols], boundary[model_symbols], cutoff_hour=hour)
        held, xs = book.held, book.xs
        ts = held - xs
        ledger = [frame[model_symbols] for frame in (forward, terminal, same, boundary)] + [taker[model_symbols]]
        components = {}
        contribution = _contributions(held, *ledger, components=components)
        individual = (book.forecast / 10 * TARGET_VOL / book.annual_vol).clip(-GROSS_CAP, GROSS_CAP)
        individual = individual.shift().where(opens[model_symbols].notna()).fillna(0.)
        standalone = _contributions(individual, *ledger, independent=True)
        daily = book.daily.iloc[:-1].copy()
        if incomplete:
            daily.loc[cutoff, ["net_return", "gross_return"]] = np.nan
            contribution.loc[cutoff] = standalone.loc[cutoff] = np.nan
        standalone = standalone.iloc[:-1].where(book.forecast.shift().iloc[:-1].notna())
        sr = standalone[symbols].apply(_sharpe).rename("standalone_sr")
        ranks = book.signal.where(members).rank(axis=1, pct=True).fillna(.5)
        qvol = panel("quote_volume")
        if pit_qvol is not None:
            pit_qv = pit_qvol.reindex(index=base_index, columns=names)
            qvol.loc[:pit_cutoff] = pit_qv.loc[:pit_cutoff].combine_first(qvol.loc[:pit_cutoff])
        tiers = v.compute_tiered_slippage_bps(qvol[model_symbols])
        target_frame = held.shift(-1).iloc[:-1]
        held_frame = held.iloc[:-1]
        ts_frame = ts.shift(-1).iloc[:-1]
        xs_frame = xs.shift(-1).iloc[:-1]
        keep_mask = pd.DataFrame(False, index=held_frame.index, columns=model_symbols)
        keep_mask[symbols] = True
        if pit_members is not None:
            ledger_active = (contribution.iloc[:-1].fillna(0).ne(0)
                             | components["cost_contrib"].iloc[:-1].fillna(0).ne(0)
                             | components["funding_contrib"].iloc[:-1].fillna(0).ne(0))
            keep_mask |= members.iloc[:-1] | held_frame.ne(0) | target_frame.ne(0) | ledger_active
            keep_mask.loc[cutoff, :] = False
            keep_mask.loc[cutoff, symbols] = True
        ticker_history = self._ticker_history(
            portfolio_prices=close[model_symbols].iloc[:-1], absolute_forecast=book.forecast.iloc[:-1],
            ranks=ranks.iloc[:-1], raw_weights=book.signal.iloc[:-1],
            target=target_frame, held=held_frame, contribution=contribution.iloc[:-1],
            standalone_return=standalone, standalone_sr=sr,
            ts_weight=ts_frame, xs_weight=xs_frame,
            exec_price_0100=exact[model_symbols].fillna(opens[model_symbols]).iloc[:-1],
            adv_tier=tiers.iloc[:-1], keep_mask=keep_mask)
        net = daily.net_return
        nav = PORTFOLIO_VALUE * (1 + net.fillna(0)).cumprod()
        # Sleeve P&L uses the same open-to-open interval as gross_return.
        portfolio = daily.rename(columns={"fees": "fee", "funding_return": "funding"}).assign(
            nav=nav, drawdown=nav / nav.cummax().clip(lower=PORTFOLIO_VALUE) - 1,
            long_exposure=held.iloc[:-1].clip(lower=0).sum(axis=1),
            short_exposure=held.iloc[:-1].clip(upper=0).sum(axis=1),
            realized_volatility_60d=net.rolling(60).std() * np.sqrt(365),
            sleeve_ts_return=(ts.iloc[:-1] * forward[model_symbols].iloc[:-1]).sum(axis=1).where(net.notna()),
            sleeve_xs_return=(xs.iloc[:-1] * forward[model_symbols].iloc[:-1]).sum(axis=1).where(net.notna()),
        ).rename_axis("timestamp")
        pairs = _pairs(close, execution, forward, terminal, same, boundary, taker, incomplete)
        full = portfolio.loc["2022":]
        holdout = portfolio.loc["2026":, "net_exposure"].abs()
        manifest = {
            "schema_version": SNAPSHOT_SCHEMA_VERSION, "model": MODEL, "config_id": CONFIG_ID,
            "methodology_version": "bo_two_cont_ex_fast_5", "breakout_horizons": [20, 40, 80, 160, 320],
            "data_cutoff": cutoff.isoformat(), "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
            "pit_history_cutoff": pit_cutoff.isoformat() if pit_cutoff is not None else None,
            "universe_as_of": str(universe["as_of"].iloc[0]) if "as_of" in universe else None,
            "universe_assets": len(symbols), "fit_assets": len(model_symbols),
            "portfolio_value": PORTFOLIO_VALUE, "target_vol": TARGET_VOL, "gross_cap": GROSS_CAP,
            "final_buffer_frac": FINAL_BUFFER_FRAC, "pairs_target_vol": settings.pairs_target_vol,
            "execution_basis": EXECUTION_BASIS, "exec_0100utc_coverage": coverage,
            "rebalance": "daily", "activation": "next_open", "slippage_bps": SLIPPAGE_BPS,
            "taker_share": TAKER_SHARE, "final_weights_strictly_neutral": False,
            "holdout_mean_absolute_net_exposure": holdout.mean(),
            "holdout_max_absolute_net_exposure": holdout.max(),
            "sleeve_correlation": full.sleeve_ts_return.corr(full.sleeve_xs_return) if len(full) > 2 else None,
            "incomplete_final_open": incomplete, "source_mtimes": source_mtimes,
        }
        for period, start, end in (("design", "2022", "2024"), ("full", "2022", None),
                                   ("validation", "2024", "2025")):
            window = daily.loc[start:end].dropna(subset=["net_return"])
            equity = (1 + window.net_return).cumprod()
            manifest[period+"_net_sharpe"] = _sharpe(window.net_return)
            manifest[period+"_annual_turnover"] = window.turnover.mean() * 365
            manifest[period+"_max_drawdown"] = (equity / equity.cummax().clip(lower=1) - 1).min()
        manifest = {k: (None if isinstance(x, float) and not np.isfinite(x) else x)
                    for k, x in manifest.items()}
        panel = _compact_diagnostics(book, market, keep_mask, ticker_history.index, components, ledger[0], incomplete)
        panel.attrs["generated_at"] = manifest["generated_at"]
        # Last sizing open uses the covariance known at the cutoff close.
        ids = market.ids[-1]
        valid = ids < len(model_symbols)
        q = held.iloc[-1].to_numpy()[ids[valid]]
        marginal = q * (market.covariance[-1][np.ix_(valid, valid)] @ q)
        manifest["target_risk_variance"] = dict(zip(np.asarray(model_symbols)[ids[valid]], marginal.tolist()))
        manifest["taker_rates"] = taker[symbols].to_dict()
        if not self._coverage_complete() or source_mtimes != self._source_mtimes():
            raise RuntimeError("Market inputs changed during snapshot construction")
        frozen = self._freeze_date(cutoff)
        manifest.update(config_frozen_at=frozen, research_periods_disjoint=True,
                        research_periods=research_periods(portfolio, frozen, cutoff))
        for legacy, period in (("confirmation", "confirmation_2025"), ("holdout", "holdout_2026")):
            for field in ("net_sharpe", "annual_turnover", "max_drawdown"):
                manifest[f"{legacy}_{field}"] = manifest["research_periods"][period][field]
        snapshot = XSecSnapshot(manifest, ticker_history, portfolio, sr, pairs, {"horizon_diagnostics": panel}, self.root)
        self._persist(snapshot)
        return snapshot

    @staticmethod
    def _ticker_history(
        *,
        portfolio_prices: pd.DataFrame,
        absolute_forecast: pd.DataFrame,
        ranks: pd.DataFrame,
        raw_weights: pd.DataFrame,
        target: pd.DataFrame,
        held: pd.DataFrame,
        contribution: pd.DataFrame,
        standalone_return: pd.DataFrame,
        standalone_sr: pd.Series,
        ts_weight: pd.DataFrame,
        xs_weight: pd.DataFrame,
        exec_price_0100: pd.DataFrame,
        adv_tier: pd.DataFrame,
        keep_mask: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        frames = []
        for name, frame in (
            ("price", portfolio_prices),
            ("ts_weight", ts_weight),
            ("xs_weight", xs_weight),
            ("ts_forecast", absolute_forecast),
            ("exec_price_0100", exec_price_0100),
            ("adv_tier", adv_tier),
            ("absolute_forecast", absolute_forecast),
            ("rank", ranks),
            ("xsec_signal", raw_weights),
            ("target_weight", target),
            ("held_weight", held),
            ("contribution", contribution),
            ("standalone_return", standalone_return),
        ):
            series = frame.stack(future_stack=True).rename(name)
            frames.append(series)
        history = pd.concat(frames, axis=1)
        history.index.names = ["timestamp", "symbol"]
        if keep_mask is not None:
            mask_series = keep_mask.stack(future_stack=True).reindex(history.index, fill_value=False)
            history = history.loc[mask_series]
        history["standalone_sr"] = history.index.get_level_values("symbol").map(standalone_sr)
        history["target_notional"] = history["target_weight"] * PORTFOLIO_VALUE
        history["held_notional"] = history["held_weight"] * PORTFOLIO_VALUE
        history["estimated_quantity"] = history["target_notional"].div(history["price"].replace(0.0, np.nan))
        history["xsec_side"] = np.select(
            [history["target_weight"].gt(1e-10), history["target_weight"].lt(-1e-10)],
            ["LONG", "SHORT"],
            default="FLAT",
        )
        history["trend_side"] = np.select(
            [history["absolute_forecast"].gt(0), history["absolute_forecast"].lt(0)],
            ["LONG", "SHORT"], default="FLAT",
        )
        return history.sort_index()

    def _persist(self, snapshot: XSecSnapshot) -> None:
        with self._snapshot_lock(), tempfile.TemporaryDirectory(dir=self.cache_dir, prefix=".stage-") as staging:
            stage = Path(staging)
            snapshot.ticker_history.reset_index().to_parquet(stage / "ticker_history.parquet", index=False)
            snapshot.portfolio.reset_index().to_parquet(stage / "portfolio_daily.parquet", index=False)
            snapshot.standalone_sr.rename("standalone_sr").rename_axis("symbol").reset_index().to_parquet(
                stage / "standalone_sr.parquet", index=False)
            if snapshot.isolated_pairs is not None and not snapshot.isolated_pairs.empty:
                snapshot.isolated_pairs.to_parquet(stage / "isolated_pairs.parquet", index=False)
            panel = snapshot.diagnostics.get("horizon_diagnostics")
            if panel is not None:
                panel.to_parquet(stage / "horizon_diagnostics.parquet", compression="zstd",
                                 compression_level=5, use_dictionary=["symbol", "timestamp", "fdm", "history_days"])
            manifest = stage / "manifest.json"
            manifest.write_text(json.dumps(snapshot.manifest, indent=2, default=str), encoding="utf-8")
            for optional in ("isolated_pairs.parquet", "horizon_diagnostics.parquet"):
                if not (stage / optional).exists():
                    (self.cache_dir / optional).unlink(missing_ok=True)
            for path in stage.glob("*.parquet"):
                os.replace(path, self.cache_dir / path.name)
            os.replace(manifest, self.manifest_path)

    def benchmark_returns(
        self, symbol: str, *, start: pd.Timestamp, end: pd.Timestamp, portfolio_dates: pd.Index | None = None
    ) -> pd.Series:
        canonical = normalize_symbol(symbol)
        start, end = pd.Timestamp(start), pd.Timestamp(end)

        def aligned_returns(series):
            returns = series.loc[start:end].dropna()
            if portfolio_dates is not None:
                returns = returns.loc[returns.index.isin(portfolio_dates)]
            if not returns.empty:
                # The passive position incurs a single entry on the first shared bar.
                returns.iloc[0] -= 0.0005 + SLIPPAGE_BPS / 10_000.0
            return returns.rename(canonical)

        paths = self._source_paths()
        keys = ("exec_0100utc", "exec_seed", "open_prices") if EXECUTION_BASIS == "0100utc" else ("open_prices",)
        days = pd.date_range(start, end + pd.Timedelta(days=1), freq="D")
        prices = pd.Series(np.nan, index=days)
        for key in keys:
            if not paths[key].is_file():
                continue
            panel = pd.read_parquet(paths[key])
            if canonical in panel:
                levels = _positive(_daily(panel[[canonical]]))[canonical]
                levels.index = levels.index.tz_localize("UTC").tz_convert(days.tz)
                prices = prices.fillna(levels)
                if prices.notna().all():
                    break
        returns = prices.shift(-1).div(prices).sub(1)
        if returns.notna().any():
            return aligned_returns(returns)

        cache_path = self.benchmark_dir / f"{canonical}_1d.parquet"
        prices = pd.Series(dtype=float)
        if cache_path.exists():
            cached = pd.read_parquet(cache_path)
            cached["timestamp"] = pd.to_datetime(cached["timestamp"])
            prices = cached.set_index("timestamp")["close"].sort_index()
        if prices.empty or prices.index.min() > start or prices.index.max() < end:
            try:
                panel = _daily(_read_pickle_compat(self._source_paths()["close_prices"]))
                if canonical in panel:
                    prices = panel[canonical].dropna().rename("close")
            except Exception:
                pass
        if prices.empty or prices.index.max() < end:
            fetched = get_fresh_lookback_df(canonical, start, freq="1d")
            if fetched.empty:
                raise KeyError(f"No Binance daily history is available for {canonical}")
            fresh = fetched["Close"].rename("close")
            prices = fresh.combine_first(prices).sort_index()
            self.benchmark_dir.mkdir(parents=True, exist_ok=True)
            prices.rename_axis("timestamp").reset_index().to_parquet(cache_path, index=False)
        return aligned_returns(prices.pct_change(fill_method=None))

    def sector_symbols(self, sector: str) -> set[str]:
        with self._sector_lock:
            # On Windows a pair of stat calls can take >100 us. A non-blocking
            # directory notification lets us skip them until a file changes.
            if win32file is not None:
                try:
                    if self._sector_watch is None:
                        flags = (win32con.FILE_NOTIFY_CHANGE_FILE_NAME | win32con.FILE_NOTIFY_CHANGE_LAST_WRITE
                                 | win32con.FILE_NOTIFY_CHANGE_SIZE)
                        self._sector_watch = win32file.FindFirstChangeNotification(str(self.inputs), False, flags)
                        weakref.finalize(self, win32file.FindCloseChangeNotification, self._sector_watch)
                    elif win32event.WaitForSingleObject(self._sector_watch, 0) == win32event.WAIT_TIMEOUT:
                        if self._sector_cache is not None:
                            return self._sector_cache[1].get(sector, set()).copy()
                    else:
                        win32file.FindNextChangeNotification(self._sector_watch)
                except win32file.error:
                    pass  # No notification support on this filesystem. Check timestamps directly.
            return self._sector_by_mtime(sector)

    def _sector_by_mtime(self, sector: str) -> set[str]:
        mapping_path, metadata_path = self._sector_paths
        try:
            stamp = mapping_path.stat().st_mtime_ns
        except FileNotFoundError:
            self._sector_cache = None
            return set()
        try:
            metadata_stamp = metadata_path.stat().st_mtime_ns
        except FileNotFoundError:
            metadata_stamp = None
        key = (stamp, metadata_stamp)
        cached = self._sector_cache
        if cached is not None and cached[0] == key:
            return cached[1].get(sector, set()).copy()
        mappings = pd.read_csv(mapping_path)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_stamp is not None else {}
        terms = {
            "l1": ("Layer 1", "Smart Contract Platform"),
            "eth_beta": ("Ethereum Ecosystem", "Layer 2"),
            "sol_beta": ("Solana Ecosystem",),
            "meme": ("Meme", "Dog-Themed", "Cat-Themed"),
        }
        selected = {name: set() for name in terms}
        for row in mappings.itertuples():
            categories = metadata.get(row.provider_id, {}).get("categories") or []
            text = "\n".join(map(str, categories)).lower()
            for name, patterns in terms.items():
                if any(term.lower() in text for term in patterns):
                    selected[name].add(row.binance_symbol)
        self._sector_cache = (key, selected)
        return selected.get(sector, set()).copy()

    def is_stale(self, snapshot: XSecSnapshot, *, now_utc=None) -> bool:
        now = pd.Timestamp.now(tz="UTC") if now_utc is None else pd.to_datetime(now_utc, utc=True)
        cutoff = pd.to_datetime(snapshot.data_cutoff, utc=True)
        return cutoff.normalize() < now.normalize() - pd.Timedelta(days=1)


_SERVICE: XSec20Service | None = None


def get_xsec20_service() -> XSec20Service:
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = XSec20Service()
    return _SERVICE
