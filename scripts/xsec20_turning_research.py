"""Turning-point audit of the frozen XSec20 dashboard snapshot.

The script never refreshes or mutates production inputs. It writes a reproducible
research package under reports/xsec20_turning_points.

Run: python scripts/xsec20_turning_research.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.report_theme.report_theme import figure_html, finding, hero, metric, render_page, style_plotly

ASSETS = ["BTC", "ETH", "SOL", "HYPE", "XRP", "XLM", "ZEC", "DOGE", "WIF"]
HORIZONS = (1, 3, 7, 14, 30, 60)
OUT = ROOT / "reports" / "xsec20_turning_points"
CACHE = ROOT / "data_store" / "xsec20_runtime"
OHLC = ROOT / "reports" / "momentum_turning_points" / "data"
INPUTS = ROOT / "data_store/crypto_momentum_research/inputs"
ROUND_TRIP_COST = 0.0020  # 2 * (5 bp taker default + 5 bp slippage)


@dataclass(frozen=True)
class LabelSpec:
    family: str
    scale: str
    value: float
    window: int


SPECS = (
    LabelSpec("atr", "tactical", 2.0, 3),
    LabelSpec("atr", "major", 4.0, 10),
    LabelSpec("percent", "tactical", 0.10, 3),
    LabelSpec("percent", "major", 0.20, 10),
    LabelSpec("extrema", "tactical", 7, 3),
    LabelSpec("extrema", "major", 31, 10),
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, dict, dict[str, pd.DataFrame], pd.Timestamp, dict[str, str]]:
    ticker_path = CACHE / "ticker_history.parquet"
    portfolio_path = CACHE / "portfolio_daily.parquet"
    manifest_path = CACHE / "manifest.json"
    ticker = pd.read_parquet(ticker_path)
    ticker["timestamp"] = pd.to_datetime(ticker["timestamp"], utc=True)
    ticker["symbol"] = ticker["symbol"].astype(str)
    portfolio = pd.read_parquet(portfolio_path)
    portfolio["timestamp"] = pd.to_datetime(portfolio["timestamp"], utc=True)
    portfolio = portfolio.set_index("timestamp").sort_index()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ohlc: dict[str, pd.DataFrame] = {}
    for asset in ASSETS:
        path = OHLC / f"{asset}USDT_1d.csv"
        frame = pd.read_csv(path, parse_dates=["time"]).set_index("time").sort_index()
        frame.index = pd.to_datetime(frame.index, utc=True)
        ohlc[asset] = frame[["open", "high", "low", "close"]].astype(float)
    cutoff = min(pd.Timestamp(manifest["data_cutoff"], tz="UTC"), *(f.index.max() for f in ohlc.values()))
    hashes = {str(p.relative_to(ROOT)): sha256(p) for p in (ticker_path, portfolio_path, manifest_path)}
    hashes.update({str((OHLC / f"{a}USDT_1d.csv").relative_to(ROOT)): sha256(OHLC / f"{a}USDT_1d.csv") for a in ASSETS})
    return ticker, portfolio, manifest, ohlc, cutoff, hashes


def true_range(frame: pd.DataFrame) -> pd.Series:
    prev = frame.close.shift()
    return pd.concat([frame.high - frame.low, (frame.high - prev).abs(), (frame.low - prev).abs()], axis=1).max(axis=1)


def zigzag_labels(frame: pd.DataFrame, threshold: float, family: str) -> pd.DataFrame:
    """Sequential, alternating swings; labels store extreme and threshold-confirmation time."""
    close = frame.close.dropna()
    atr = true_range(frame).rolling(20, min_periods=20).mean()
    rows = []
    mode = 0
    extreme_i = 0
    for i in range(1, len(close)):
        price = float(close.iloc[i])
        if mode >= 0:  # seeking/maintaining a peak
            if price >= float(close.iloc[extreme_i]):
                extreme_i = i
            ext = float(close.iloc[extreme_i])
            if family == "atr":
                amount = threshold * float(atr.reindex(close.index).iloc[extreme_i])
            elif family == "relative_vol":
                amount = threshold * float(close.pct_change().rolling(20).std().iloc[extreme_i]) * ext
            else:
                amount = threshold * ext
            if np.isfinite(amount) and ext - price >= amount:
                rows.append((close.index[extreme_i], close.index[i], -1, ext))
                mode = -1
                extreme_i = i
        else:  # seeking/maintaining a trough
            if price <= float(close.iloc[extreme_i]):
                extreme_i = i
            ext = float(close.iloc[extreme_i])
            if family == "atr":
                amount = threshold * float(atr.reindex(close.index).iloc[extreme_i])
            elif family == "relative_vol":
                amount = threshold * float(close.pct_change().rolling(20).std().iloc[extreme_i]) * ext
            else:
                amount = threshold * ext
            if np.isfinite(amount) and price - ext >= amount:
                rows.append((close.index[extreme_i], close.index[i], 1, ext))
                mode = 1
                extreme_i = i
    return pd.DataFrame(rows, columns=["extreme_time", "available_time", "direction", "extreme_price"])


def extrema_labels(frame: pd.DataFrame, width: int) -> pd.DataFrame:
    half = width // 2
    close = frame.close
    rows = []
    for i in range(half, len(close) - half):
        window = close.iloc[i-half:i+half+1]
        value = close.iloc[i]
        # Earliest occurrence resolves plateaus; adjacent same-direction extrema are later deduplicated.
        if value == window.max() and window.index[window.eq(value)][0] == close.index[i]:
            rows.append((close.index[i], close.index[i+half], -1, float(value)))
        if value == window.min() and window.index[window.eq(value)][0] == close.index[i]:
            rows.append((close.index[i], close.index[i+half], 1, float(value)))
    raw = pd.DataFrame(rows, columns=["extreme_time", "available_time", "direction", "extreme_price"]).sort_values("extreme_time")
    keep = []
    for row in raw.itertuples(index=False):
        if keep and keep[-1][2] == row.direction:
            better = row.extreme_price > keep[-1][3] if row.direction == -1 else row.extreme_price < keep[-1][3]
            if better:
                keep[-1] = tuple(row)
        else:
            keep.append(tuple(row))
    return pd.DataFrame(keep, columns=raw.columns)


def make_labels(asset: str, frame: pd.DataFrame, target: str = "price") -> pd.DataFrame:
    parts = []
    for spec in SPECS:
        labels = extrema_labels(frame, int(spec.value)) if spec.family == "extrema" else zigzag_labels(frame, spec.value, spec.family)
        labels = labels.assign(asset=asset, target=target, family=spec.family, scale=spec.scale, match_window=spec.window)
        parts.append(labels)
    return pd.concat(parts, ignore_index=True)


def make_relative_labels(asset: str, wealth: pd.Series) -> pd.DataFrame:
    frame = pd.DataFrame({"open": wealth, "high": wealth, "low": wealth, "close": wealth}).dropna()
    parts = []
    rel_specs = (("relative_vol", "tactical", 2.0, 3), ("relative_vol", "major", 4.0, 10),
                 ("relative_percent", "tactical", .10, 3), ("relative_percent", "major", .20, 10),
                 ("relative_extrema", "tactical", 7, 3), ("relative_extrema", "major", 31, 10))
    for family, scale, value, window in rel_specs:
        if family == "relative_extrema":
            labels = extrema_labels(frame, int(value))
        else:
            base_family = "relative_vol" if family == "relative_vol" else "percent"
            labels = zigzag_labels(frame, value, base_family)
        parts.append(labels.assign(asset=asset, target="relative", family=family, scale=scale, match_window=window))
    return pd.concat(parts, ignore_index=True)


def change_events(series: pd.Series, detector: str) -> pd.DataFrame:
    s = series.dropna().astype(float)
    rows = []
    if detector == "slope2":
        smooth = s.ewm(span=3, adjust=False).mean()
        signs = np.sign(smooth.diff()).replace(0, np.nan).ffill()
        state = 0
        for i in range(2, len(signs)):
            pair = signs.iloc[i-1:i+1]
            if pair.notna().all() and pair.nunique() == 1:
                now = int(pair.iloc[-1])
                if state and now != state:
                    rows.append((signs.index[i], now, float(s.iloc[i])))
                state = now
    else:
        level = 0.5 if detector == "median_cross" else 0.0
        state = np.sign(s - level).replace(0, np.nan).ffill()
        flip = state.ne(state.shift()) & state.shift().notna()
        for stamp in state.index[flip]:
            rows.append((stamp, int(state.loc[stamp]), float(s.loc[stamp])))
    return pd.DataFrame(rows, columns=["signal_time", "direction", "signal_value"])


def slope_events(series: pd.Series, span: int, confirm: int) -> pd.DataFrame:
    s = series.dropna().astype(float)
    smooth = s.ewm(span=span, adjust=False).mean()
    signs = np.sign(smooth.diff()).replace(0, np.nan).ffill()
    rows, state = [], 0
    for i in range(confirm, len(signs)):
        window = signs.iloc[i-confirm+1:i+1]
        if window.notna().all() and window.nunique() == 1:
            now = int(window.iloc[-1])
            if state and now != state:
                rows.append((signs.index[i], now, float(s.iloc[i])))
            state = now
    return pd.DataFrame(rows, columns=["signal_time", "direction", "signal_value"])


def make_events(asset: str, history: pd.DataFrame) -> pd.DataFrame:
    parts = []
    definitions = (("absolute", "absolute_forecast", "slope2"), ("absolute", "absolute_forecast", "zero_cross"),
                   ("xsec", "xsec_signal", "slope2"), ("rank", "rank", "median_cross"))
    for layer, column, detector in definitions:
        e = change_events(history.set_index("timestamp")[column], detector)
        e = e.assign(asset=asset, layer=layer, detector=detector)
        parts.append(e)
    return pd.concat(parts, ignore_index=True)


def match_events(events: pd.DataFrame, labels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One-to-one nearest matching, split into anticipation and confirmation."""
    matches = []
    used_events: set[int] = set()
    used_labels: set[int] = set()
    candidates = []
    by_direction = {
        direction: part.sort_values("signal_time")
        for direction, part in events.groupby("direction")
    }
    for li, lab in labels.iterrows():
        possible = by_direction.get(lab.direction)
        if possible is None or possible.empty:
            continue
        times = possible.signal_time.to_numpy()
        window = pd.Timedelta(int(lab.match_window), "d")
        left = times.searchsorted(lab.extreme_time - window, side="left")
        right = times.searchsorted(lab.extreme_time + window, side="right")
        for ei, event in possible.iloc[left:right].iterrows():
            delta = (event.signal_time - lab.extreme_time).days
            phase = "anticipation" if delta < 0 else "confirmation"
            candidates.append((abs(delta), lab.extreme_time, event.signal_time, li, ei, delta, phase))
    for _, _, _, li, ei, delta, phase in sorted(candidates):
        if li in used_labels or ei in used_events:
            continue
        used_labels.add(li); used_events.add(ei)
        matches.append({"label_id": li, "event_id": ei, "lag_days": delta, "phase": phase})
    return pd.DataFrame(matches), events.assign(matched=[i in used_events for i in events.index])


def forward_outcomes(events: pd.DataFrame, frame: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    rows = []
    for event in events.itertuples(index=False):
        pos = frame.index.searchsorted(event.signal_time, side="right")
        if pos >= len(frame):
            continue
        entry = float(frame.open.iloc[pos])
        for horizon in HORIZONS:
            j = pos + horizon - 1
            if j >= len(frame) or frame.index[j] > cutoff:
                continue
            gross = event.direction * (float(frame.close.iloc[j]) / entry - 1.0)
            rows.append({"asset": event.asset, "layer": event.layer, "detector": event.detector,
                         "signal_time": event.signal_time, "direction": event.direction,
                         "entry_time": frame.index[pos], "horizon": horizon, "gross_return": gross,
                         "net_return": gross - ROUND_TRIP_COST})
    return pd.DataFrame(rows)


def score_combinations(all_events: pd.DataFrame, all_labels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, matches_out = [], []
    group_keys = ["asset", "layer", "detector"]
    for event_key, ev in all_events.groupby(group_keys):
        for label_key, lab in all_labels[all_labels.asset.eq(event_key[0])].groupby(["target", "family", "scale"]):
            matched, marked = match_events(ev.reset_index(drop=True), lab.reset_index(drop=True))
            for phase in ("anticipation", "confirmation", "combined"):
                m = matched if phase == "combined" else matched[matched.phase.eq(phase)]
                matched_event_ids = set(m.event_id) if len(m) else set()
                precision = len(m) / len(ev) if len(ev) else np.nan
                recall = len(m) / len(lab) if len(lab) else np.nan
                months = max((ev.signal_time.max() - ev.signal_time.min()).days / 30.4375, 1) if len(ev) > 1 else np.nan
                random_precision = 0.0
                if len(ev) and len(lab):
                    first, last = ev.signal_time.min().normalize(), ev.signal_time.max().normalize()
                    total_days = max((last-first).days+1, 1)
                    for direction, share in ev.direction.value_counts(normalize=True).items():
                        covered = set()
                        for row in lab[lab.direction.eq(direction)].itertuples(index=False):
                            width = int(row.match_window)
                            lo = -width if phase in ("anticipation", "combined") else 0
                            hi = width if phase in ("confirmation", "combined") else -1
                            for day in pd.date_range(row.extreme_time+pd.Timedelta(lo,"d"), row.extreme_time+pd.Timedelta(hi,"d"), freq="D"):
                                if first <= day <= last: covered.add(day)
                        random_precision += float(share) * len(covered) / total_days
                rows.append(dict(asset=event_key[0], layer=event_key[1], detector=event_key[2],
                                 target=label_key[0], family=label_key[1], scale=label_key[2], phase=phase,
                                 events=len(ev), turns=len(lab), matches=len(m), precision=precision,
                                 random_precision=random_precision, precision_uplift=precision-random_precision,
                                 recall=recall, false_warnings=len(ev)-len(matched_event_ids),
                                 false_warnings_per_month=(len(ev)-len(matched_event_ids))/months if np.isfinite(months) else np.nan,
                                 median_lag=float(m.lag_days.median()) if len(m) else np.nan))
            if len(matched):
                detail = matched.copy()
                detail["asset"], detail["layer"], detail["detector"] = event_key
                detail["target"], detail["family"], detail["scale"] = label_key
                matches_out.append(detail)
    return pd.DataFrame(rows), pd.concat(matches_out, ignore_index=True) if matches_out else pd.DataFrame()


def build_warning_state(events: pd.DataFrame, index: pd.DatetimeIndex, target_weight: pd.Series, duration: int) -> pd.Series:
    state = pd.Series(1.0, index=index)
    target = target_weight.reindex(index).fillna(0)
    for event in events.sort_values("signal_time").itertuples(index=False):
        loc = index.searchsorted(event.signal_time, side="right")
        if loc == 0 or loc >= len(index) or index[loc - 1] != event.signal_time:
            continue
        current = float(target.iloc[loc - 1])
        if current and np.sign(current) != event.direction:
            state.iloc[loc:min(loc + duration, len(state))] = np.minimum(state.iloc[loc:min(loc + duration, len(state))], 0.5)
    return state


def economic_tests(ticker: pd.DataFrame, events: pd.DataFrame, cutoff: pd.Timestamp, *,
                   open_prices: pd.DataFrame | None = None, funding_events: pd.DataFrame | None = None,
                   cost_rate: float = ROUND_TRIP_COST / 2) -> tuple[pd.DataFrame, pd.DataFrame]:
    from scripts.execute_full_crypto_study import funding_coefficients

    rows, daily_parts = [], []
    if open_prices is None:
        if "open" in ticker:
            open_prices = ticker.pivot(index="timestamp", columns="symbol", values="open")
        else:
            open_prices = pd.read_parquet(INPUTS / "portfolio_open_prices.parquet")
    opens = open_prices.copy()
    opens.index = pd.to_datetime(opens.index, utc=True)
    if ticker.timestamp.dt.tz is None:
        opens.index = opens.index.tz_localize(None)
    opens = opens.sort_index().loc[:cutoff]
    if funding_events is None:
        funding_events = pd.read_parquet(INPUTS / "funding_events.parquet")
    same, midnight = funding_coefficients(opens, funding_events, open_prices=opens)
    for asset in ASSETS:
        symbol = asset + "USDT"
        h = ticker[ticker.symbol.eq(symbol)].set_index("timestamp").sort_index().loc[:cutoff]
        if h.empty:
            continue
        prices = opens[symbol].reindex(h.index)
        forward = prices.shift(-1).div(prices).sub(1)
        held = h.held_weight.fillna(0.0)
        intraday = same[symbol].reindex(h.index, fill_value=0.0)
        boundary = midnight[symbol].reindex(h.index, fill_value=0.0)

        def evaluate(position):
            turnover = position.diff().abs().fillna(position.abs())
            funding = position * intraday + position.shift(1, fill_value=0) * boundary
            gross = position * forward + funding
            return gross - turnover * cost_rate, gross - turnover * (2 * cost_rate), turnover

        baseline, baseline_2x, base_turnover = evaluate(held)
        valid = forward.notna() & np.isfinite(forward)
        baseline, baseline_2x = baseline[valid], baseline_2x[valid]
        for layer in ("absolute", "xsec", "rank"):
            for detector in events[(events.asset.eq(asset)) & (events.layer.eq(layer))].detector.unique():
                ev = events[(events.asset.eq(asset)) & (events.layer.eq(layer)) & (events.detector.eq(detector))]
                for scale, duration in (("tactical", 7), ("major", 30)):
                    reduce = build_warning_state(ev, h.index, h.target_weight, duration)
                    for policy, factor in (("reduce50", reduce), ("exit", reduce.where(reduce.eq(1), 0.0))):
                        managed, managed_2x, turnover = evaluate(held * factor)
                        managed, managed_2x = managed[valid], managed_2x[valid]
                        overlay_turnover = (turnover - base_turnover)[valid]
                        incremental = managed - baseline
                        rng = np.random.default_rng(20261004 + len(rows))
                        values = incremental.to_numpy(float)
                        boot = []
                        if len(values) >= 90:
                            starts = np.arange(max(1, len(values)-90+1))
                            for _ in range(300):
                                picks = rng.choice(starts, size=math.ceil(len(values)/90), replace=True)
                                sample = np.concatenate([values[x:x+90] for x in picks])[:len(values)]
                                boot.append(float(np.mean(sample)*365))
                        ci_low, ci_high = (np.quantile(boot, [.025,.975]) if boot else (np.nan, np.nan))
                        rows.append({"asset": asset, "layer": layer, "detector": detector, "scale": scale,
                                     "policy": policy, "days": len(incremental),
                                     "baseline_net_return": (1+baseline).prod()-1,
                                     "managed_net_return": (1+managed).prod()-1,
                                     "incremental_net_return": (1+managed).prod()/(1+baseline).prod()-1,
                                     "incremental_ann_return": incremental.mean()*365,
                                     "incremental_ann_ci_low": ci_low, "incremental_ann_ci_high": ci_high,
                                     "double_cost_incremental_net_return": (1+managed_2x).prod()/(1+baseline_2x).prod()-1,
                                     "overlay_turnover": overlay_turnover.sum()})
                        daily_parts.append(pd.DataFrame({"timestamp": baseline.index, "asset": asset, "layer": layer,
                                                        "detector": detector, "scale": scale, "policy": policy,
                                                        "baseline": baseline.values, "managed": managed.values,
                                                        "incremental": incremental.values}))
                # Standalone reversal: next-open proxy using production held-weight magnitude, 7-day hold.
                direction = pd.Series(0.0, index=h.index)
                for e in ev.itertuples(index=False):
                    loc = h.index.searchsorted(e.signal_time, side="right")
                    if loc < len(h): direction.iloc[loc:min(loc+7, len(h))] = e.direction
                weight = direction * held.abs().rolling(60, min_periods=1).median()
                reversal, reversal_2x, reversal_turnover = evaluate(weight)
                reversal = reversal[valid]
                rows.append({"asset": asset, "layer": layer, "detector": detector, "scale": "tactical",
                             "policy": "reversal_proxy", "days": len(reversal), "baseline_net_return": 0.0,
                             "managed_net_return": (1+reversal).prod()-1, "incremental_net_return": (1+reversal).prod()-1,
                             "incremental_ann_return": reversal.mean()*365, "incremental_ann_ci_low": np.nan,
                             "incremental_ann_ci_high": np.nan, "double_cost_incremental_net_return": (1+reversal_2x[valid]).prod()-1,
                             "overlay_turnover": reversal_turnover[valid].sum()})
    return pd.DataFrame(rows), pd.concat(daily_parts, ignore_index=True) if daily_parts else pd.DataFrame()


def _period_stats(events: pd.DataFrame, labels: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    ev = events[events.signal_time.between(start, end)].reset_index(drop=True)
    lab = labels[labels.extreme_time.between(start, end) & labels.available_time.le(end)].reset_index(drop=True)
    matched, _ = match_events(ev, lab)
    months = max((end-start).days/30.4375, 1)
    return {"events":len(ev), "turns":len(lab), "matches":len(matched),
            "precision":len(matched)/len(ev) if len(ev) else np.nan,
            "recall":len(matched)/len(lab) if len(lab) else np.nan,
            "false_warnings_per_month":(len(ev)-len(matched))/months}


def walkforward_improvements(ticker: pd.DataFrame, labels: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Leave-one-asset-out common selection and asset-specific selection of slope variants."""
    candidates = []
    for asset in ASSETS:
        h = ticker[ticker.symbol.eq(asset+"USDT")].set_index("timestamp").sort_index()
        for layer, column in (("absolute","absolute_forecast"),("xsec","xsec_signal")):
            for span in (1,3,5):
                for confirm in (1,2,3):
                    e = slope_events(h[column], span, confirm)
                    if len(e):
                        candidates.append(e.assign(asset=asset, layer=layer, span=span, confirm=confirm,
                                                   candidate=f"{layer}_s{span}_c{confirm}"))
    candidates = pd.concat(candidates, ignore_index=True)
    # The tuning phase has one prespecified target family to avoid choosing the
    # easiest hindsight label. Other families remain equal-status fixed audits.
    price_labels = labels[labels.target.eq("price") & labels.family.eq("atr")]
    folds = pd.date_range(pd.Timestamp("2024-01-01", tz=cutoff.tz), cutoff-pd.Timedelta(60,"d"), freq="6MS")
    raw_rows = []
    for test_start in folds:
        test_end = min(test_start + pd.DateOffset(months=6) - pd.Timedelta(1,"d"), cutoff)
        train_end = test_start - pd.Timedelta(61,"d")
        for family, scale in price_labels[["family","scale"]].drop_duplicates().itertuples(index=False):
            labs_group = price_labels[(price_labels.family.eq(family)) & (price_labels.scale.eq(scale))]
            for asset in ASSETS:
                asset_labs = labs_group[labs_group.asset.eq(asset)]
                if asset_labs.empty:
                    continue
                for name in candidates.candidate.unique():
                    ev = candidates[(candidates.asset.eq(asset)) & (candidates.candidate.eq(name))]
                    if ev.empty: continue
                    known = asset_labs[asset_labs.available_time.le(train_end)]
                    if known.empty or ev.signal_time.min() > train_end:
                        continue
                    start=max(ev.signal_time.min(),known.extreme_time.min())
                    train=_period_stats(ev,known,start,train_end)
                    test=_period_stats(ev,asset_labs,test_start,test_end)
                    raw_rows.append({"asset":asset,"family":family,"scale":scale,"test_start":test_start,
                                     "test_end":test_end,"candidate":name,
                                     **{"train_"+k:v for k,v in train.items()},**{"test_"+k:v for k,v in test.items()}})
    if not raw_rows:
        return pd.DataFrame()
    raw=pd.DataFrame(raw_rows)
    rows=[]
    for (family,scale,test_start), block in raw.groupby(["family","scale","test_start"]):
        for asset in block.asset.unique():
            own=block[block.asset.eq(asset)]
            common=(block[~block.asset.eq(asset)].groupby("candidate",as_index=False)
                    .agg(train_events=("train_events","sum"),train_turns=("train_turns","sum"),
                         train_matches=("train_matches","sum"),
                         train_false_warnings_per_month=("train_false_warnings_per_month","mean")))
            common["train_precision"]=common.train_matches/common.train_events.replace(0,np.nan)
            common["train_recall"]=common.train_matches/common.train_turns.replace(0,np.nan)
            options={"common":common,"asset":own[["candidate","train_precision","train_recall","train_false_warnings_per_month"]]}
            for selection,table in options.items():
                table=table.dropna(subset=["train_precision"])
                if table.empty: continue
                eligible=table[table.train_false_warnings_per_month.le(2)]
                pool=eligible if len(eligible) else table.sort_values("train_false_warnings_per_month").head(1)
                chosen=pool.sort_values(["train_precision","train_recall"],ascending=False).iloc[0]
                if not own.candidate.eq(chosen.candidate).any():
                    continue
                test=own[own.candidate.eq(chosen.candidate)].iloc[0]
                rows.append({"asset":asset,"family":family,"scale":scale,"selection":selection,
                             "test_start":test_start,"test_end":test.test_end,"candidate":chosen.candidate,
                             "train_precision":chosen.train_precision,"train_recall":chosen.train_recall,
                             "train_false_warnings_per_month":chosen.train_false_warnings_per_month,
                             **{c:test[c] for c in own.columns if c.startswith("test_")}})
    return pd.DataFrame(rows)


def html_table(frame: pd.DataFrame, cols: list[str], pct: set[str] | None = None) -> str:
    pct = pct or set()
    f = frame[cols].copy()
    for col in cols:
        if col in pct:
            f[col] = f[col].map(lambda x: "—" if pd.isna(x) else f"{x:.1%}")
        elif pd.api.types.is_float_dtype(f[col]):
            f[col] = f[col].map(lambda x: "—" if pd.isna(x) else f"{x:.2f}")
    return '<div class="table-wrap" tabindex="0">'+f.to_html(index=False, border=0, escape=True)+'</div>'


def render_report(manifest: dict, cutoff: pd.Timestamp, scores: pd.DataFrame, econ: pd.DataFrame,
                  outcomes: pd.DataFrame, coverage: pd.DataFrame, walkforward: pd.DataFrame) -> str:
    combined = scores[scores.phase.eq("combined")]
    primary = econ[(econ.policy.eq("reduce50")) & (econ.scale.eq("tactical"))]
    best = primary.sort_values("incremental_net_return", ascending=False).groupby("asset").head(1)
    profitable = int(best.incremental_net_return.gt(0).sum())
    supported = int(best.incremental_ann_ci_low.gt(0).sum())
    available = int(best.asset.nunique())
    budget = combined.false_warnings_per_month.le(2).mean()
    med_lag = combined.median_lag.median()
    intro = hero("XSEC20 TURNING-POINT AUDIT", "Do current momentum signals", "help around crypto turns?",
                 "A frozen, nine-asset audit of advance warnings, delayed confirmation and three economic uses. Price turns and relative-leadership turns are kept distinct.",
                 [f"Model {manifest['model']}", f"OHLC cutoff {cutoff.date()}", "9 assets", "Exploratory evidence"])
    metrics = '<section class="metrics">'+''.join([
        metric("Best-rule winners", f"{profitable}/{available}", "available assets with positive retrospectively selected overlay"),
        metric("Alert budget met", f"{budget:.0%}", "detector × label combinations at ≤2 false alerts/month"),
        metric("Median matched lag", f"{med_lag:+.1f}d", "negative leads; positive confirms"),
        metric("Scored outcomes", f"{len(outcomes):,}", "fully observed next-open event horizons")])+"</section>"
    findings = '<section class="findings">'+finding(1, "Evidence is mostly inconclusive",
        f"The best prespecified 50% overlay increased net return for {profitable} of {available} available assets, but only {supported} retained a 95% block-bootstrap interval above zero. Best-rule results include selection bias.")+finding(2, "Detection depends on the label",
        "ATR swings, percentage swings and centered extrema produce separate verdicts. Centered extrema are hindsight scoring labels and never trading inputs.")+finding(3, "Rank is a different question",
        "Cross-sectional rank changes can identify leadership turns while the asset's own price trend continues. Absolute and relative layers are therefore never pooled.")+"</section>"

    pivot = combined[combined.target.eq("price")].groupby(["layer","family","scale"], as_index=False).agg(precision=("precision","mean"), recall=("recall","mean"), false_warnings_per_month=("false_warnings_per_month","mean"))
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Mean precision", "Mean recall"))
    for layer in pivot.layer.unique():
        q=pivot[pivot.layer.eq(layer)]; labels=q.family+" / "+q.scale
        fig.add_trace(go.Bar(name=layer, x=labels, y=q.precision),1,1)
        fig.add_trace(go.Bar(name=layer, x=labels, y=q.recall, showlegend=False),1,2)
    fig.update_yaxes(tickformat=".0%", range=[0, max(.05, pivot[["precision","recall"]].max().max()*1.15)])
    style_plotly(fig, "Turning-point detection varies by signal layer and label", 520)
    chart = figure_html(fig.to_html(full_html=False, include_plotlyjs=False), "Detection summary across the nine requested assets",
                        "One-to-one matching. A warning can match only one turn and each turn only one warning.", "summary.csv")

    top = best[["asset","layer","detector","scale","incremental_net_return","incremental_ann_ci_low","incremental_ann_ci_high","double_cost_incremental_net_return","managed_net_return","baseline_net_return","overlay_turnover"]]
    detection = combined.sort_values(["asset","target","family","scale","precision"], ascending=[True,True,True,True,False]).groupby(["asset","target","family","scale"]).head(1)
    coverage_table = html_table(coverage, ["asset","start","end","observations","labels","events"])
    econ_table = html_table(top, list(top.columns), {"incremental_net_return","double_cost_incremental_net_return","managed_net_return","baseline_net_return"})
    det_table = html_table(detection, ["asset","target","family","scale","layer","detector","events","turns","precision","recall","false_warnings_per_month","median_lag"], {"precision","recall"})
    wf_summary = walkforward.groupby(["selection","family","scale"],as_index=False).agg(
        folds=("test_precision","count"), test_precision=("test_precision","mean"),
        test_recall=("test_recall","mean"), test_false_warnings_per_month=("test_false_warnings_per_month","mean"))
    wf_table = html_table(wf_summary, list(wf_summary.columns), {"test_precision","test_recall"})
    methods = """
    <section id="methods"><h2>Method and interpretation</h2>
    <p>The fixed audit tests span-3 slope reversals confirmed on two closes, zero crossings of the absolute forecast, and median crossings of rank. Signals are calculated by the production XSec20 model over its full universe; only the nine named assets are requested and WIF is explicitly unavailable in the snapshot. ATR labels use trailing 20-day true range. Percentage labels use alternating 10%/20% swings. Local extrema use centered 7/31-day windows. All labels store both the extreme date and the later date when the label becomes knowable.</p>
    <p>Warnings are matched one-to-one within ±3 days for tactical turns and ±10 days for major turns. Negative lag is anticipation; non-negative lag is confirmation. Forward outcomes enter at the next daily open and retain only fully observed 1, 3, 7, 14, 30 and 60-day horizons. Random precision is the direction-weighted fraction of eligible calendar days covered by matching windows; precision uplift is reported against that alert-frequency-aware baseline.</p>
    <p>The primary overlay halves an adverse production position for 7 or 30 days. Each policy earns open-to-open returns on its actual positions, with historical funding and 10 bp per unit of one-way turnover. Exit tests set exposure to zero. Reversal tests use the production position magnitude as a risk proxy.</p>
    <aside class="callout"><strong>Limits.</strong> The study is retrospective, the universe is not point-in-time, and 2026 was examined in prior research. HYPE has a short genuine price history. Confidence intervals and a prospective freeze are required before operational use. Archived XSec20 history does not contain component forecasts, so fast/slow component-disagreement tests require a separately versioned reconstruction and are not represented as observed dashboard history here.</aside></section>
    """
    body = intro + '<nav><a href="#coverage">Coverage</a><a href="#detection">Detection</a><a href="#economics">Economics</a><a href="#methods">Method</a></nav>' + metrics + findings
    body += '<section id="coverage"><h2>Coverage and evidence</h2>'+coverage_table+'</section>'
    body += '<section id="detection"><h2>Turning-point detection</h2>'+chart+det_table+'<h3>Chronological improvement search</h3><p>Common rules are selected from the other assets; asset rules are selected from that asset alone. Every test fold follows a 60-day purge. The grid is limited to spans 1/3/5 and confirmations 1/2/3.</p>'+wf_table+'</section>'
    body += '<section id="economics"><h2>Primary economic test</h2><p>Best prespecified 50% exposure-reduction rule per asset, ranked retrospectively. Full results include every rule, scale and policy.</p>'+econ_table+'</section>'
    body += methods + '<section><h2>Downloads and reproduction</h2><p><a href="events.csv">events.csv</a> · <a href="labels.csv">labels.csv</a> · <a href="matches.csv">matches.csv</a> · <a href="summary.csv">summary.csv</a> · <a href="walkforward_improvements.csv">walk-forward.csv</a> · <a href="economic_summary.csv">economic_summary.csv</a> · <a href="event_outcomes.csv">event_outcomes.csv</a> · <a href="manifest.json">manifest.json</a> · <a href="PROSPECTIVE_PROTOCOL.md">prospective protocol</a></p><p>Rebuild: <code>python scripts/xsec20_turning_research.py --offline</code></p></section>'
    return render_page("XSec20 turning-point audit", body, plotly=True, accent="blue")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="Documentary flag: inputs are always frozen local files")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ticker, portfolio, manifest, ohlc, cutoff, hashes = load_inputs()
    price_panel = ticker.pivot(index="timestamp", columns="symbol", values="price").sort_index().loc[:cutoff]
    universe_returns = price_panel.pct_change(fill_method=None)
    events_parts, labels_parts, outcomes_parts, coverage_rows = [], [], [], []
    for asset in ASSETS:
        hist = ticker[ticker.symbol.eq(asset+"USDT")].copy()
        hist = hist[hist.timestamp.le(cutoff) & hist.price.notna()]
        frame = ohlc[asset].loc[:cutoff]
        if hist.empty:
            coverage_rows.append({"asset":asset,"start":"unavailable","end":cutoff.date(),
                                  "observations":0,"labels":0,"events":0})
            continue
        common_start = max(hist.timestamp.min(), frame.index.min())
        hist = hist[hist.timestamp.ge(common_start)]
        frame = frame.loc[common_start:]
        labels = make_labels(asset, frame, "price")
        symbol = asset + "USDT"
        if symbol in universe_returns:
            benchmark = universe_returns.drop(columns=symbol).mean(axis=1, skipna=True)
            relative = (1.0 + universe_returns[symbol].sub(benchmark)).cumprod().mul(100).loc[common_start:cutoff]
            labels = pd.concat([labels, make_relative_labels(asset, relative)], ignore_index=True)
        events = make_events(asset, hist)
        labels_parts.append(labels); events_parts.append(events)
        outcomes_parts.append(forward_outcomes(events, frame, cutoff))
        coverage_rows.append({"asset":asset,"start":common_start.date(),"end":cutoff.date(),"observations":len(frame),"labels":len(labels),"events":len(events)})
    events = pd.concat(events_parts, ignore_index=True)
    labels = pd.concat(labels_parts, ignore_index=True)
    outcomes = pd.concat(outcomes_parts, ignore_index=True)
    scores, matches = score_combinations(events, labels)
    funding_path = INPUTS / "funding_events.parquet"
    hashes[str(funding_path.relative_to(ROOT))] = sha256(funding_path)
    opens = pd.DataFrame({asset + "USDT": frame.open for asset, frame in ohlc.items()})
    econ, daily = economic_tests(ticker, events, cutoff, open_prices=opens, funding_events=pd.read_parquet(funding_path))
    walkforward = walkforward_improvements(ticker, labels, cutoff)
    coverage = pd.DataFrame(coverage_rows)
    for name, frame in (("events",events),("labels",labels),("matches",matches),("summary",scores),
                        ("event_outcomes",outcomes),("economic_summary",econ),("economic_daily",daily),("coverage",coverage)):
        frame.to_csv(OUT/f"{name}.csv", index=False)
    walkforward.to_csv(OUT/"walkforward_improvements.csv", index=False)
    research_manifest = {"schema_version":1,"generator":"scripts/xsec20_turning_research.py","offline":bool(args.offline),
                         "model":manifest["model"],"config_id":manifest["config_id"],"snapshot_cutoff":manifest["data_cutoff"],
                         "ohlc_common_cutoff":str(cutoff),"assets":ASSETS,"horizons":HORIZONS,"round_trip_cost":ROUND_TRIP_COST,
                         "input_hashes":hashes,"limitations":["retrospective evidence","current-membership historical universe","component forecasts absent from archive"]}
    (OUT/"manifest.json").write_text(json.dumps(research_manifest, indent=2, default=str), encoding="utf-8")
    protocol = """# Six-month prospective protocol

1. Freeze one detector, layer, scale, duration and overlay policy per asset from this report. Record the configuration hash before observing new outcomes.
2. Log every completed-candle signal, intended next-open action, actual open used, target and held weight, fees, slippage and funding. Never rewrite earlier predictions.
3. Run for six calendar months, then wait up to 60 days for all outcomes to mature. Label incomplete events as censored.
4. Primary endpoint: incremental compounded net return of the frozen 50% reduction overlay versus unchanged production positions. Secondary endpoints: exit/re-entry, reversal proxy, precision, recall, warning rate and lead/lag by each label family.
5. Report every asset, including zero-event and adverse results. Any detector or threshold change creates a new version and restarts its prospective clock.
"""
    (OUT/"PROSPECTIVE_PROTOCOL.md").write_text(protocol, encoding="utf-8")
    (OUT/"index.html").write_text(render_report(manifest, cutoff, scores, econ, outcomes, coverage, walkforward), encoding="utf-8")
    print(f"Wrote {OUT/'index.html'}")


if __name__ == "__main__":
    main()
