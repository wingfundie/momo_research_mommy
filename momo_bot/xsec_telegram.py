from __future__ import annotations

import asyncio
import io
import re
import sqlite3
from dataclasses import replace
from functools import cached_property
from threading import Lock
from time import monotonic
import logging
from types import SimpleNamespace
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from telegram import InputMediaPhoto, Update
from telegram.constants import ChatAction
from telegram.ext import ContextTypes

import trading_bot as positions_api
from momo_bot.chart_theme import (
    changes_figure, get_cached_figures_bytes,
    execution_label,
    attribution_figure, conflicts_figure, diversification_figure, pairs_figure,
    regime_figure, render_figures_bytes, replay_figure, sleeves_figure,
    speeds_figure, speeds_performance_figure, why_figure,
    performance_figures,
    portfolio_figure,
    risk_figure,
    signal_distribution_figure,
    ticker_figures,
)
from momo_bot.analytics import get_analytics
from momo_bot.auto_refresh import get_refresh_manager
from momo_bot import telegram_ui as ui
from momo_bot.telegram_ui import (
    ButtonSpec, DetailSection, Report, TableBlock, ascii_coin, clean_coin,
    fmt_dollars, fmt_plain, fmt_qty, fmt_short_date, fmt_signed, send_report,
    card_header, esc, fmt_num,
)
from momo_bot.config import settings
from momo_bot.execution_telemetry import ExecutionTelemetryStore
from momo_bot.costs import BacktestCostConfig
from momo_bot.exchanges.binance_futures import BinanceFuturesExchange
from momo_bot.xsec20 import (
    CONFIG_ID,
    GROSS_CAP,
    MODEL,
    PORTFOLIO_VALUE,
    SLIPPAGE_BPS,
    TARGET_VOL,
    EXECUTION_BASIS,
    FINAL_BUFFER_FRAC,
    XSecSnapshot,
    annual_metrics,
    compare_returns,
    get_xsec20_service,
    normalize_symbol,
    round_quantity,
)


_LOOKBACK_PATTERN = re.compile(r"^(\d{1,4})([dwmy])$")
_LOOKBACK_MULTIPLIERS = {"d": 1, "w": 7, "m": 30, "y": 365}


def _is_authorized(update, *, sensitive_account=False) -> bool:
    users = getattr(settings, "telegram_allowed_user_ids", ())
    chats = getattr(settings, "telegram_allowed_chat_ids", ())
    chat = getattr(update, "effective_chat", None)
    if users or chats:
        user = getattr(update, "effective_user", None)
        return (not users or getattr(user, "id", None) in users) and (
            not chats or getattr(chat, "id", None) in chats)
    return not sensitive_account or chat is None or getattr(chat, "type", "private") == "private"


def lookback_token(value: str) -> tuple[str, int | None] | None:
    token = str(value).strip().lower()
    if token == "all":
        return "all", None
    match = _LOOKBACK_PATTERN.fullmatch(token)
    if match is None:
        return None
    amount = int(match.group(1))
    days = amount * _LOOKBACK_MULTIPLIERS[match.group(2)]
    if amount < 1 or days > 3650:
        return None
    return token, days


def parse_lookback(
    args: Iterable[str],
    *,
    default: str | None,
) -> tuple[str | None, int | None]:
    for value in args:
        parsed = lookback_token(str(value))
        if parsed is not None:
            return parsed
    if default is None:
        return None, None
    parsed_default = lookback_token(default)
    if parsed_default is None:
        raise ValueError(f"Invalid default lookback: {default}")
    return parsed_default


def _window(frame, days: int | None):
    if days is None or frame.empty:
        return frame
    start = frame.index.max() - pd.Timedelta(days=days - 1)
    return frame.loc[frame.index >= start]


def _standalone_sharpe(snapshot: XSecSnapshot, days: int | None) -> pd.Series:
    return get_analytics(snapshot).standalone_sharpe(days)


def wants_legacy(args: Iterable[str]) -> bool:
    return any(str(arg).lower() == "legacy" for arg in args)


def result_count(args: Iterable[str], default: int = 10) -> int:
    for arg in args:
        try:
            return min(max(int(arg), 1), 25)
        except (TypeError, ValueError):
            continue
    return default


def _side(value):
    return "LONG" if value > 1e-10 else "SHORT" if value < -1e-10 else "FLAT"


def _sr(value, decimals=2):
    # Constant series can produce absurd ratios from floating-point residuals.
    return fmt_plain(None if value is None or abs(value) > 1e12 else value, decimals)


def _pct(value, decimals=1, *, signed=False):
    """Convert a fractional weight or return to points for a percent column."""
    return (fmt_signed if signed else fmt_plain)(None if value is None else value * 100, decimals)


def _change(value, decimals=1):
    return _pct(value, decimals, signed=True)


def _last(series):
    return series.iloc[-1] if len(series) else np.nan


def _execution(snapshot):
    return execution_label(snapshot.manifest.get("execution_basis", EXECUTION_BASIS))


def _sizing(snapshot):
    return f"{_execution(snapshot)} · {fmt_dollars(snapshot.manifest.get('portfolio_value', PORTFOLIO_VALUE))} sizing"


def _stale(snapshot):
    return snapshot.manifest.get("refresh_error") or get_xsec20_service().is_stale(snapshot)


def _context(snapshot, *extra, label="Strategy A", date=None):
    prefix = "STALE · " if _stale(snapshot) else ""
    return prefix + " · ".join((label, fmt_short_date(date or snapshot.data_cutoff), *extra))


def _primary(label, action, *args):
    return ButtonSpec(label, action, args, style="primary")


def _ticker_buttons(symbol, *, from_why=False):
    first = (_primary("Speeds", "speeds", symbol) if from_why
             else _primary(f"Why {clean_coin(symbol)}", "why", symbol))
    second = ButtonSpec("Chart", "chart", (symbol,)) if from_why else ButtonSpec("Speeds", "speeds", (symbol,))
    return first, second, ButtonSpec("Replay", "replay", (symbol,)), ButtonSpec("Contrib", "attr", (symbol,))


def _coin_table(headers, rows, **options):
    rows = tuple(rows)
    return TableBlock(headers, tuple((clean_coin(s), *cells) for s, *cells in rows),
                      ascii_rows=tuple((ascii_coin(s), *cells) for s, *cells in rows), **options)


async def _notice(update, takeaway, context="", buttons=()):
    await send_report(update, Report(takeaway, context, footer="Strategy A · read-only", buttons=buttons))


async def _list_report(update, report, action, *, expanded=False):
    """Keep a route to every row even when the rich message byte budget runs out."""
    total = sum(len(t.rows) for t in report.tables)
    if not expanded or not total:
        button = ButtonSpec(f"Show all {total}", "all", action)
        if total > 120 and "…and " in ui.render_rich_html(report):
            report = replace(report, buttons=(*report.buttons, button))
        await send_report(update, report, show_all_button=button)
        return
    # Bound both rich bytes and fallback characters and repeat the table headings.
    for table in report.tables:
        for start in range(0, len(table.rows), 90):
            page = replace(table, rows=table.rows[start:start + 90], max_rows=1000,
                           ascii_rows=table.ascii_rows[start:start + 90] if table.ascii_rows else None,
                           highlight_cell=None if start else table.highlight_cell)
            await send_report(update, replace(report, tables=(page,), details=()))


async def _chat_action(update, action):
    chat = getattr(update, "effective_chat", None)
    if chat is not None:
        try:
            await chat.send_action(action)
        except Exception:
            # An unsupported or rejected indicator must never block a report.
            pass


async def _snapshot(update):
    await _chat_action(update, ChatAction.TYPING)
    return await asyncio.to_thread(get_xsec20_service().get_snapshot)


async def _send_figures(update, figures, stem, *, cache_key=None):
    await _chat_action(update, ChatAction.UPLOAD_PHOTO)
    images = await asyncio.to_thread(render_figures_bytes, figures, cache_key=cache_key)
    await _send_images(update, images)


async def _send_images(update, images):
    files = [io.BytesIO(image) for image in images]
    if len(files) == 1:
        await update.message.reply_photo(photo=files[0])
    elif files:
        await update.message.reply_media_group(media=[InputMediaPhoto(media=f) for f in files])


_DEFAULT_SEND_FIGURES = _send_figures


def _chart_cache_key(snapshot, stem):
    m = snapshot.manifest
    return repr((m.get("generated_at"), m.get("data_cutoff"), m.get("config_id"),
                 id(snapshot.ticker_history), id(snapshot.portfolio), stem))


async def _send_cached_figures(update, *, stem, cache_key, build_figures):
    if _send_figures is _DEFAULT_SEND_FIGURES:
        cached = get_cached_figures_bytes(cache_key)
        if cached is not None:
            await _send_images(update, cached)
            return
    figures = build_figures()
    await _send_figures(update, figures if isinstance(figures, list) else [figures], stem, cache_key=cache_key)


async def _charts(update, snapshot, stem, build_figures):
    await _send_cached_figures(update, stem=stem, cache_key=_chart_cache_key(snapshot, stem),
                               build_figures=build_figures)


async def _ticker(update, args, usage):
    if not args:
        await _notice(update, "Choose a ticker", usage)
        return None, None
    snapshot = await _snapshot(update)
    symbol = normalize_symbol(args[0])
    try:
        snapshot.ticker(symbol)
    except KeyError:
        await _notice(update, "No breakout history", symbol[:40])
        return None, None
    return snapshot, symbol


async def signals_command(update, context, *, sort_by, sector=None):
    snapshot = await _snapshot(update)
    period, days = parse_lookback(context.args, default="all")
    count = result_count(context.args)
    latest = snapshot.latest.assign(standalone_sr=_standalone_sharpe(snapshot, days))
    if sector:
        latest = latest.loc[latest.index.isin(get_xsec20_service().sector_symbols(sector))]
    by_sr = sort_by == "sr"
    field = "standalone_sr" if by_sr else "rank"
    signal = latest.ts_forecast if by_sr else latest.xsec_signal
    label = "Breakout Sharpe" if by_sr else "Relative strength"
    if sector:
        label = f"{sector.replace('_', ' ').upper()} · {label}"
    tables = []
    for sign, caption in ((1, "Longs"), (-1, "Shorts")):
        frame = latest[signal * sign > 0].sort_values(field, ascending=not by_sr and sign < 0)
        tables.append(_coin_table(("Coin", "TS", "Rk%", "Tgt%", "SR"), (
            (r.Index, fmt_signed(r.ts_forecast), _pct(r.rank, 0), _change(r.target_weight), _sr(r.standalone_sr))
            for r in frame.head(count).itertuples()), caption=caption))
    await send_report(update, Report(
        f"{label} · top {count} ({period} SR)", _context(snapshot), tables=tuple(tables),
        footer=f"SR standalone ({period}), display-only",
        buttons=(_primary("Portfolio", "portfolio"), ButtonSpec("Conflicts", "conflicts"))))


class _ReportingExchange(BinanceFuturesExchange):
    """Pin one metadata response per TTL, even on offline fallback."""

    @cached_property
    def _metadata(self):
        try:
            info = super()._exchange_info()
            return info if isinstance(info, dict) else {}
        except Exception:
            logging.getLogger(__name__).warning("Exchange rules unavailable. Using unrounded estimates.")
            return {}

    def _exchange_info(self):
        return self._metadata


# Rotate both the adapter and parsed rules to expire old lot sizes.
_RULE_LOCK = Lock()
_ORIGINAL_RULES = BinanceFuturesExchange.get_symbol_rules
_rules = {}
_exchange = None
_expiry = 0.


def _symbol_rules(symbols):
    global _exchange, _expiry
    with _RULE_LOCK:
        if BinanceFuturesExchange.get_symbol_rules is not _ORIGINAL_RULES:
            exchange = BinanceFuturesExchange(cost_config=BacktestCostConfig())
            return [exchange.get_symbol_rules(s) for s in symbols]
        if _exchange is None or monotonic() >= _expiry:
            _exchange = _ReportingExchange(cost_config=BacktestCostConfig())
            _rules.clear()
            ttl = 6 * 3600 if _exchange._metadata.get("symbols") else 60
            _expiry = monotonic() + ttl
        for symbol in symbols:
            if symbol not in _rules:
                _rules[symbol] = _exchange.get_symbol_rules(symbol)
        return [_rules[s] for s in symbols]


async def _rounded_portfolio(snapshot: XSecSnapshot) -> pd.DataFrame:
    frame = snapshot.latest.reset_index()
    base = snapshot.manifest.get("portfolio_value", PORTFOLIO_VALUE)
    rules = await asyncio.to_thread(_symbol_rules, frame.symbol.tolist())
    frame["step_size"] = [r.step_size for r in rules]
    frame["min_notional"] = [r.min_notional for r in rules]
    price = frame.price.where(frame.price > 0)
    decision = get_analytics(snapshot).decision_weights(snapshot.data_cutoff)
    frame["drifted_prior_weight"] = frame.symbol.map(decision.drifted_prior_weight)
    for side, column in (("target", "quantity"), ("held", "held_quantity")):
        weight = frame.target_weight if side == "target" else frame.drifted_prior_weight
        notional = weight * base
        frame[side + "_notional"] = notional
        raw = notional.where(notional.abs() >= 1e-8, 0.) / price
        if side == "target":
            frame["estimated_quantity"] = raw
        frame[column] = [round_quantity(q, step_size=r.step_size, min_qty=r.min_qty)
                         for q, r in zip(raw.to_numpy(), rules)]
    minimum = pd.to_numeric(frame.min_notional, errors="coerce").fillna(0.)
    frame.loc[(frame.quantity * price).abs() < minimum, "quantity"] = 0.
    frame["min_notional"] = minimum
    return frame


def _portfolio_rows(active):
    for side, sign in (("LONG", 1), ("SHORT", -1)):
        frame = active[active.target_weight * sign > 0].sort_values("target_weight", ascending=sign < 0)
        title = f"{side}S {len(frame)} | ${abs(frame.target_notional.sum()) / 1000:.2f}k"
        rows = []
        for row in frame.itertuples(index=False):
            allocation = abs(row.target_notional) / 1000
            rows.append((clean_coin(row.symbol), f"{allocation:.2f}" if allocation < 100 else fmt_qty(allocation),
                         fmt_qty(abs(row.quantity)), fmt_num(row.absolute_forecast, decimals=1),
                         fmt_num(row.rank * 100, False, 0), fmt_num(row.standalone_sr, decimals=1)))
        yield title, rows


def _portfolio_message(active, state, *, stale=False):
    """Preserve fixed spacing for the original single-message Python API."""
    lines = [card_header("Strategy A · STALE" if stale else "Strategy A"),
             "<pre>Coin · $k · Qty | Str · Rk · SR</pre>"]
    for title, rows in _portfolio_rows(active):
        lines.append(f"<b>{esc(title)}</b>")
        for coin, amount, qty, strength, rank, sr in rows:
            row = f"{ui.pad_display(coin, 6)} {amount:>5} {qty:>6} | {strength:>5} {rank:>3} {sr:>4}"
            lines.append(esc(row))
    lines.append("Str −20…20 · Rk percentile · SR standalone Sharpe")
    return "\n".join(lines)


def _unit(args):
    return "usd" if "usd" in map(str.lower, args) else "share"


async def portfolio_command(update, context, *, expanded=False):
    snapshot = await _snapshot(update)
    unit = _unit(context.args)
    period, days = parse_lookback(context.args, default=None)
    latest = await _rounded_portfolio(snapshot)
    w = latest.target_weight
    analytics = get_analytics(snapshot)
    trade_count = analytics.rebalance_summary(latest)["trade_count"]
    usd = unit == "usd"
    tables = []
    for sign, side in ((1, "Longs"), (-1, "Shorts")):
        frame = latest[w * sign > 1e-10].sort_values("target_weight", key=abs, ascending=False)
        tables.append(_coin_table(("Coin", "$k" if usd else "%", "Qty", "Str", "SR"), (
            (r.symbol, fmt_plain(abs(r.target_notional) / 1000, 2) if usd else _pct(abs(r.target_weight), 2),
             fmt_qty(abs(r.quantity)), fmt_signed(r.absolute_forecast), _sr(r.standalone_sr))
            for r in frame.itertuples()), caption=f"{side} ({len(frame)})",
            overflow_summary=f"All {len(frame)} {side.lower()}"))
    gross, net = w.abs().sum(), w.sum()
    totals = (f"{fmt_dollars(gross * analytics.base)} gross · {fmt_dollars(net * analytics.base, signed=True)} net"
              if usd else f"{_pct(gross)}% gross · {_change(net)}% net")
    toggle = "share" if usd else "usd"
    report = Report(
        f"{len(tables[0].rows)} longs, {len(tables[1].rows)} shorts · {totals}",
        _context(snapshot, f"TS {latest.ts_weight.abs().sum():.1%}", f"XS {latest.xs_weight.abs().sum():.1%}"),
        paragraphs=("Missing lot rules · quantities estimated",) if latest.step_size.isna().any() else (),
        tables=tuple(tables), details=(DetailSection("Legend", (
            "Str −20 to +20 breakout forecast. SR is standalone Sharpe, display-only.",)),),
        footer=_sizing(snapshot), buttons=(
            _primary("Show %" if usd else "Show USD", "portfolio", toggle, *([period] if period else [])),
            ButtonSpec(f"Rebalance {trade_count}", "rebalance"), ButtonSpec("Sleeves", "sleeves")))
    await _list_report(update, report, ("portfolio", unit), expanded=expanded)
    if expanded:
        return

    def build_figures():
        figures = [portfolio_figure(latest, unit=unit, manifest=snapshot.manifest)]
        if period:
            figures.append(risk_figure(_window(snapshot.portfolio, days), unit=unit, manifest=snapshot.manifest))
        return figures

    await _charts(update, snapshot, f"portfolio_{unit}_{period}", build_figures)


async def rebalance_command(update, context, *, expanded=False):
    snapshot = await _snapshot(update)
    analytics = get_analytics(snapshot)
    d = analytics.rebalance_summary(await _rounded_portfolio(snapshot))
    trades = d["trades"]
    held, target = trades.held_quantity, trades.quantity
    actions = np.select([held == 0, target == 0, held * target < 0, target.abs() < held.abs()],
                        ["OPEN", "CLOSE", "FLIP", "REDUCE"], default="INCREASE")
    n = len(trades)
    table = _coin_table(("Coin", "Act", "Trade$", "Tgt%"), (
        (r.symbol, action, fmt_signed(r.trade_notional, 0), _change(r.target_weight))
        for r, action in zip(trades.itertuples(), actions)), highlight_cell=(0, 2) if n else None,
        overflow_summary=f"All {n} trades")
    buffer = snapshot.manifest.get("final_buffer_frac", FINAL_BUFFER_FRAC)
    conflicts = analytics.conflicts()["total_conflicts"]
    report = Report(
        f"{n} trades · {fmt_dollars(d['turnover_usd'])} turnover · {d['suppressed_count']} skipped",
        _context(snapshot, f"est. cost {fmt_dollars(d['cost_usd'])} ({fmt_plain(d['cost_bps'], 2)} bps)"),
        paragraphs=("Missing lot rules · trades estimated",) if trades.step_size.isna().any() else (),
        tables=(table,), footer=f"{_execution(snapshot)} · {buffer:.0%} buffer · read-only model trades",
        buttons=(_primary("Account check", "account"), ButtonSpec("Portfolio", "portfolio"),
                 ButtonSpec(f"Conflicts {conflicts}", "conflicts")))
    await _list_report(update, report, ("rebalance",), expanded=expanded)


def _gate(h):
    return "ok" if h["eligible"] else "hist" if h["history_days"] < h["required_days"] else "cost"


def _speed_table(data, caption=None):
    return TableBlock(("Hor", "Fcast", "Dir", "Gate"), tuple(
        (f"{h['horizon']}d", fmt_signed(h["forecast"], 2), h["direction"], _gate(h))
        for h in data["horizons"]), caption=caption)


def _bridge(d, *, replay=False):
    rows = [(name, _change(d[key], 2)) for name, key in (
        ("TS raw", "ts_raw_weight"), ("XS" if replay else "XS relative", "xs_weight"),
        ("Unbuffered", "unbuffered_target_weight"), ("Buffer", "buffer_delta"),
        ("Final target", "target_weight"))]
    if replay:
        rows.extend((("Next-day %", _change(d["execution_return"], 2)),
                     ("Contrib %", _change(d["portfolio_contribution"], 3))))
    else:
        rows.append(("Drifted held", _change(d["drifted_prior_weight"], 2)))
    return TableBlock(("Step", "%"), tuple(rows), highlight_row=4)


def _reason(d):
    lead = d["dominant_sleeve"]
    if d["buffer_suppressed"]:
        return "inside the no-trade band"
    if lead == "Flat":
        return "no net exposure"
    if lead == "Aligned":
        return "TS and XS aligned"
    if d["conflict"]:
        if lead == "XS":
            return "XS outweighs " + ("negative TS" if d["ts_forecast"] < 0 else "positive TS")
        return "TS outweighs opposing XS"
    return f"{lead} drives the target"


async def why_command(update, context):
    snapshot, symbol = await _ticker(update, context.args, "/why ETH [full]")
    if not snapshot:
        return
    d = get_analytics(snapshot).why_ticker(symbol)
    full = "full" in map(str.lower, context.args)
    sizing = (f"FDM {fmt_plain(d['fdm'], 2)} · Universe mean {fmt_signed(d['xs_universe_mean'])} · "
              f"XS percentile {_pct(d['xs_percentile'], 0)} · Band ±{_pct(d['buffer_half_width'], 3)}%")
    cap = " · CAP BINDING" if d["gross_cap_binding"] else ""
    await send_report(update, Report(
        f"{clean_coin(symbol)} {d['side']} {_change(d['target_weight'])}% — {_reason(d)}",
        _context(snapshot, f"{_pct(d['annual_vol'])}% ann. vol{cap}"),
        tables=(_bridge(d), _speed_table(d, sizing)) if full else (_bridge(d),),
        details=() if full else (DetailSection("5 breakout speeds & sizing", (sizing,), _speed_table(d)),),
        footer=_sizing(snapshot), buttons=_ticker_buttons(symbol, from_why=True)))
    await _charts(update, snapshot, f"why_{symbol}", lambda: why_figure(d, manifest=snapshot.manifest))


async def speeds_command(update, context):
    args = context.args
    if args and args[0].lower() in {"performance", "perf"}:
        snapshot = await _snapshot(update)
        period, days = parse_lookback(args[1:], default="all")
        data = await asyncio.to_thread(get_analytics(snapshot).speeds_performance, days)
        speeds = data["horizons"]
        best = max((i for i, h in enumerate(speeds) if _sr(h["standalone_sharpe"]) != ui.DASH_RICH),
                   key=lambda i: speeds[i]["standalone_sharpe"], default=None)
        lead = (f"{speeds[best]['horizon']}d leads at {_sr(speeds[best]['standalone_sharpe'])} Sharpe"
                if best is not None else "No measurable standalone Sharpe")
        table = TableBlock(("Hor", "SR", "DD%", "Turn", "dSR"), tuple(
            (f"{h['horizon']}d", _sr(h["standalone_sharpe"]), _pct(h["max_drawdown"]),
             fmt_plain(h["annual_turnover"]), fmt_signed(h["marginal_sharpe_delta"], 2))
            for h in speeds), highlight_row=best)
        costs = TableBlock(("Hor", "Hold days", "Cost%"), tuple(
            (f"{h['horizon']}d", fmt_plain(h["avg_holding_days"]), _pct(h["cost_drag_ann"], 2))
            for h in speeds))
        await send_report(update, Report(
            f"{lead} · {period} before XS", _context(snapshot), tables=(table,),
            details=(DetailSection("Holding days & annual cost drag", (
                "Turn is annual turnover. dSR measures the change in Sharpe from including that speed.",), costs),),
            footer=f"Directional standalone · {period} · after costs",
            buttons=(_primary("Sleeves", "sleeves", period), ButtonSpec("Eligibility", "elig"))))
        await _charts(update, snapshot, f"speeds_performance_{period}",
                      lambda: speeds_performance_figure(data, manifest=snapshot.manifest))
        return
    snapshot, symbol = await _ticker(update, args, "/speeds ETH [120d] or /speeds perf [1y]")
    if not snapshot:
        return
    period, days = parse_lookback(args[1:], default="120d")
    d = get_analytics(snapshot).speeds_ticker(symbol, lookback_days=days)
    flips = tuple(f"{h['horizon']}d · {h['recent_flip_days']}d ago" for h in d["recent_changes"])
    coin = clean_coin(symbol)
    agreement = (f"{fmt_plain(d['agreement_pct'], 0)}% aligned" if np.isfinite(d["agreement_pct"])
                 else "no active speeds")
    await send_report(update, Report(
        f"{coin} {agreement} · combined {fmt_signed(d['forecast'])} (FDM {fmt_plain(d['fdm'], 2)})",
        _context(snapshot, period), tables=(_speed_table(d),),
        details=(DetailSection("Recent flips · 14d", flips),) if flips else (),
        footer=f"{_execution(snapshot)} · eligible speeds only",
        buttons=(_primary(f"Why {coin}", "why", symbol), ButtonSpec("Elig", "elig", (symbol,)),
                 ButtonSpec("Chart", "chart", (symbol,)), ButtonSpec("Perf", "speeds", ("perf", period)))))
    await _charts(update, snapshot, f"speeds_{symbol}_{period}", lambda: speeds_figure(d, manifest=snapshot.manifest))


async def eligibility_command(update, context):
    if not context.args:
        snapshot = await _snapshot(update)
        d = get_analytics(snapshot).eligibility_universe()
        title = (f"{d['counts'][320]} of {d['universe_size']} pass all 5 speeds · "
                 f"avg FDM {fmt_plain(d['avg_fdm'], 2)}")
        table = TableBlock(("Hor", "Pass", "Cost", "Hist"), tuple(
            (f"{h}d", str(n), str(len(d["cost_gated"][h])), str(len(d["history_gated"][h])))
            for h, n in d["counts"].items()))
        buttons = (_primary("Speed performance", "speeds", "perf"), ButtonSpec("Learn", "learn", ("speeds",)))
    else:
        snapshot, symbol = await _ticker(update, context.args, "/elig ETH")
        if not snapshot:
            return
        d = get_analytics(snapshot).eligibility_ticker(symbol)
        title = f"{clean_coin(symbol)} passes {d['active_count']}/5 speeds · FDM {fmt_plain(d['fdm'], 2)}"
        table = TableBlock(("Hor", "Days", "Cost", "Gate"), tuple(
            (f"{h['horizon']}d", str(h["history_days"]), fmt_plain(h["cost_sr"], 3), _gate(h))
            for h in d["horizons"]))
        buttons = (_primary("Speeds", "speeds", symbol), ButtonSpec("Why", "why", (symbol,)))
    await send_report(update, Report(title, _context(snapshot), tables=(table,),
                                     footer="Full horizon required · quarterly cost cap 0.13 SR", buttons=buttons))


def _replay_date(history):
    target = history.target_weight.dropna()
    direction = np.sign(target).replace(0, np.nan)
    flips = target.index[direction.mul(direction.ffill().shift()).lt(0)]
    if len(flips):
        return str(flips[-1].date())
    change = target.diff().abs().dropna()
    day = change.iloc[::-1].idxmax() if change.gt(0).any() else history.index[max(0, len(history)-3)]
    return str(day.date())


async def replay_command(update, context):
    snapshot, symbol = await _ticker(update, context.args, "/replay ETH YYYY-MM-DD")
    if not snapshot:
        return
    date = context.args[1] if len(context.args) > 1 else _replay_date(snapshot.ticker(symbol))
    try:
        d = get_analytics(snapshot).replay_ticker(symbol, date)
    except ValueError as exc:
        await _notice(update, "Use /replay ETH YYYY-MM-DD", str(exc))
        return
    outcome = f"{_change(d['portfolio_contribution'], 3)}% contribution" if d["settled"] else "pending"
    await send_report(update, Report(
        f"{fmt_short_date(d['date'])}: {clean_coin(symbol)} {d['side']} {_change(d['target_weight'])}% → {outcome}",
        _context(snapshot, f"Next open {fmt_short_date(d['execution_date'], include_year=True)}", date=d["date"]),
        tables=(_bridge(d, replay=True),), details=(DetailSection("5 breakout speeds", table=_speed_table(d)),),
        footer=_sizing(snapshot), buttons=(_primary("Why now", "why", symbol),
            ButtonSpec("Speeds", "speeds", (symbol,)), ButtonSpec("Chart", "chart", (symbol,)),
            ButtonSpec("Contrib", "attr", (symbol,)))))
    await _charts(update, snapshot, f"replay_{symbol}_{date}", lambda: replay_figure(d, manifest=snapshot.manifest))


async def ticker_chart_command(update, context):
    period, days = parse_lookback(context.args, default="all")
    args = [arg for arg in context.args if arg.lower() != "legacy" and not lookback_token(arg)]
    snapshot, symbol = await _ticker(update, args, "/bc ETH [lookback] or /mc ETH [lookback]")
    if not snapshot:
        return
    analytics = get_analytics(snapshot)
    d = analytics.ticker_summary(symbol, days)
    if d is None:
        await _notice(update, "No prices in this window.")
        return
    target, sr = d["target_weight"], _sr(d["standalone_sr"])
    table = TableBlock(("Metric", "Value"), (
        ("Target %", _change(target, 2)), ("TS forecast", fmt_signed(d["forecast"], 2)),
        ("XS pct", _pct(d["rank"])), ("Standalone SR", sr), ("Contrib %", _change(d["contribution"], 3))))
    await send_report(update, Report(
        f"{clean_coin(symbol)} {_side(target)} {_change(target)}% · {sr} standalone SR ({period})",
        _context(snapshot), tables=(table,), footer=f"{_execution(snapshot)} · SR display-only",
        buttons=_ticker_buttons(symbol)))
    await _charts(update, snapshot, f"ticker_{symbol}_{period}", lambda: ticker_figures(
        _window(snapshot.ticker(symbol), days), symbol, manifest=snapshot.manifest,
        horizons=analytics.speeds_ticker(symbol, lookback_days=days)["history_df"]))


def _attribution_table(d, mode, period, symbol, count, base):
    strategy = d["strategy"]
    net = f"{period} net {_change(strategy['Netted Total'], 2)}%"
    if mode == "strategy":
        labels = {"Costs & Slippage": "Costs", "Isolated Pairs (separate)": "Pairs*", "Netted Total": "Netted"}
        title = (f"{net} · TS {_change(strategy['TS gross'], 2)} · XS {_change(strategy['XS gross'], 2)}"
                 f" · costs {_change(strategy['Costs & Slippage'], 2)}")
        return title, TableBlock(("Source", "P&L%", "$k"), tuple(
            (labels.get(name, name), _change(value, 2), fmt_signed(value * base / 1000, 2))
            for name, value in strategy.items()), highlight_row=strategy.index.get_loc("Netted Total"))
    sector = mode == "sector"
    frame = d["sectors"] if sector else d["tickers"]
    values = frame.portfolio_contribution
    if symbol:
        row = frame.loc[symbol]
        title = (f"{clean_coin(symbol)} {period} contribution {_change(row.portfolio_contribution, 3)}% "
                 f"({_sr(row.standalone_sr)} standalone SR)")
        frame = frame.loc[[symbol]]
    else:
        best, worst = values.idxmax(), values.idxmin()
        high, low = _change(values[best], 2), _change(values[worst], 2)
        if mode == "drawdown":
            title = (f"{'Active' if d['current'] else 'Max'} drawdown {fmt_plain(d['drawdown_pct'])}% · "
                     f"{fmt_short_date(d['peak_date'])} to {fmt_short_date(d['trough_date'])}")
        elif sector:
            title = f"{period} best sector {best} ({high}) · worst {worst} ({low})"
        else:
            title = f"{net} · {clean_coin(best)} leads ({high}), {clean_coin(worst)} lags ({low})"
        frame = frame.loc[values.abs().nlargest(count).index]
    if sector:
        return title, TableBlock(("Sector", "P&L%", "Risk%", "Avg%"), tuple(
            (r.Index, _change(r.portfolio_contribution, 2), fmt_plain(r.risk_contribution_pct),
             _pct(r.avg_abs_weight)) for r in frame.itertuples()))
    return title, _coin_table(("Coin", "P&L%", "Risk%", "Cost", "SR"), (
        (r.Index, _change(r.portfolio_contribution, 2), fmt_plain(r.risk_contribution_pct),
         _pct(r.cost_drag, 3), _sr(r.standalone_sr)) for r in frame.itertuples()))


async def attribution_command(update, context):
    args = context.args
    period, days = parse_lookback(args, default="30d")
    count = result_count(args)
    mode = next((v.lower() for v in args if not lookback_token(v) and not v.isdigit()), "summary")
    symbol = None
    if mode not in {"summary", "ticker", "sector", "strategy", "drawdown"}:
        symbol, mode = normalize_symbol(mode), "single_ticker"
    snapshot = await _snapshot(update)
    analytics = get_analytics(snapshot)
    try:
        d = await asyncio.to_thread(analytics.attribution, mode=mode, target=symbol, days=days)
    except ValueError:
        await _notice(update, "No observations for this ticker", f"Try /attr ETH {period}")
        return
    active = mode if mode in {"sector", "strategy", "drawdown"} else "ticker"
    buttons = tuple(ButtonSpec(label, "attr", (key, period), "primary" if key == active else None)
                    for key, label in (("ticker", "Tickers"), ("sector", "Sectors"),
                                       ("strategy", "Strategy"), ("drawdown", "Drawdown")))
    if not d["observations"] or d["tickers"].empty:
        await _notice(update, "No settled contributions in this interval", _context(snapshot, period), buttons)
        return
    title, table = _attribution_table(d, mode, period, symbol, count, analytics.base)
    note = " · *Pairs separate" if mode == "strategy" else " · Cost in %" if mode != "sector" else ""
    await send_report(update, Report(title, _context(snapshot, f"{d['observations']} settled returns"),
                                     tables=(table,), footer=f"{_execution(snapshot)} · daily sums{note}",
                                     buttons=buttons))
    await _charts(update, snapshot, f"attr_{mode}_{symbol}_{period}",
                  lambda: attribution_figure(d, manifest=snapshot.manifest))


async def conflicts_command(update, context, *, expanded=False):
    snapshot = await _snapshot(update)
    d = get_analytics(snapshot).conflicts(limit=len(snapshot.latest))
    n, frame = d["total_conflicts"], d["top"]
    count = min(result_count(context.args, 12), 12)
    table = _coin_table(("Coin", "TS", "XS%", "Tgt%"), (
        (r.symbol, fmt_signed(r.ts_forecast), _change(r.xs_weight, 2), _change(r.target_weight, 2))
        for r in frame.itertuples()), max_rows=count, overflow_summary=f"All {n} conflicts",
        highlight_cell=(0, 3) if n else None)
    buttons = (ButtonSpec("Sleeves", "sleeves"), ButtonSpec("Portfolio", "portfolio"))
    if n:
        first = frame.symbol.iloc[0]
        buttons = (_primary(f"Why {clean_coin(first)}", "why", first), *buttons)
    report = Report(f"{n} sleeve conflicts · {d['ts_neg_target_pos']} negative trends held long",
                    _context(snapshot), tables=(table,), footer=_sizing(snapshot), buttons=buttons)
    await _list_report(update, report, ("conflicts",), expanded=expanded)
    if not expanded:
        await _charts(update, snapshot, f"conflicts_{count}",
                      lambda: conflicts_figure(dict(d, top=frame.head(count)), manifest=snapshot.manifest))


def _classification(current):
    return current["classification"].replace(" / ", ", ").capitalize()


async def regime_command(update, context):
    snapshot = await _snapshot(update)
    period, days = parse_lookback(context.args, default="90d")
    d = await asyncio.to_thread(get_analytics(snapshot).regime, days=days)
    c = d["current"]
    now = TableBlock(("Metric", "Now", "Pct"), tuple(
        (label, fmt(value), fmt_plain(c[key + "_percentile"], 0))
        for label, key, value, fmt in (
            ("Direction", "direction", c["direction"], fmt_signed),
            ("Breadth%", "breadth", c["breadth"], fmt_plain),
            ("Dispersion", "dispersion", c["dispersion"], fmt_plain),
            ("Corr 30d", "correlation", c["correlation"], lambda v: fmt_plain(v, 2)),
            ("Vol%", "volatility", c["volatility"], _pct))), caption="Conditions now")

    def bucket(name):
        return (name.replace("Direction", "Dir").replace("-5 to +5", "-5..5").replace("dispersion", "disp")
                .replace("correlation", "corr").replace("volatility", "vol"))

    history = TableBlock(("Regime", "n", "TS", "XS", "Net"), tuple(
        (bucket(r.bucket), str(r.n), _sr(r.ts_sharpe), _sr(r.xs_sharpe), _sr(r.net_sharpe))
        for r in d["bucket_performance"].itertuples()), caption="Historical Sharpe by prior regime (full history)")
    await send_report(update, Report(
        _classification(c), _context(snapshot, "never changes weights", label="Observational only"),
        tables=(now, history), footer=f"{_execution(snapshot)} · {period} chart · net after costs",
        buttons=(_primary("Risk", "risk", period), ButtonSpec("Sleeves", "sleeves", (period,)))))
    await _charts(update, snapshot, f"regime_{period}", lambda: regime_figure(d, manifest=snapshot.manifest))


def _risk_table(d, caption):
    shares = d["top_risk_contributors"].risk_contribution_pct
    return _coin_table(("Coin", "Risk%"), ((name, fmt_plain(value)) for name, value in shares.head(8).items()),
                       caption=caption)


def _vol_effect(benefit):
    if not np.isfinite(benefit):
        return "vol cut unavailable"
    verb = "cuts" if benefit >= 0 else "raises"
    return f"{verb} vol by {fmt_plain(abs(benefit), 0)}%"


async def diversification_command(update, context):
    snapshot = await _snapshot(update)
    period, days = parse_lookback(context.args, default="1y")
    d = get_analytics(snapshot).diversification(days=days)
    benefit, bets = d["diversification_benefit_pct"], fmt_plain(d["n_eff_risk"])
    effect = f"Combining TS and XS {_vol_effect(benefit)}" if np.isfinite(benefit) else "Vol cut unavailable"
    stats = TableBlock(("Metric", "Value"), (
        ("TS vol %", _pct(d["ts_vol"])), ("XS vol %", _pct(d["xs_vol"])),
        ("Netted vol %", _pct(d["net_vol"])), ("Vol cut %", fmt_plain(benefit)),
        ("60d TS/XS corr", fmt_plain(_last(get_analytics(snapshot).sleeves_diagnostics()["rolling_corr_60d"]), 2)),
        ("Weight / Risk bets", f"{fmt_plain(d['n_eff'])} / {bets}")), caption=f"Volatility & correlation · {period}")
    sectors = TableBlock(("Sector", "Risk%"), tuple(
        (name, fmt_plain(value)) for name, value in d["sector_risk_shares"].sort_values(ascending=False).items()))
    await send_report(update, Report(
        f"{effect} · {bets} risk bets", _context(snapshot),
        tables=(stats, _risk_table(d, "Top coin risk shares (%)")),
        details=(DetailSection("Sector risk shares", table=sectors),),
        footer=f"{_execution(snapshot)} · annualized vol · net after costs",
        buttons=(_primary("Risk", "risk", period), ButtonSpec("Sleeves", "sleeves", (period,)))))
    await _charts(update, snapshot, f"div_{period}", lambda: diversification_figure(d, manifest=snapshot.manifest))


async def risk_command(update, context, *, symbol=None):
    snapshot = await _snapshot(update)
    unit = _unit(context.args)
    period, days = parse_lookback(context.args, default="1y")
    analytics = get_analytics(snapshot)
    d = analytics.risk_diagnostics(days)
    paragraphs = ()
    if symbol:
        symbol = normalize_symbol(symbol)
        if symbol not in snapshot.latest.index:
            await _notice(update, "No current target for this ticker.")
            return
        coin = analytics.why_ticker(symbol)
        shares = analytics.attribution(days=days)["tickers"].risk_contribution_pct
        paragraphs = (f"{clean_coin(symbol)} · {_change(coin['target_weight'])}% target · "
                      f"{fmt_plain(shares.get(symbol))}% realized risk share ({period})",)
    sectors = TableBlock(("Sector", "Gross", "Net"), tuple(
        (r.Index, _pct(r.gross), _change(r.net))
        for r in d["sector_concentration"].sort_values("gross", ascending=False).itertuples()),
        caption="Sector exposure now (%)")
    await send_report(update, Report(
        f"{_pct(d['ex_ante_vol'])}% forecast vol vs {_pct(d['realized_vol_60d'])}% realized · "
        f"{fmt_plain(d['btc_beta_60d'], 2)} BTC beta", _context(snapshot, "60d realized"), paragraphs,
        tables=(sectors, _risk_table(d, f"Top risk shares · {period} (%)")),
        footer=(f"Long {_pct(d['long'])}% · Short {_pct(abs(d['short']))}% · "
                f"Gross {_pct(d['gross'])}% · Net {_change(d['net'])}%"),
        buttons=(_primary("Div", "diversification", period), ButtonSpec("Portfolio", "portfolio", (unit,)))))
    await _charts(update, snapshot, f"risk_{unit}_{period}",
                  lambda: risk_figure(d["portfolio"], unit=unit, manifest=snapshot.manifest))


def _performance_args(args: Iterable[str]) -> tuple[str, int | None, str | None]:
    period, days = parse_lookback(args, default="1y")
    asset = None
    for raw in args:
        value = str(raw).lower()
        if lookback_token(value) is None and value not in {"legacy"}:
            asset = normalize_symbol(value)
    return str(period), days, asset


_HISTORY = ("Book", "Ret%", "SR", "DD%", "Vol%")


def _history_row(name, stats):
    ret = stats["cumulative_return"]
    return (name, _pct(ret, 0 if abs(ret) >= 1 else 1), _sr(stats["sharpe"]),
            _pct(stats["max_drawdown"]), _pct(stats["annual_volatility"]))


async def performance_command(update, context):
    snapshot = await _snapshot(update)
    period, days, asset = _performance_args(context.args)
    returns = _window(get_analytics(snapshot)._net.dropna(), days)
    if returns.empty:
        await _notice(update, "No settled returns yet.")
        return
    benchmark, paragraphs = None, ()
    if asset:
        if not asset.isalnum() or len(asset) > 40:
            await _notice(update, "Use /performance 1y ETH")
            return
        try:
            benchmark = await asyncio.to_thread(get_xsec20_service().benchmark_returns, asset,
                                                start=returns.index.min(), end=returns.index.max(),
                                                portfolio_dates=returns.index)
            aligned, comparison = compare_returns(returns, benchmark)
        except (KeyError, ValueError, OSError):
            await _notice(update, "Benchmark unavailable for this period.")
            return
        returns, benchmark = aligned.portfolio, aligned.benchmark
        excess = comparison["excess_cumulative_return"]
        title = f"{'Beat' if excess >= 0 else 'Trailed'} {clean_coin(asset)} by {_change(excess)}% over {period}"
        paragraphs = (f"{fmt_short_date(comparison['start'], include_year=True)} to "
                      f"{fmt_short_date(comparison['end'], include_year=True)} · "
                      f"corr {fmt_plain(comparison['correlation'], 2)} · beta {fmt_plain(comparison['beta'], 2)}",)
    stats = annual_metrics(returns)
    rows = [_history_row("Model", stats)]
    if asset:
        rows.append(_history_row(asset, comparison["benchmark"]))
    else:
        title = (f"{period} net {_change(stats['cumulative_return'])}% · {_sr(stats['sharpe'])} Sharpe · "
                 f"{_pct(stats['max_drawdown'])}% max DD")
    await send_report(update, Report(
        title, _context(snapshot), paragraphs, tables=(_coin_table(_HISTORY, rows, highlight_row=0),),
        footer=f"{_execution(snapshot)} aligned · after costs",
        buttons=(_primary("Sleeves", "sleeves", period), ButtonSpec(f"Attr {period}", "attr", (period,)),
                 ButtonSpec(f"Risk {period}", "risk", (period,)), ButtonSpec("Forward", "forward"))))
    await _charts(update, snapshot, f"performance_{asset}_{period}", lambda: performance_figures(
        returns, manifest=snapshot.manifest, benchmark_returns=benchmark,
        benchmark_name=clean_coin(asset) if asset else None))


async def changes_command(update, context):
    snapshot = await _snapshot(update)
    dates = snapshot.portfolio.index
    if len(dates) < 2:
        await _notice(update, "No earlier snapshot available.")
        return
    period, days = parse_lookback(context.args, default="1d")
    count = result_count(context.args)
    frame = get_analytics(snapshot).changes_decomposed(days or (dates[-1]-dates[0]).days, limit=count)
    if frame.empty:
        await _notice(update, "No target changes available.")
        return
    first = frame.iloc[0]
    coin = clean_coin(first.name)
    table = _coin_table(("Coin", "dTgt%", "dFct", "Why"), (
        (r.Index, _change(r.target_change, 2), fmt_signed(r.forecast_change),
         {"Rel Strength": "XS", "Volatility": "Vol"}.get(r.driver, r.driver))
        for r in frame.itertuples()), highlight_cell=(0, 1))
    await send_report(update, Report(
        f"Largest {period} move: {coin} {_change(first.target_change, 2)}% ({first.driver})",
        _context(snapshot), tables=(table,), footer=f"{_execution(snapshot)} · estimated drivers",
        buttons=(_primary(f"Why {coin}", "why", first.name), ButtonSpec("Rebalance", "rebalance"))))
    await _charts(update, snapshot, f"changes_{count}_{period}",
                  lambda: changes_figure(frame.reset_index(), manifest=snapshot.manifest))


async def distribution_command(update, context):
    snapshot = await _snapshot(update)
    period, days = parse_lookback(context.args, default="180d")
    forecasts = _window(get_analytics(snapshot)._wide("ts_forecast"), days)
    current = forecasts.iloc[-1].dropna()
    if current.empty:
        await _notice(update, "No current breakout forecasts.")
        return
    breadth, avg = _pct(current.gt(0).mean(), 0), fmt_signed(current.mean(), 2)
    table = TableBlock(("Stat", "Value"), (
        ("Universe", str(len(current))), ("Average", avg), ("P25", fmt_signed(current.quantile(.25), 2)),
        ("P75", fmt_signed(current.quantile(.75), 2)), ("Positive %", breadth)))
    await send_report(update, Report(
        f"Universe {avg} average · {breadth}% positive", _context(snapshot), tables=(table,),
        footer=f"{_execution(snapshot)} · {period} forecast history", buttons=(_primary("Regime", "regime"),)))
    await _charts(update, snapshot, f"distribution_{period}",
                  lambda: signal_distribution_figure(forecasts, period_label=period, manifest=snapshot.manifest))


async def sleeves_command(update, context):
    snapshot = await _snapshot(update)
    period, days = parse_lookback(context.args, default="all")
    analytics = get_analytics(snapshot)
    d = analytics.sleeves_diagnostics(days)
    books = d["sleeves"]
    leaders = [k for k in ("TS", "XS") if _sr(books[k]["sharpe"]) != ui.DASH_RICH]
    if leaders:
        best = max(leaders, key=lambda k: books[k]["sharpe"])
        lead = f"{best} leads at {_sr(books[best]['sharpe'])} Sharpe"
    else:
        lead = "No measurable sleeve Sharpe"
    benefit = d["diversification_benefit_pct"]
    effect = f"combining {_vol_effect(benefit)}" if np.isfinite(benefit) else "vol cut unavailable"
    history, exposure, periods = [], [], []
    # The fixed windows must remain independent of the requested history window.
    daily = analytics._sleeves
    for key, label in (("TS", "TS"), ("XS", "XS"), ("Netted Total", "Netted"), ("Isolated Pairs", "Pairs")):
        stats = books[key]
        history.append(_history_row(label, stats))
        if key == "Isolated Pairs" and (snapshot.isolated_pairs is None or snapshot.isolated_pairs.empty):
            exposure.append((label, *(ui.DASH_RICH,) * 4))
        else:
            exposure.append((label, _pct(stats["long"]), _pct(abs(stats["short"])),
                             _pct(stats["gross"]), _change(stats["net"])))
        periods.append((label, *(_pct((1 + _window(daily[key], n)).prod(min_count=1) - 1)
                                  for n in (30, 90, 365))))
    corr = _last(analytics.sleeves_diagnostics()["rolling_corr_60d"])
    await send_report(update, Report(
        f"{lead} · {effect}", _context(snapshot, period), tables=(
            TableBlock(_HISTORY, tuple(history), highlight_row=2,
                       caption=f"History · {period} (TS/XS before costs, Netted after costs)"),
            TableBlock(("Book", "Long", "Short", "Gross", "Net"), tuple(exposure),
                       caption="Exposure now (%)", highlight_row=2)),
        details=(DetailSection("30d / 90d / 1y returns & 60d corr", (f"60d TS/XS corr {fmt_plain(corr, 2)}",),
                               TableBlock(("Book", "30d%", "90d%", "1y%"), tuple(periods))),),
        footer=f"{_execution(snapshot)} · Pairs separate",
        buttons=(_primary("Portfolio", "portfolio"), ButtonSpec("Risk", "risk", (period,)),
                 ButtonSpec("Div", "diversification", (period,)), ButtonSpec("Pairs", "pairs"))))
    await _charts(update, snapshot, f"sleeves_{period}", lambda: sleeves_figure(d, manifest=snapshot.manifest))


def _gross_pair_history(snapshot, data):
    """The current ledger is net of costs. Use the two lagged legs for gross history."""
    ledger = snapshot.isolated_pairs
    if not {"alt_return", "btc_return"} <= set(ledger):
        # Older snapshots already reconstruct gross returns from execution prices.
        return data
    ledger = ledger.sort_values("timestamp")
    held = ledger.groupby("pair")[["alt_weight", "btc_weight"]].shift()
    gross = held.alt_weight * ledger.alt_return + held.btc_weight * ledger.btc_return
    returns = ledger.assign(gross=gross).pivot(index="timestamp", columns="pair", values="gross")
    returns = returns.where(get_analytics(snapshot)._net.notna(), axis=0)
    pairs = data["pairs"].copy()
    stats = {name: annual_metrics(series) for name, series in returns.items()}
    for field in ("cumulative_return", "max_drawdown", "sharpe"):
        column = "standalone_sr" if field == "sharpe" else field
        pairs[column] = pairs.pair.map({name: row[field] for name, row in stats.items()})
    return dict(data, pairs=pairs, returns=returns, equity=(1 + returns).cumprod())


async def pairs_command(update, context):
    snapshot = await _snapshot(update)
    d = get_analytics(snapshot).pairs_diagnostics()
    if d["pairs"].empty:
        await _notice(update, "No isolated pairs in this snapshot.")
        return
    d = _gross_pair_history(snapshot, d)
    pairs = d["pairs"].sort_values("concentration_share", ascending=False, kind="stable")
    top = pairs.iloc[0]
    positions = TableBlock(("Pair", "Alt%", "BTC%", "Share", "Fct"), tuple(
        (r.pair, _change(r.alt_weight), _change(r.btc_weight), _pct(r.concentration_share), fmt_signed(r.forecast))
        for r in pairs.itertuples()), caption="Positions now (%)", highlight_row=0)
    history = TableBlock(("Pair", "Ret%", "DD%", "SR", "Hdg%"), tuple(
        (r.pair, _pct(r.cumulative_return), _pct(r.max_drawdown), _sr(r.standalone_sr),
         fmt_plain(r.hedge_effectiveness_pct)) for r in pairs.itertuples()), caption="History · before costs")
    await send_report(update, Report(
        f"{len(pairs)} isolated BTC crosses · {top.pair} is {_pct(top.concentration_share)}% of book",
        _context(snapshot, label="Strategy 28 · separate from primary portfolio", date=top.timestamp),
        tables=(positions, history), details=(DetailSection("BTC hedge & concentration", (
            f"Net BTC total {_change(top.net_btc_weight)}% · {fmt_dollars(top.net_btc_notional, signed=True)}",
            "Hindsight-selected pairs carry high ZEC concentration risk.")),),
        footer=f"{_execution(snapshot)} · isolated book",
        buttons=(_primary("Sleeves", "sleeves"), ButtonSpec("Learn pairs", "learn", ("pairs",)))))
    await _charts(update, snapshot, "pairs_gross", lambda: pairs_figure(d, manifest=snapshot.manifest))


def _samples(d, *, aggregate=False):
    periods = d["research_periods"]
    labels = {"design": "Design 22-24", "confirmation_2025": "OOS 2025", "holdout_2026": "OOS 2026"}
    if d["forward"]["observations"]:
        labels["forward"] = "Forward"
    if aggregate:
        labels["full_research"] = "Full 22+"
    rows = tuple((label, str(periods[k]["observations"]), _sr(periods[k]["net_sharpe"]),
                  _pct(periods[k]["max_drawdown"])) for k, label in labels.items())
    return TableBlock(("Period", "Days", "SR", "DD%"), rows,
                      caption="Disjoint samples (after costs)" if aggregate else None)


async def model_command(update, context):
    snapshot = await _snapshot(update)
    m = snapshot.manifest
    d = get_analytics(snapshot).forward_summary()
    full = _sr(d["research_periods"]["full_research"]["net_sharpe"])
    parameters = DetailSection("Parameters & config ID", (
        f"{m.get('model', MODEL)} · {m.get('config_id', CONFIG_ID)}", _sizing(snapshot),
        f"{m.get('taker_share', 1):.0%} taker · {m.get('slippage_bps', SLIPPAGE_BPS):g} bps slippage",
        "Ticker SR is display-only. Isolated pairs stay separate."))
    prefix = "STALE · " if _stale(snapshot) else ""
    await send_report(update, Report(
        f"Strategy A · {m.get('target_vol', TARGET_VOL):.0%} vol target · "
        f"{m.get('gross_cap', GROSS_CAP):g}x cap · {full} full Sharpe",
        f"{prefix}TS 20-320d breakouts + XS demeaned · {m.get('final_buffer_frac', FINAL_BUFFER_FRAC):.0%} buffer",
        tables=(_samples(d, aggregate=True),), details=(parameters,),
        footer=f"{_execution(snapshot)} · Full 22+ aggregates all samples",
        buttons=(_primary("Forward", "forward"), ButtonSpec("Learn", "learn"))))


async def forward_command(update, context):
    snapshot = await _snapshot(update)
    analytics = get_analytics(snapshot)
    d = analytics.forward_summary()
    f, frozen = d["forward"], d["config_frozen_at"]
    n = f["observations"]
    title = (f"Forward {_change(f['cumulative_return'], 2)}% over {n}d · {_sr(f['net_sharpe'])} Sharpe"
             if n else f"Frozen {fmt_short_date(frozen)} · awaiting first settled forward day")
    await send_report(update, Report(
        title, _context(snapshot), tables=(_samples(d),),
        footer=f"Config {snapshot.manifest.get('config_id', CONFIG_ID)} · frozen {frozen} · after costs",
        buttons=(_primary("Model", "model"), ButtonSpec("Perf 1y", "perf", ("1y",)))))
    forward = d["equity"]["forward"].dropna()
    if len(forward) >= 2:
        realized = analytics._net.reindex(forward.index)
        prior = analytics._net.loc["2022":frozen].dropna()
        rate = prior.mean() if len(prior) else 0.
        label = "Pre-freeze mean" if len(prior) else "Flat reference"
        await _charts(update, snapshot, f"forward_{frozen}", lambda: performance_figures(
            realized, benchmark_returns=pd.Series(rate, index=forward.index),
            benchmark_name=label, manifest=snapshot.manifest)[0])


async def today_command(update, context):
    snapshot = await _snapshot(update)
    analytics = get_analytics(snapshot)
    d = await asyncio.to_thread(analytics.today_briefing)
    status = "STALE · " if d["stale"] or d["refresh_error"] else "" if d["settled"] else "PENDING · "
    reb, forward, exposure = d["rebalance"], d["forward"], d["exposure"]
    conflicts = analytics.conflicts(3)["total_conflicts"]
    net = exposure["net"]
    direction = _side(net).lower()

    def leader(table):
        return clean_coin(table.index[0]) if len(table) else ui.DASH_RICH

    rows = [("Gross / Net %", f"{_pct(exposure['gross'])} / {_change(net)}"),
            ("TS / XS gross %", f"{_pct(d['ts']['gross'])} / {_pct(d['xs']['gross'])}"),
            ("Rebalance", f"{reb['trade_count']} · {fmt_dollars(reb['turnover_usd'])}"),
            ("7d best / worst", f"{leader(d['contributors'])} / {leader(d['detractors'])}")]
    if forward["observations"]:
        rows.append(("Forward", f"{_change(forward['cumulative_return'], 2)}% / {forward['observations']}d"))
    await send_report(update, Report(
        f"{status}Net {direction} {_pct(abs(net))}% · {conflicts} conflicts · {fmt_dollars(reb['cost_usd'])} est. trade",
        f"Strategy A · {fmt_short_date(d['data_cutoff'])} · {_classification(d['regime'])}",
        tables=(TableBlock(("Metric", "Now"), tuple(rows)),), footer=_sizing(snapshot),
        buttons=(_primary(f"Rebalance {reb['trade_count']}", "rebalance"),
                 ButtonSpec(f"Conflicts {conflicts}", "conflicts"), ButtonSpec("Portfolio", "portfolio"),
                 ButtonSpec("Perf 1y", "perf", ("1y",)))))


_LESSONS = {
    "overview": ("Two signals combine into one buffered target",
                 "TS follows a coin’s trend. XS compares it with peers. The buffer limits trading."),
    "ts": ("TS follows each coin’s own trend",
           "Each speed compares price with its recent high and low. Positive forecasts favor longs."),
    "xs": ("XS can favor a falling coin when peers fall faster",
           "Subtract the universe average from the trend forecast. Relative strength can reverse the trend position."),
    "pairs": ("A BTC hedge offsets part of an altcoin’s exposure",
              "Multiply the alt weight by the volatility ratio and reverse the sign. Pairs stay separate."),
    "buffering": ("The buffer skips small trades",
                  "Hold the drifted weight inside the band. Outside it, trade only to the nearest edge."),
    "fdm": ("FDM rescales the average of eligible speeds",
            "The forecast diversification multiplier offsets dilution when combining 20–320 day breakouts."),
    "vol": ("Higher volatility reduces position size",
            "For equal signals, more volatile coins get smaller weights. The gross cap limits total exposure."),
    "regime": ("Market conditions describe the signals without changing weights",
               "Direction is the average trend. Breadth counts positive forecasts. Dispersion measures their spread."),
}


async def learn_command(update, context):
    topic = context.args[0].lower() if context.args else "overview"
    topic = {"buffer": "buffering", "speeds": "fdm"}.get(topic, topic)
    buttons = tuple(ButtonSpec(label, "learn", (key,), "primary" if topic == key else None)
                    for label, key in (("TS", "ts"), ("XS", "xs"), ("Buffer", "buffering"), ("Speeds", "fdm")))
    if topic not in _LESSONS:
        await _notice(update, "Choose a topic", "/learn ts, xs, pairs, buffering, fdm, vol or regime", buttons)
        return
    snapshot = await _snapshot(update)
    a = get_analytics(snapshot)
    title, text = _LESSONS[topic]
    if topic == "pairs":
        pairs = a.pairs_diagnostics()["pairs"]
        example = "No isolated pairs in this snapshot."
        if not pairs.empty:
            r = pairs.nlargest(1, "concentration_share").iloc[0]
            example = f"{r.pair} · Alt {r.alt_weight:+.2%} × −{r.vol_ratio:.2f} → BTC {r.btc_weight:+.2%}"
    elif topic == "regime":
        r = a.regime()["current"]
        example = f"{r['classification']}\nMean {fmt_signed(r['direction'])} · Breadth {fmt_plain(r['breadth'])}%"
    else:
        latest = a.latest
        symbol = latest.target_weight.abs().fillna(0).idxmax()
        if topic == "xs":
            conflicts = a.conflicts(limit=1)["top"]
            if len(conflicts):
                symbol = conflicts.symbol.iloc[0]
        if topic in {"buffering", "fdm"}:
            panel = a._diagnostics.xs(snapshot.ticker_history.index[-1][0])
            if topic == "fdm":
                symbol = panel.filter(regex=r"^el_\d+$").sum(axis=1).idxmax()
            else:
                effect = (panel.unbuffered_target - latest.target_weight).abs().fillna(0)
                held = (latest.target_weight - latest.held_weight).abs() <= 1e-10
                symbol = effect.where(held, 0).idxmax() if effect[held].gt(1e-8).any() else effect.idxmax()
        d = a.why_ticker(symbol)
        examples = {
            "ts": f"Forecast {fmt_signed(d['ts_forecast'], 2)} → TS weight {d['ts_weight']:+.2%}",
            "xs": f"TS {fmt_signed(d['ts_forecast'], 2)} · Mean {fmt_signed(d['xs_universe_mean'], 2)}\n"
                  f"XS {d['xs_weight']:+.2%} · Target {d['target_weight']:+.2%}",
            "buffering": f"Held {d['drifted_prior_weight']:+.2%} · Raw {d['unbuffered_target_weight']:+.2%}\n"
                         f"Target {d['target_weight']:+.2%} · Band ±{d['buffer_half_width']:.2%}",
            "fdm": f"{d['eligible_horizons_count']}/5 speeds · FDM {fmt_plain(d['fdm'], 2)}\nCombined {fmt_signed(d['ts_forecast'], 2)}",
            "vol": f"Annual vol {_pct(d['annual_vol'])}% · Target {d['target_weight']:+.2%}",
        }
        example = f"{d['coin']} · " + examples.get(topic, f"TS {_change(d['ts_weight'])}% · XS {_change(d['xs_weight'])}% → {_change(d['target_weight'])}%")
    await send_report(update, Report(title, _context(snapshot, label="Snapshot example"),
                                     paragraphs=(text, example), footer=_sizing(snapshot), buttons=buttons))


async def account_momentum_command(update, context):
    if not _is_authorized(update, sensitive_account=True):
        await _notice(update, "Unauthorized.")
        return
    snapshot = await _snapshot(update)
    analytics = get_analytics(snapshot)
    try:
        positions = await asyncio.to_thread(positions_api.get_futures_positions)
        # Net both hedge-mode legs before comparing against one model target.
        totals = {}
        for p in positions:
            side = p["positionSide"]
            amount = float(p["notional"])
            if side in {"LONG", "SHORT"}:
                amount = abs(amount) * (1 if side == "LONG" else -1)
            totals[p["symbol"]] = totals.get(p["symbol"], 0.) + amount
    except Exception:
        await _notice(update, "Binance positions unavailable", "Check credentials, read access and connectivity.")
        return
    supported, unsupported = [], []
    against = 0
    for symbol, amount in totals.items():
        if not amount:
            continue
        actual = amount / analytics.base
        if symbol not in analytics.latest.index:
            unsupported.append(f"{clean_coin(symbol)} {_change(actual)}%")
            continue
        row = analytics.latest.loc[symbol]
        target = row.target_weight
        against += _side(actual) != _side(target)
        supported.append((symbol, actual, target, target - actual))
    supported.sort(key=lambda item: abs(item[3]), reverse=True)
    n = len(supported)
    tables, details = (), []
    if n:
        title = (f"{against} of {n} positions against the model" if against
                 else f"All {n} positions aligned with the model")
        tables = (_coin_table(("%", "Acct", "Model", "Trade"), (
            (s, _change(acct), _change(model), _change(trade)) for s, acct, model, trade in supported),
            highlight_cell=(0, 3)),)
        signals = tuple(f"{clean_coin(s)}: TS {str(analytics.latest.at[s, 'trend_side']).lower()}, "
                        f"XS {_side(analytics.latest.at[s, 'xs_weight']).lower()}" for s, *_ in supported)
        details.append(DetailSection("TS / XS signals", signals))
    elif unsupported:
        title = "No open positions covered by the model"
    else:
        title = "No open Binance futures positions"
    if unsupported:
        details.append(DetailSection("Unsupported positions", tuple(unsupported)))
    await send_report(update, Report(
        title, _context(snapshot), tables=tables, details=tuple(details), footer=_sizing(snapshot),
        buttons=(_primary("Portfolio", "portfolio"), ButtonSpec("Rebalance", "rebalance"))))


def _fill_table(frame, metrics, caption=None):
    rows = []
    for key, label in metrics.items():
        if key in frame:
            col = pd.to_numeric(frame[key], errors="coerce")
            rows.append((label, *(fmt_signed(v, 2) for v in (col.mean(), col.median(), col.quantile(.95)))))
    return TableBlock(("bps", "Mean", "Med", "P95"), tuple(rows), caption=caption)


async def execution_command(update, context):
    await _chat_action(update, ChatAction.TYPING)
    try:
        store = ExecutionTelemetryStore(Path(settings.telemetry_db_path), readonly=True)
        rows = await asyncio.to_thread(store.load_records)
    except (sqlite3.Error, OSError, TypeError, ValueError, KeyError, ZeroDivisionError):
        await _notice(update, "Execution telemetry unavailable", "Check the database and schema.")
        return
    if not rows:
        await _notice(update, "No execution fills recorded yet", "01:00 UTC benchmark")
        return
    frame = pd.DataFrame(rows)
    # Old records default to midnight in the store. Never fold those synthetic
    # benchmarks into the measured overnight drift or 01:00 shortfall.
    benchmark = pd.to_datetime(frame.benchmark_open_ts, format="ISO8601", utc=True, errors="coerce")
    midnight = pd.to_datetime(frame.midnight_open_ts, format="ISO8601", utc=True, errors="coerce")
    measured = (frame.execution_basis.eq("0100utc") & benchmark.dt.hour.eq(1) & benchmark.dt.minute.eq(0)
                & benchmark.ne(midnight))
    metrics = {"midnight_to_benchmark_bps": "Overnight", "benchmark_drift_bps": "Submit",
               "benchmark_shortfall_bps": "Shortfall"}
    legacy = {"latency_drift_bps": "Latency", "execution_shortfall_bps": "Execution",
              "total_slippage_bps": "Total", "fee_bps": "Fee"}
    sample = frame.loc[measured]
    details = []
    if len(sample):
        def mean(key):
            return fmt_signed(sample[key].mean() if key in sample else None, 2)

        title = (f"01:00 shortfall {mean('benchmark_shortfall_bps')} bps · "
                 f"overnight {mean('midnight_to_benchmark_bps')} bps ({len(sample)} fills)")
        table = _fill_table(sample, metrics)
        details.append(DetailSection(f"Legacy midnight · {len(frame)} fills", table=_fill_table(frame, legacy)))
    else:
        title = f"No measured 01:00 UTC fills · {len(frame)} legacy"
        table = _fill_table(frame, legacy, "Legacy midnight")
    for tier, group in frame.groupby("adv_tier"):
        subset = group.loc[measured.loc[group.index]]
        if len(subset):
            details.append(DetailSection(f"{tier} · 01:00 UTC · {len(subset)} fills", table=_fill_table(subset, metrics)))
        details.append(DetailSection(f"{tier} · midnight · {len(group)} fills", table=_fill_table(group, legacy)))
    await send_report(update, Report(title, "Execution · positive bps are adverse", tables=(table,),
                                     details=tuple(details), footer="UTC · recorded fills · read-only"))


def _can_refresh(update) -> bool:
    return (_is_authorized(update, sensitive_account=True)
            and getattr(getattr(update, "effective_chat", None), "type", None) == "private")


_refresh_notifications: set[asyncio.Task] = set()


async def _refresh_finished(update, job):
    try:
        result = await job
        if result["status"] == "success":
            day = fmt_short_date(result["cutoff"]).zfill(6)
            execution = execution_label(result["execution_basis"])
            state = "settled" if result["settled"] else "pending"
            title = f"Refreshed through {day} · {execution} {state}"
            detail = "Strategy A · updated targets"
        else:
            title = "Refresh failed — keeping prior snapshot"
            detail = f"Strategy A · {result['error']}"
        await send_report(update, Report(title, detail, footer="No orders placed",
                                         buttons=(_primary("Today", "today"),)))
    except Exception:
        logging.getLogger(__name__).exception("Could not deliver Strategy A refresh result")


async def refresh_command(update, context):
    if not _can_refresh(update):
        await _notice(update, "Unauthorized.")
        return
    manager = get_refresh_manager()
    job = manager.request_refresh("manual")
    if job is None:
        status = manager.status()
        await send_report(update, Report(
            "Refresh already running",
            f"{status['last_trigger'].capitalize()} · started {status['last_run_utc']:%H:%M} UTC",
            footer="Strategy A", buttons=(_primary("Today", "today"),)))
        return
    execution = execution_label(EXECUTION_BASIS)
    await send_report(update, Report("Refreshing Strategy A data...",
                                     f"Pulling Binance candles, funding and {execution} opens",
                                     footer="I’ll send the result here."))
    # PTB waits for Application.create_task jobs before post_shutdown can stop the child.
    notification = asyncio.create_task(_refresh_finished(update, job))
    _refresh_notifications.add(notification)
    notification.add_done_callback(_refresh_notifications.discard)


async def health_command(update, context):
    snapshot = await _snapshot(update)
    m = snapshot.manifest
    execution = _execution(snapshot)
    date = fmt_short_date(snapshot.data_cutoff)
    coverage = m.get("exec_0100utc_coverage")
    coverage = coverage if isinstance(coverage, dict) else {}
    exact = _pct(coverage.get("exact_fraction"))
    missing = len(coverage.get("missing_final", []))
    stale = _stale(snapshot)
    pending = m.get("incomplete_final_open") or missing
    if stale:
        title = f"STALE · Cutoff {date}"
    elif pending:
        title = f"PENDING · {execution} settles after {execution[:2]}:05"
    else:
        title = f"Cutoff {date} · {execution} settled · {exact}% exact"
    rows = [("Cutoff", str(snapshot.data_cutoff.date())), ("Exact 01:00 %", exact),
            ("Fallback days", str(coverage.get("daily_fallback", ui.DASH_RICH))),
            ("Universe", str(m.get("universe_assets", len(snapshot.latest)))), ("Config", m.get("config_id", CONFIG_ID))]
    if missing:
        rows.append(("Missing final", str(missing)))
    if m.get("refresh_error"):
        rows.append(("Fallback used", "yes"))
    status = get_refresh_manager().status()
    if status["enabled"]:
        rows.append(("Next refresh", status["next_run_utc"].strftime("%H:%M UTC")))
    if status["last_error"]:
        rows.append(("Last error", status["last_error"][:20]))
    buttons = [_primary("Today", "today"), ButtonSpec("Model", "model")]
    if (stale or pending) and _can_refresh(update):
        buttons.append(ButtonSpec("Refresh", "refresh"))
    await send_report(update, Report(
        title, f"Strategy A · {date}", tables=(TableBlock(("Check", "Value"), tuple(rows)),),
        footer=_sizing(snapshot), buttons=tuple(buttons)))


async def manual_command(update, context):
    table = TableBlock(("Area", "Commands"), (
        ("Daily", "today health refresh"), ("Explain", "why speeds elig replay"),
        ("Portfolio", "portfolio rebalance"), ("Performance", "perf attr sleeves div"),
        ("Research", "model forward learn")), aligns=("right", "left"))
    await send_report(update, Report(
        "Strategy A commands · type with or without /", "Private chat · /help or /manual",
        tables=(table,), details=(
            DetailSection("Lookbacks & examples", ("Use 7d, 12w, 6m, 1y or all. Counts range from 1 to 25.",
                "/perf 1y BTC or /performance 1y BTC · /attr sector 30d · /speeds perf 1y",
                "/bc ETH 6m · /why ETH full · /replay ETH YYYY-MM-DD · /conflicts · /changes · /distribution",
                "/portfolio usd · /risk 1y · /portfolio_momo · /portfolio_breakout · /regime · /pairs · /execution")),
            DetailSection("Signal families & sector suffixes", (
                "Use mom_ or breakout_ with sig_str, sig_sr, l1, eth_beta, sol_beta, meme, sr_100 or str_100.",)),
            DetailSection("Legacy engine", ("Append legacy to signal, chart, pair or account commands.",))),
        footer="Private /refresh updates data · no orders", buttons=(_primary("Today", "today"), ButtonSpec("Portfolio", "portfolio"),
            ButtonSpec("Perf 1y", "perf", ("1y",)), ButtonSpec("Learn", "learn"))))


_CALLBACK_LOCK = Lock()
_CALLBACK_EXPIRY = {}


def _duplicate_callback(update, query):
    user = getattr(update, "effective_user", None) or getattr(query, "from_user", None)
    user_id = getattr(user, "id", None)
    message_id = getattr(query.message, "message_id", None)
    if user_id is None or message_id is None:
        return False
    key = (user_id, message_id, query.data)
    with _CALLBACK_LOCK:
        now = monotonic()
        for expired in [k for k, expiry in _CALLBACK_EXPIRY.items() if expiry <= now]:
            del _CALLBACK_EXPIRY[expired]
        if key in _CALLBACK_EXPIRY:
            return True
        _CALLBACK_EXPIRY[key] = now + 2
        return False


async def callback_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if not _is_authorized(update):
        await query.answer("Unauthorized.")
        return
    commands = {
        "why": why_command, "speeds": speeds_command, "perf": performance_command, "attr": attribution_command,
        "elig": eligibility_command, "risk": risk_command, "replay": replay_command, "chart": ticker_chart_command,
        "portfolio": portfolio_command, "rebalance": rebalance_command, "sleeves": sleeves_command,
        "regime": regime_command, "conflicts": conflicts_command, "forward": forward_command,
        "model": model_command, "pairs": pairs_command, "account": account_momentum_command,
        "refresh": refresh_command,
        "help": manual_command, "today": today_command, "learn": learn_command, "diversification": diversification_command,
    }
    try:
        action, args = ui.decode_cb(query.data if isinstance(query.data, str) else "")
        expanded = action == "all"
        if expanded:
            if args not in (["portfolio", "usd"], ["portfolio", "share"], ["rebalance"], ["conflicts"]):
                raise ValueError
            action, *args = args
        if action not in commands or not hasattr(query.message, "reply_text"):
            raise ValueError
        if action == "attr":
            valid = len(args) == 1 or (len(args) == 2 and args[0] in {"ticker", "sector", "strategy", "drawdown"}
                                      and lookback_token(args[1]))
        elif action == "learn":
            valid = not args or (len(args) == 1 and args[0] in {*_LESSONS, "buffer", "speeds"})
        elif action == "portfolio":
            valid = not args or (args[0] in {"usd", "share"} and
                                 (len(args) == 1 or len(args) == 2 and lookback_token(args[1])))
        elif action in {"sleeves", "diversification"}:
            valid = not args or len(args) == 1 and lookback_token(args[0])
        elif action in {"elig", "risk"}:
            valid = len(args) <= 1
        elif action == "speeds":
            valid = len(args) == 1 or len(args) == 2 and args[0] == "perf" and lookback_token(args[1])
        elif action in {"why", "perf", "replay", "chart"}:
            valid = len(args) == 1
        else:
            valid = not args
        if not valid or not all(args):
            raise ValueError
    except ValueError:
        await query.answer("Button expired — re-run the command.", show_alert=False)
        return
    if ((action == "account" and not _is_authorized(update, sensitive_account=True))
            or (action == "refresh" and not _can_refresh(update))):
        await query.answer("Unauthorized.")
        return
    duplicate = _duplicate_callback(update, query)
    await query.answer()
    if duplicate:
        return
    view = SimpleNamespace(message=query.message, effective_message=query.message,
                           effective_user=getattr(update, "effective_user", None),
                           effective_chat=getattr(update, "effective_chat", None))
    options = SimpleNamespace(args=args)
    if expanded:
        await commands[action](view, options, expanded=True)
    elif action == "risk" and args and not lookback_token(args[0]):
        await risk_command(view, options, symbol=args[0])
    else:
        await commands[action](view, options)
