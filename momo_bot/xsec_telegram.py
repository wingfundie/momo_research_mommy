from __future__ import annotations

import asyncio
import io
import re
import sqlite3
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
from telegram.constants import ChatAction, ParseMode
from telegram.ext import ContextTypes

import trading_bot as positions_api
from momo_bot.chart_theme import (
    changes_figure, get_cached_figures_bytes,
    execution_label,
    attribution_figure, conflicts_figure, diversification_figure, pairs_figure,
    regime_figure, render_figures_bytes, replay_figure, sleeves_figure,
    speeds_figure, speeds_performance_figure, weight_bridge_labels, why_figure,
    performance_figures,
    portfolio_figure,
    risk_figure,
    signal_distribution_figure,
    ticker_figures,
)
from momo_bot.analytics import get_analytics
from momo_bot import telegram_ui as ui
from momo_bot.telegram_ui import (
    callout, card_header, clean_coin, esc, fmt_money, fmt_num, fmt_pct, fmt_qty,
    kv_lines, mobile_table, section_header, side_dot, ticker_keyboard,
)
from momo_bot.config import settings
from momo_bot.execution_telemetry import ExecutionTelemetryStore
from momo_bot.research.carver_v4 import CANONICAL_HINDSIGHT_PAIRS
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


def _strategy(m: dict) -> str:
    execution = execution_label(m.get("execution_basis", EXECUTION_BASIS))
    vol, cap = m.get("target_vol", TARGET_VOL), m.get("gross_cap", GROSS_CAP)
    return f"Strategy A · {execution} · {100 * vol:g}% vol / {cap:g}× cap"


def _base(m: dict) -> str:
    return f"${m.get('portfolio_value', PORTFOLIO_VALUE):,.0f}"


def _side(value):
    return "LONG" if value > 1e-10 else "SHORT" if value < -1e-10 else "FLAT"


def _sr(value, decimals=2):
    # Constant return series can leave a rounding residual in the standard
    # deviation, producing a meaningless Sharpe of order 1e15.
    if value is None or abs(value) > 1e12:
        return "n/a"
    return fmt_num(value, decimals=decimals).replace("—", "n/a")


def _points(value):
    """Analytics fields ending in _pct are already scaled to percentage points."""
    return fmt_pct(value / 100, signed=False)


def _last(series):
    return series.iloc[-1] if len(series) else np.nan


def _title(snapshot, title, badge=None):
    return card_header(title, _strategy(snapshot.manifest), badge)


async def _chat_action(update, action):
    chat = getattr(update, "effective_chat", None)
    if chat is not None:
        try:
            await chat.send_action(action)
        except Exception:
            # An unsupported or rejected indicator must never block a report.
            pass


async def _snapshot(update, *, warn_stale=True):
    await _chat_action(update, ChatAction.TYPING)
    service = get_xsec20_service()
    snapshot = await asyncio.to_thread(service.get_snapshot)
    if warn_stale and service.is_stale(snapshot):
        await update.message.reply_text(f"⚠️ STALE · Latest stored snapshot from {snapshot.data_cutoff:%Y-%m-%d}.")
    return snapshot


async def _pages(update, pages, keyboard=None):
    for i, page in enumerate(pages):
        await update.message.reply_text(page, parse_mode=ParseMode.HTML,
                                        reply_markup=keyboard if i == len(pages)-1 else None)


async def _reply(update, header, blocks=(), keyboard=None):
    await _pages(update, ui.paginate_html(header, blocks), keyboard)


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
        await _reply(update, card_header("Choose a ticker", usage))
        return None, None
    snapshot = await _snapshot(update)
    symbol = normalize_symbol(args[0])
    try:
        snapshot.ticker(symbol)
    except KeyError:
        await _reply(update, card_header("No breakout history", symbol[:40]))
        return None, None
    return snapshot, symbol


async def signals_command(update, context, *, sort_by, sector=None):
    snapshot = await _snapshot(update)
    period, days = parse_lookback(context.args, default="all")
    latest = snapshot.latest
    latest["standalone_sr"] = _standalone_sharpe(snapshot, days)
    if sector:
        latest = latest.loc[latest.index.isin(get_xsec20_service().sector_symbols(sector))]
    by_sr = sort_by == "sr"
    field = "standalone_sr" if by_sr else "rank"
    signal = latest.ts_forecast if by_sr else latest.xsec_signal
    title = "Standalone breakout SR" if by_sr else "Relative strength · SR"
    blocks = []
    for sign, label in ((1, "Positive"), (-1, "Negative")):
        frame = latest[signal * sign > 0].sort_values(field, ascending=not by_sr and sign < 0)
        blocks.append(section_header(f"{label} {'trend' if by_sr else 'XS'}"))
        blocks.extend(ui.card_list([
            dict(symbol=symbol, target_weight=r.target_weight, secondary=_side(r.target_weight),
                 details=[("TS", fmt_num(r.ts_forecast, decimals=1)), ("XS", _side(r.xsec_signal)),
                          ("Rk", fmt_pct(r["rank"], False, 0)), ("SR", _sr(r.standalone_sr))])
            for symbol, r in frame.head(result_count(context.args)).iterrows()
        ]) or ["No matching signals."])
    await _reply(update, _title(snapshot, f"{title} · {period}"), blocks)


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
                         fmt_num(row.rank * 100, False, 0), _sr(row.standalone_sr, 1)))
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


async def portfolio_command(update, context):
    snapshot = await _snapshot(update, warn_stale=False)
    unit = _unit(context.args)
    latest = await _rounded_portfolio(snapshot)
    w, ts, xs = latest.target_weight, latest.ts_weight, latest.xs_weight
    badge = "STALE" if get_xsec20_service().is_stale(snapshot) else None
    header = _title(snapshot, f"Portfolio · {_base(snapshot.manifest)}", badge)
    header += (f"\nTarget L {w.clip(lower=0).sum():.1%} · S {-w.clip(upper=0).sum():.1%}"
               f"\nGross {w.abs().sum():.1%} · Net {w.sum():+.1%}"
               f"\nTS G/N {ts.abs().sum():.1%} / {ts.sum():+.1%}"
               f"\nXS G/N {xs.abs().sum():.1%} / {xs.sum():+.1%}"
               "\n<i>Absolute $k and Qty · Str −20…20\nRk percentile · SR standalone</i>")
    if latest.step_size.isna().any():
        header += "\n<i>Missing lot rules · estimates only</i>"
    blocks = []
    for title, rows in _portfolio_rows(latest[w.abs() > 1e-10]):
        for i in range(0, max(1, len(rows)), 75):
            group = rows[i:i+75]
            table = mobile_table(["Coin", "$k", "Qty", "Str", "Rk", "SR"], group)
            if "…" in table:
                # A large value must never squeeze an eight-column ticker or
                # drop digits. Switch to two aligned lines per position.
                blocks.append(card_header(title))
                for coin, amount, qty, strength, rank, sr in group:
                    blocks.append(card_header(f"{coin} · {amount}k · Qty {qty}", f"Str {strength} · Rk {rank} · SR {sr}"))
            else:
                blocks.append(card_header(title) + "\n" + (table if rows else "No targets."))
    await _reply(update, header, blocks, ui.portfolio_keyboard(unit))
    period, days = parse_lookback(context.args, default=None)

    def build_figures():
        figures = [portfolio_figure(latest, unit=unit, manifest=snapshot.manifest)]
        if period:
            figures.append(risk_figure(_window(snapshot.portfolio, days), unit=unit, manifest=snapshot.manifest))
        return figures

    await _charts(update, snapshot, f"portfolio_{unit}_{period}", build_figures)


async def rebalance_command(update, context):
    snapshot = await _snapshot(update)
    data = get_analytics(snapshot).rebalance_summary(await _rounded_portfolio(snapshot))
    m = snapshot.manifest
    header = _title(snapshot, f"Rebalance · {_base(m)} · read-only")
    if data["trades"].step_size.isna().any():
        header += "\n<i>Missing lot rules · estimates only</i>"
    buffer = m.get("final_buffer_frac", FINAL_BUFFER_FRAC)
    blocks = [kv_lines([
        ("One-way turnover", f"{data['turnover_pct']:.2f}% · {fmt_money(data['turnover_usd'])}"),
        ("Fee + slippage", f"{fmt_money(data['cost_usd'])} · {data['cost_bps']:.2f} bps"),
        (f"{buffer:.0%} buffer skipped", f"{data['suppressed_count']} · {fmt_money(data['suppressed_notional'])}"),
    ]), section_header(f"{data['trade_count']} trades · held → target")]
    trades = data["trades"]
    held, target = trades.held_quantity, trades.quantity
    actions = np.select([held == 0, target == 0, held * target < 0, target.abs() < held.abs()],
                        ["OPEN", "CLOSE", "FLIP", "REDUCE"], default="INCREASE")
    blocks.extend(ui.card_list([
        dict(symbol=r.symbol, side=r.trade_quantity, primary=action, secondary="",
             details=[("Trade $", fmt_num(r.trade_notional, decimals=0)), ("Qty", fmt_qty(r.trade_quantity)),
                      ("Target", fmt_pct(r.target_weight, decimals=2))])
        for r, action in zip(trades.itertuples(), actions)
    ]))
    await _reply(update, header, blocks)


def _speed_table(data):
    return mobile_table(["Hor", "Fcast", "Dir", "Elig"], [
        (f"{h['horizon']}d", fmt_num(h["forecast"]), h["direction"], "yes" if h["eligible"] else "no")
        for h in data["horizons"]
    ])


def _decision(data):
    ts, xs, raw, delta, target = weight_bridge_labels(
        data["ts_raw_weight"], data["xs_weight"], data["unbuffered_target_weight"], data["target_weight"])
    return [
        callout(data["explanation"], "⚠ Sleeve conflict" if data["conflict"] else "Why this target"),
        section_header("Directional breakout · TS"),
        kv_lines([("Forecast", fmt_num(data["ts_forecast"])), ("TS Raw", ts),
                  ("TS incl. buffer", fmt_pct(data["ts_weight"], True, 2))]),
        section_header("Relative strength · XS"),
        kv_lines([("Universe mean", fmt_num(data["xs_universe_mean"])),
                  ("Percentile", fmt_pct(data["xs_percentile"], False)),
                  ("Weight", xs)]),
        section_header("Combined position"),
        kv_lines([("Unbuffered Sum", f"{ts} + ({xs}) = {raw}"),
                  ("Buffer Δ", delta), ("Buffered Target", target),
                  ("Drifted Held → target", f"{data['drifted_prior_weight']:+.2%} → {data['target_weight']:+.2%}"),
                  ("Target USD", fmt_money(data["target_notional"], True))]),
    ]


async def why_command(update, context):
    snapshot, symbol = await _ticker(update, context.args, "/why ETH [full]")
    if not snapshot:
        return
    d = get_analytics(snapshot).why_ticker(symbol)
    header = card_header(f"{side_dot(d['side'])} {d['coin']} · Strategy A · {d['side']}", str(d["date"].date()))
    effect = "suppressed" if d["buffer_suppressed"] else "clipped" if abs(d["buffer_delta"]) > 1e-10 else "unchanged"
    blocks = _decision(d) + [
        kv_lines([("Inverse vol sizing", f"{fmt_pct(d['annual_vol'], False)} ann."),
                  ("Buffer", effect),
                  ("Gross cap", "binding" if d["gross_cap_binding"] else "room left")])]
    if "full" in map(str.lower, context.args):
        blocks.extend([section_header("Sizing breakdown"),
                       kv_lines([("Price", fmt_num(d["price"], False, 6)),
                                 ("XS signal", fmt_num(d["xs_signal"])),
                                 ("Before buffer", fmt_pct(d["unbuffered_target_weight"], True, 2)),
                                 ("Band half-width", fmt_pct(d["buffer_half_width"], False, 3)),
                                 ("Dominant sleeve", d["dominant_sleeve"]),
                                 ("Eligible", f"{d['eligible_horizons_count']}/5 · FDM {fmt_num(d['fdm'], False)}")]),
                       _speed_table(d)])
    await _reply(update, header, blocks, ticker_keyboard(symbol, active_tab="why"))
    await _charts(update, snapshot, f"why_{symbol}", lambda: why_figure(d, manifest=snapshot.manifest))


async def speeds_command(update, context):
    args = context.args
    if args and args[0].lower() in {"performance", "perf"}:
        snapshot = await _snapshot(update)
        period, days = parse_lookback(args[1:], default="all")
        data = await asyncio.to_thread(get_analytics(snapshot).speeds_performance, days)
        blocks = [callout("Directional portfolios before XS and buffering. ΔSR compares all five speeds with "
                          "the portfolio omitting that speed. Turnover and cost are annualized.")]
        for h in data["horizons"]:
            blocks.append(card_header(f"{h['horizon']}d · n={h['observations']}") + "\n" + kv_lines([
                ("SR / Max DD", f"{_sr(h['standalone_sharpe'])} / {fmt_pct(h['max_drawdown'])}"),
                ("Turn / cost", f"{fmt_num(h['annual_turnover'], False, 1)}× / {fmt_pct(h['cost_drag_ann'], False)}"),
                ("Hold days", fmt_num(h["avg_holding_days"], False, 1)),
                ("Leave-one-out ΔSR", _sr(h["marginal_sharpe_delta"])),
            ]))
        await _reply(update, _title(snapshot, f"Speed performance · {period}"), blocks)
        await _charts(update, snapshot, f"speeds_performance_{period}",
                      lambda: speeds_performance_figure(data, manifest=snapshot.manifest))
        return
    snapshot, symbol = await _ticker(update, args, "/speeds ETH [120d] or /speeds perf [1y]")
    if not snapshot:
        return
    period, days = parse_lookback(args[1:], default="120d")
    data = get_analytics(snapshot).speeds_ticker(symbol, lookback_days=days)
    flips = [f"{h['horizon']}d · {h['recent_flip_days']} days ago" for h in data["recent_changes"]]
    blocks = [_speed_table(data), kv_lines([
        ("FDM", fmt_num(data["fdm"], False)), ("Combined forecast", fmt_num(data["forecast"])),
        ("Agreement", _points(data["agreement_pct"]))]),
        section_header("Recent flips · 14d"), *(flips or ["None"])]
    await _reply(update, _title(snapshot, f"{clean_coin(symbol)} · Speeds · {period}"), blocks,
                 ticker_keyboard(symbol, active_tab="speeds"))
    await _charts(update, snapshot, f"speeds_{symbol}_{period}", lambda: speeds_figure(data, manifest=snapshot.manifest))


async def eligibility_command(update, context):
    if not context.args:
        snapshot = await _snapshot(update)
        d = get_analytics(snapshot).eligibility_universe()
        blocks = [kv_lines([("Universe", d["universe_size"]), ("Average FDM", fmt_num(d["avg_fdm"], False))]),
                  mobile_table(["Hor", "Pass", "Cost gate", "Maturity"], [
                      (f"{h}d", n, len(d["cost_gated"][h]), len(d["history_gated"][h]))
                      for h, n in d["counts"].items()]),
                  callout("Maturity requires a full horizon of prices. Quarterly cost drag must clear the 0.13 SR cap.")]
        await _reply(update, _title(snapshot, "Universe eligibility"), blocks)
        return
    snapshot, symbol = await _ticker(update, context.args, "/elig ETH")
    if not snapshot:
        return
    d = get_analytics(snapshot).eligibility_ticker(symbol)
    blocks = [kv_lines([("Active speeds", f"{d['active_count']}/5"), ("FDM", fmt_num(d["fdm"], False))]),
              section_header("Quarterly cost drag · SR")]
    for h in d["horizons"]:
        result = "PASS" if h["eligible"] else "FAIL"
        blocks.append(card_header(f"{h['horizon']}d · {result} · {h['status_reason']}") + "\n" + kv_lines([
            ("History", f"{h['history_days']} / {h['required_days']} days"),
            ("Cost / cap", f"{fmt_num(h['cost_sr'], False, 3)} / {h['max_cost_sr']:.2f}")]))
    await _reply(update, _title(snapshot, f"{clean_coin(symbol)} · Eligibility"), blocks,
                 ticker_keyboard(symbol, active_tab="elig"))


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
        await _reply(update, card_header("Usage · /replay ETH YYYY-MM-DD", str(exc)))
        return
    blocks = _decision(d) + [_speed_table(d), section_header(f"Next open · {d['execution_date']:%Y-%m-%d}")]
    if d["settled"]:
        blocks.append(kv_lines([("Next-day return", fmt_pct(d["execution_return"], True, 2)),
                                ("Contribution", fmt_pct(d["portfolio_contribution"], True, 3))]))
    else:
        blocks.append("Return and contribution pending.")
    await _reply(update, _title(snapshot, f"{d['coin']} · Replay · {d['date']:%Y-%m-%d}"), blocks,
                 ticker_keyboard(symbol, active_tab="replay"))
    await _charts(update, snapshot, f"replay_{symbol}_{date}", lambda: replay_figure(d, manifest=snapshot.manifest))


async def ticker_chart_command(update, context):
    period, days = parse_lookback(context.args, default="all")
    args = [arg for arg in context.args if arg.lower() != "legacy" and not lookback_token(arg)]
    snapshot, symbol = await _ticker(update, args, "/bc ETH [lookback] or /mc ETH [lookback]")
    if not snapshot:
        return
    analytics = get_analytics(snapshot)
    summary = analytics.ticker_summary(symbol, days)
    if summary is None:
        await _reply(update, card_header("No prices in this window."))
        return
    target = summary["target_weight"]
    blocks = [kv_lines([("Standalone SR", _sr(summary["standalone_sr"])),
                        ("Current target", f"{_side(target)} {target:+.2%}"),
                        ("TS forecast", fmt_num(summary["forecast"])),
                        ("XS percentile", fmt_pct(summary["rank"], False)),
                        ("Contribution", fmt_pct(summary["contribution"], True, 3))])]
    await _reply(update, _title(snapshot, f"{clean_coin(symbol)} · {period}"), blocks,
                 ticker_keyboard(symbol, active_tab="chart"))
    await _charts(update, snapshot, f"ticker_{symbol}_{period}", lambda: ticker_figures(
        _window(snapshot.ticker(symbol), days), symbol, manifest=snapshot.manifest,
        horizons=analytics.speeds_ticker(symbol, lookback_days=days)["history_df"]))


def _attribution_rows(table):
    blocks = []
    for symbol, row in table.iterrows():
        value = row.portfolio_contribution
        title = f"{side_dot(value)} {clean_coin(symbol, 18)} · {fmt_pct(value, True, 2)} · {fmt_money(row.contribution_usd, True, True)}"
        blocks.append(card_header(title) + "\n" + kv_lines([
            ("Risk / avg |wt|", f"{_points(row.risk_contribution_pct)} / {fmt_pct(row.avg_abs_weight, False, 2)}"),
            ("Cost / funding", f"{fmt_pct(row.cost_drag, True, 3)} / {fmt_pct(row.funding_pnl, True, 3)}"),
            *([("Standalone SR", _sr(row.standalone_sr))] if "standalone_sr" in row else []),
        ]))
    return blocks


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
        await _reply(update, card_header("No observations for this ticker", f"Try /attr ETH {period}"))
        return
    keyboard = ticker_keyboard(symbol, active_tab="attr") if symbol else ui.attribution_keyboard(period)
    label = clean_coin(symbol) if symbol else mode
    header = _title(snapshot, f"Attribution · {label} · {period}")
    blocks = [f"<i>Sum of daily contributions · n={d['observations']}</i>"]
    if mode == "drawdown" and "peak_date" in d:
        blocks.append(callout(f"{d['peak_date']:%Y-%m-%d} → {d['trough_date']:%Y-%m-%d}\n"
                              f"Loss {_points(d['drawdown_pct'])}", "Current drawdown" if d["current"] else "Max drawdown"))
    if not d["observations"]:
        await _reply(update, header, blocks + ["No settled returns in this interval."], keyboard)
        await _charts(update, snapshot, f"attr_{mode}_{symbol}_{period}", lambda: attribution_figure(d, manifest=snapshot.manifest))
        return
    if mode in {"strategy", "drawdown", "summary"}:
        blocks.append(section_header("Strategy contribution"))
        for name, value in d["strategy"].items():
            blocks.append(card_header(name, f"{fmt_pct(value, True, 3)} · {fmt_money(value * analytics.base, True)}"))
    if mode == "drawdown":
        blocks += [section_header("Worst coins"), *_attribution_rows(d["top_losers"].head(count))]
    elif mode == "sector":
        blocks.extend(_attribution_rows(d["sectors"].sort_values("portfolio_contribution", ascending=False).head(count)))
    elif symbol:
        blocks.extend(_attribution_rows(d["tickers"].loc[[symbol]]))
    elif mode in {"ticker", "summary"}:
        table = d["tickers"]
        if mode == "ticker":
            blocks.extend(_attribution_rows(table.loc[table.portfolio_contribution.abs().nlargest(count).index]))
        else:
            for sign, title in [(1, "Contributors"), (-1, "Detractors")]:
                rows = table[sign * table.portfolio_contribution > 0].iloc[::sign].head(count)
                blocks.extend([section_header(title), *(_attribution_rows(rows) or ["None"])])
    await _reply(update, header, blocks, keyboard)
    await _charts(update, snapshot, f"attr_{mode}_{symbol}_{period}", lambda: attribution_figure(d, manifest=snapshot.manifest))


async def conflicts_command(update, context):
    snapshot = await _snapshot(update)
    count = result_count(context.args, 15)
    d = get_analytics(snapshot).conflicts(limit=count)
    ranks = snapshot.latest["rank"]
    blocks = [callout(f"TS−/Net+ · {d['ts_neg_target_pos']} of {len(ranks)} have negative trend but positive target.\n"
                      f"TS+/Net− · {d['ts_pos_target_neg']} have positive trend but negative target.")]
    for label, frame in d["top"].groupby("conflict_type", sort=False):
        blocks.append(section_header(label))
        for r in frame.itertuples():
            lead = "TS" if abs(r.ts_weight) > abs(r.xs_weight) else "XS" if abs(r.xs_weight) > abs(r.ts_weight) else "Tie"
            blocks.extend(ui.card_list([dict(
                symbol=r.symbol, target_weight=r.target_weight, secondary=f"{lead} leads" if lead != "Tie" else lead,
                details=[("TS", f"{r.ts_forecast:+.1f} / {r.ts_weight:+.2%}"),
                         ("XS", f"{r.xs_weight:+.2%} / {fmt_pct(ranks[r.symbol], False, 0)}")])]))
    await _reply(update, _title(snapshot, f"{d['total_conflicts']} conflicts · net targets"), blocks)
    await _charts(update, snapshot, f"conflicts_{count}", lambda: conflicts_figure(d, manifest=snapshot.manifest))


async def regime_command(update, context):
    snapshot = await _snapshot(update)
    period, days = parse_lookback(context.args, default="90d")
    d = await asyncio.to_thread(get_analytics(snapshot).regime, days=days)
    current = d["current"]
    blocks = [callout("Observational only · read-only. Regime labels never change sizing.", current["classification"]),
              section_header("Historical percentiles")]
    for key in ("direction", "breadth", "dispersion", "correlation", "volatility"):
        value = current[key]
        label = (_points(value) if key == "breadth" else fmt_pct(value, False) if key == "volatility"
                 else fmt_num(value, signed=key in {"direction", "correlation"}))
        rank = current[key + "_percentile"] / 100
        blocks.append(card_header(f"{key.title()} · {label}") +
                      f"\n<code>{ui.bar_meter(rank)} {fmt_pct(rank, False, 0)}</code>")
    blocks.extend([section_header("Full history · prior regime"), "<i>Sharpe and annual return · n days</i>"])
    for row in d["bucket_performance"].to_dict("records"):
        rows = [(label, _sr(row[key + "_sharpe"]), fmt_pct(row[key + "_annual_return"]))
                for key, label in [("ts", "TS"), ("xs", "XS"), ("net", "Netted")]]
        blocks.append(card_header(f"{row['bucket']} · n={row['n']}") + "\n" +
                      mobile_table(["Book", "SR", "Ann ret"], rows))
    await _reply(update, _title(snapshot, f"Market regime · {period}"), blocks)
    await _charts(update, snapshot, f"regime_{period}", lambda: regime_figure(d, manifest=snapshot.manifest))


def _risk_rows(series):
    rows = [(clean_coin(name, 16), _points(value)) for name, value in series.dropna().nlargest(8).items()]
    return kv_lines(rows) if rows else "Risk shares unavailable."


async def diversification_command(update, context):
    snapshot = await _snapshot(update)
    period, days = parse_lookback(context.args, default="1y")
    d = get_analytics(snapshot).diversification(days=days)
    blocks = [
        section_header("Annualized volatility"),
        kv_lines([("TS / XS", f"{fmt_pct(d['ts_vol'], False)} / {fmt_pct(d['xs_vol'], False)}"),
                  ("Netted", fmt_pct(d["net_vol"], False)),
                  ("Diversification benefit", _points(d["diversification_benefit_pct"])),
                  ("TS/XS corr · 60d", fmt_num(_last(d["rolling_corr"]))),
                  ("Window corr", fmt_num(d["sleeve_correlation"]))]),
        section_header("Effective bets · N_eff"),
        kv_lines([("Weight", fmt_num(d["n_eff"], False)), ("Risk", fmt_num(d["n_eff_risk"], False))]),
        section_header("Coin risk"), _risk_rows(d["top_risk_contributors"].risk_contribution_pct),
        section_header("Sector risk"), _risk_rows(d["sector_risk_shares"])]
    await _reply(update, _title(snapshot, f"Diversification · {period}"), blocks)
    await _charts(update, snapshot, f"div_{period}", lambda: diversification_figure(d, manifest=snapshot.manifest))


def _exposure(d):
    return (f"Long {d['long']:.1%} · Short {abs(d['short']):.1%}\n"
            f"Gross {d['gross']:.1%} · Net {d['net']:+.1%}")


async def risk_command(update, context, *, symbol=None):
    snapshot = await _snapshot(update)
    unit = _unit(context.args)
    period, days = parse_lookback(context.args, default="1y")
    analytics = get_analytics(snapshot)
    d = analytics.risk_diagnostics(days)
    blocks, keyboard = [], None
    if symbol:
        symbol = normalize_symbol(symbol)
        if symbol not in snapshot.latest.index:
            await _reply(update, card_header("No current target for this ticker."))
            return
        coin = analytics.why_ticker(symbol)
        shares = analytics.attribution(days=days)["tickers"].risk_contribution_pct
        blocks = [section_header(f"{coin['coin']} risk"),
                  kv_lines([("Target", fmt_pct(coin["target_weight"], True, 2)),
                            ("Annual vol", fmt_pct(coin["annual_vol"], False)),
                            (f"Realized risk · {period}", _points(shares.get(symbol, np.nan)))])]
        keyboard = ticker_keyboard(symbol, active_tab="risk")
    blocks.extend([section_header("Portfolio targets"), _exposure(d),
                   kv_lines([("Ex-ante vol", fmt_pct(d["ex_ante_vol"], False)),
                             ("Realized vol · 60d", fmt_pct(d["realized_vol_60d"], False)),
                             ("BTC beta · 60d", fmt_num(d["btc_beta_60d"]))]),
                   section_header("Sector concentration"),
                   mobile_table(["Sector", "Gross", "Net"], [
                       (name, fmt_pct(r.gross, False), fmt_pct(r.net))
                       for name, r in d["sector_concentration"].sort_values("gross", ascending=False).iterrows()]),
                   section_header("Top risk contributors"), _risk_rows(d["top_risk_contributors"].risk_contribution_pct)])
    await _reply(update, _title(snapshot, f"Risk · {period}"), blocks, keyboard)
    await _charts(update, snapshot, f"risk_{unit}_{period}", lambda: risk_figure(d["portfolio"], unit=unit, manifest=snapshot.manifest))


def _performance_lines(stats):
    return kv_lines([("Return", fmt_pct(stats["cumulative_return"])), ("Sharpe", _sr(stats["sharpe"])),
                     ("Max DD", fmt_pct(stats["max_drawdown"])), ("Ann vol", fmt_pct(stats["annual_volatility"], False))])


def _performance_args(args: Iterable[str]) -> tuple[str, int | None, str | None]:
    period, days = parse_lookback(args, default="1y")
    asset = None
    for raw in args:
        value = str(raw).lower()
        if lookback_token(value) is None and value not in {"legacy"}:
            asset = normalize_symbol(value)
    return str(period), days, asset


async def performance_command(update, context):
    snapshot = await _snapshot(update)
    period, days, asset = _performance_args(context.args)
    returns = _window(get_analytics(snapshot)._net.dropna(), days)
    if returns.empty:
        await _reply(update, card_header("No settled returns yet."))
        return
    benchmark, blocks, keyboard = None, [], None
    if asset:
        if not asset.isalnum() or len(asset) > 40:
            await _reply(update, card_header("Usage · /performance 1y ETH"))
            return
        try:
            benchmark = await asyncio.to_thread(get_xsec20_service().benchmark_returns, asset,
                                                start=returns.index.min(), end=returns.index.max(),
                                                portfolio_dates=returns.index)
            aligned, comparison = compare_returns(returns, benchmark)
        except (KeyError, ValueError, OSError):
            await _reply(update, card_header("Benchmark unavailable for this period."))
            return
        returns, benchmark = aligned.portfolio, aligned.benchmark
        blocks = [section_header(clean_coin(asset)), _performance_lines(comparison["benchmark"]),
                  section_header(f"{comparison['start']:%Y-%m-%d} → {comparison['end']:%Y-%m-%d}"),
                  kv_lines([("Excess return", fmt_pct(comparison["excess_cumulative_return"])),
                            ("Correlation", fmt_num(comparison["correlation"])), ("Beta", fmt_num(comparison["beta"]))])]
        keyboard = ticker_keyboard(asset, active_tab="perf")
    await _reply(update, _title(snapshot, f"Performance · {period}"),
                 [section_header("Netted portfolio"), _performance_lines(annual_metrics(returns)), *blocks], keyboard)
    await _charts(update, snapshot, f"performance_{asset}_{period}", lambda: performance_figures(
        returns, manifest=snapshot.manifest, benchmark_returns=benchmark,
        benchmark_name=clean_coin(asset) if asset else None))


async def changes_command(update, context):
    snapshot = await _snapshot(update)
    dates = snapshot.portfolio.index
    if len(dates) < 2:
        await _reply(update, card_header("No earlier snapshot available."))
        return
    period, days = parse_lookback(context.args, default="1d")
    count = result_count(context.args)
    frame = get_analytics(snapshot).changes_decomposed(days or (dates[-1]-dates[0]).days, limit=count)
    blocks = [callout("Driver estimates the largest effect on the target change.")]
    blocks.extend(ui.card_list([
        dict(symbol=r.Index, side=r.target_change, primary=fmt_pct(r.target_change, True, 2), secondary="",
             details=[("Forecast Δ", fmt_num(r.forecast_change)), ("Rank Δ", fmt_pct(r.rank_change)),
                      ("Driver", r.driver)]) for r in frame.itertuples()
    ]))
    await _reply(update, _title(snapshot, f"Target Δ · {period}"), blocks)
    await _charts(update, snapshot, f"changes_{count}_{period}", lambda: changes_figure(frame.reset_index(), manifest=snapshot.manifest))


async def distribution_command(update, context):
    snapshot = await _snapshot(update)
    period, days = parse_lookback(context.args, default="180d")
    forecasts = _window(get_analytics(snapshot)._wide("ts_forecast"), days)
    current = forecasts.iloc[-1].dropna()
    if current.empty:
        await _reply(update, card_header("No current breakout forecasts."))
        return
    breadth = current.gt(0).mean()
    blocks = [kv_lines([("Universe", len(current)), ("Average", fmt_num(current.mean())),
                        ("P25 / P75", f"{current.quantile(.25):+.2f} / {current.quantile(.75):+.2f}")]),
              section_header("Positive breadth"), f"<code>{ui.bar_meter(breadth)} {breadth:.0%}</code>"]
    await _reply(update, _title(snapshot, f"Distribution · {period}"), blocks)
    await _charts(update, snapshot, f"distribution_{period}",
                  lambda: signal_distribution_figure(forecasts, period_label=period, manifest=snapshot.manifest))


async def sleeves_command(update, context):
    snapshot = await _snapshot(update)
    period, days = parse_lookback(context.args, default="all")
    d = get_analytics(snapshot).sleeves_diagnostics(days)
    blocks = [kv_lines([("Rolling TS/XS · 60d", fmt_num(_last(d["rolling_corr_60d"]))),
                        ("Diversification benefit", _points(d["diversification_benefit_pct"]))])]
    for key, label in [("TS", "TS Directional · gross"), ("XS", "XS Continuous Demeaned · gross"),
                       ("Netted Total", "Netted Two-Sleeve Total"), ("Isolated Pairs", "Isolated Pairs Sidecar (separate)")]:
        stats = d["sleeves"][key]
        blocks.append(card_header(label))
        if key == "Isolated Pairs" and (snapshot.isolated_pairs is None or snapshot.isolated_pairs.empty):
            blocks.append("Unavailable in this snapshot.")
            continue
        blocks.extend([_exposure(stats), _performance_lines(stats)])
        if not context.args:
            growth = d["equity"][key].dropna()
            daily = growth.pct_change(fill_method=None)
            if len(growth):
                daily.iloc[0] = growth.iloc[0] - 1
            blocks.append(" · ".join(f"{label} {fmt_pct((1 + _window(daily, n)).prod(min_count=1)-1)}"
                                     for label, n in [("30d", 30), ("90d", 90), ("1y", 365)]))
    await _reply(update, _title(snapshot, f"Sleeves · {period}"), blocks)
    await _charts(update, snapshot, f"sleeves_{period}", lambda: sleeves_figure(d, manifest=snapshot.manifest))


def _pair_leg(weight: float, notional: float) -> str:
    if not np.isfinite(weight) or not np.isfinite(notional):
        return "n/a"
    return f"{weight:+.2%} / ${notional/1000:+.2f}k"


async def pairs_command(update, context):
    snapshot = await _snapshot(update)
    d = get_analytics(snapshot).pairs_diagnostics()
    if d["pairs"].empty:
        await _reply(update, card_header("No isolated pairs in this snapshot."))
        return
    table = d["pairs"].set_index("pair")
    blocks = [callout("5 hindsight-selected BTC crosses (high ZEC concentration). Separate from Strategy A targets.",
                      "Strategy 28 · Rₜ = alt vol / BTC vol")]
    for pair in CANONICAL_HINDSIGHT_PAIRS:
        if pair not in table.index:
            blocks.append(card_header(f"{pair} · unavailable"))
            continue
        r = table.loc[pair]
        badge = "Highest share" if r.highest_concentration else None
        blocks.append(card_header(pair, f"Forecast {fmt_num(r.forecast)} · Rₜ {fmt_num(r.vol_ratio, False)} · SR {_sr(r.standalone_sr)}", badge)
                      + f"\nAlt {_pair_leg(r.alt_weight, r.alt_notional)}"
                      + f"\nBTC hedge {_pair_leg(r.btc_weight, r.btc_notional)}\n"
                      + kv_lines([("Cumulative return", fmt_pct(r.cumulative_return)), ("Max DD", fmt_pct(r.max_drawdown)),
                                  ("Hedge vol reduction", _points(r.hedge_effectiveness_pct)),
                                  ("Concentration share", fmt_pct(r.concentration_share, False))]))
    net = table.iloc[0]
    blocks.append(card_header(f"Net BTC total {_pair_leg(net.net_btc_weight, net.net_btc_notional)}"))
    await _reply(update, card_header("Isolated BTC crosses", f"{net.timestamp:%Y-%m-%d}"), blocks)
    await _charts(update, snapshot, "pairs", lambda: pairs_figure(d, manifest=snapshot.manifest))


_RESEARCH = {"design": "Design 2022–2024", "confirmation_2025": "OOS Confirmation 2025",
             "holdout_2026": "OOS Holdout 2026"}


def _period_card(label, period):
    span = f"{period['start']} → {period['end']}" if period["observations"] else "No settled days"
    return card_header(label, span) + f"\nn={period['observations']} · Net SR {_sr(period['net_sharpe'], 3)}"


def _research_blocks(d):
    return [section_header("Disjoint research periods"),
            *[_period_card(title, d["research_periods"][key]) for key, title in _RESEARCH.items()]]


async def model_command(update, context):
    snapshot = await _snapshot(update)
    m = snapshot.manifest
    d = get_analytics(snapshot).forward_summary()
    blocks = [
        callout("TS follows each coin’s 20–320d breakouts.\nXS compares its strength with peers.\n"
                "Volatility sizing and a buffer turn both into one target."),
        kv_lines([("Model", m.get("model", MODEL)), ("Config", m.get("config_id", CONFIG_ID)),
                  ("Sizing base", _base(m)), ("Gross cap", f"{m.get('gross_cap', GROSS_CAP):.1f}×"),
                  ("Final buffer", f"{m.get('final_buffer_frac', FINAL_BUFFER_FRAC):.0%}"),
                  ("Taker", f"{m.get('taker_share', 1):.0%}"), ("Slippage", f"{m.get('slippage_bps', SLIPPAGE_BPS):g} bps")]),
        *_research_blocks(d), _period_card("Forward Live", d["forward"]),
        section_header("Aggregate only"), _period_card("Full 2022–present", d["research_periods"]["full_research"]),
        callout("Validation never mixes overlapping windows. Only the full aggregate spans samples. "
                "Ticker SR is display-only. Pairs stay separate.")]
    await _reply(update, _title(snapshot, f"Strategy A · {snapshot.data_cutoff:%Y-%m-%d}"), blocks)


async def forward_command(update, context):
    snapshot = await _snapshot(update)
    analytics = get_analytics(snapshot)
    d = analytics.forward_summary()
    f = d["forward"]
    blocks = [kv_lines([("Config", snapshot.manifest.get("config_id", CONFIG_ID)), ("Frozen", d["config_frozen_at"]),
                        ("Settled days", f["observations"]), ("Cumulative return", fmt_pct(f["cumulative_return"])),
                        ("Sharpe", _sr(f["net_sharpe"])), ("Max DD", fmt_pct(f["max_drawdown"])),
                        ("Annual turnover", fmt_num(f["annual_turnover"], False) + "×")]),
              *_research_blocks(d)]
    forward = d["equity"]["forward"].dropna()
    if len(forward) >= 2:
        realized = analytics._net.reindex(forward.index)
        prior = analytics._net.loc["2022":d["config_frozen_at"]].dropna()
        rate = prior.mean() if len(prior) else 0.
        label = "Pre-freeze mean" if len(prior) else "Flat reference"
        blocks.append(callout(f"{label} compounds {rate:+.4%} daily as a reference. Future returns may differ."))
    await _reply(update, card_header("Forward Live", "Post-freeze model returns", d["status"]), blocks)
    if len(forward) >= 2:
        await _charts(update, snapshot, f"forward_{d['config_frozen_at']}", lambda: performance_figures(
            realized, benchmark_returns=pd.Series(rate, index=forward.index),
            benchmark_name=label, manifest=snapshot.manifest)[0])


async def today_command(update, context):
    snapshot = await _snapshot(update, warn_stale=False)
    analytics = get_analytics(snapshot)
    d = await asyncio.to_thread(analytics.today_briefing)
    status = "STALE" if d["stale"] or d["refresh_error"] else "FRESH"
    execution = execution_label(snapshot.manifest.get("execution_basis", EXECUTION_BASIS))
    header = card_header(f"Strategy A · {d['data_cutoff']:%Y-%m-%d}",
                         f"{execution} · {'settled' if d['settled'] else 'pending'}", status)
    reb, forward = d["rebalance"], d["forward"]

    def leaders(table):
        return " · ".join(f"{clean_coin(r.Index)} {r.portfolio_contribution:+.2%}" for r in table.itertuples()) or "None"

    blocks = [_exposure(d["exposure"]), f"TS / XS gross {d['ts']['gross']:.1%} / {d['xs']['gross']:.1%}",
              callout(d["regime"]["classification"], "Market regime"),
              kv_lines([("Rebalance preview", f"{reb['turnover_pct']:.1f}% · {fmt_money(reb['cost_usd'])} cost"),
                        ("Conflicts", analytics.conflicts(3)["total_conflicts"]),
                        ("7d winners", leaders(d["contributors"])), ("7d losers", leaders(d["detractors"])),
                        ("Forward", f"{forward['status']} · {forward['observations']} days")])]
    await _reply(update, header, blocks, ui.today_keyboard())


_LESSONS = {
    "overview": ("Strategy A", "TS measures trend. XS compares coins. The combined weight after buffering is the target."),
    "ts": ("TS · directional breakout", "Each speed compares price with its recent high and low. "
           "Positive forecasts favor longs. Negative forecasts favor shorts."),
    "xs": ("XS · relative strength", "Subtract the universe average to compare peers. A falling coin can still be "
           "stronger than its peers. XS can offset or reverse its trend."),
    "pairs": ("Isolated pairs", "A BTC hedge offsets part of an altcoin’s market exposure. Multiply the alt weight "
              "by the volatility ratio and reverse the sign. These trades stay separate."),
    "buffering": ("Buffering", "Hold the previous weight inside the no-trade band. Outside it, trade only to the "
                  "nearest edge. This reduces small trades."),
    "fdm": ("FDM · forecast speeds", "Combine eligible 20, 40, 80, 160 and 320 day breakouts. The forecast "
            "diversification multiplier offsets the dilution from averaging different signals."),
    "vol": ("Volatility sizing", "For equal signals, more volatile coins get smaller positions. The gross cap "
            "also limits total exposure."),
    "regime": ("Market regime", "Direction measures the average trend. Breadth counts positive forecasts. "
               "Dispersion measures how far signals differ. These labels only describe the market."),
}


async def learn_command(update, context):
    topic = context.args[0].lower() if context.args else "overview"
    topic = {"buffer": "buffering", "speeds": "fdm"}.get(topic, topic)
    if topic not in _LESSONS:
        await _reply(update, card_header("Choose a topic", "/learn ts, xs, pairs, buffering, fdm, vol or regime"),
                     keyboard=ui.learn_keyboard())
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
        example = f"{r['classification']}\nMean {fmt_num(r['direction'])} · Breadth {_points(r['breadth'])}"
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
            "ts": f"Forecast {fmt_num(d['ts_forecast'])} → TS weight {d['ts_weight']:+.2%}",
            "xs": f"TS {fmt_num(d['ts_forecast'])} · Mean {fmt_num(d['xs_universe_mean'])}\n"
                  f"XS {d['xs_weight']:+.2%} · Target {d['target_weight']:+.2%}",
            "buffering": f"Held {d['prev_held_weight']:+.2%} · Raw {d['unbuffered_target_weight']:+.2%}\n"
                         f"Target {d['target_weight']:+.2%} · Band ±{d['buffer_half_width']:.2%}",
            "fdm": f"{d['eligible_horizons_count']}/5 speeds · FDM {fmt_num(d['fdm'], False)}\nCombined {fmt_num(d['ts_forecast'])}",
            "vol": f"Annual vol {fmt_pct(d['annual_vol'], False)} · Target {d['target_weight']:+.2%}",
        }
        example = f"{d['coin']} · " + examples.get(topic, d["explanation"])
    await _reply(update, card_header(title), [esc(text), callout(example, f"Snapshot example · {snapshot.data_cutoff:%Y-%m-%d}")],
                 ui.learn_keyboard())


async def account_momentum_command(update, context):
    if not _is_authorized(update, sensitive_account=True):
        await update.message.reply_text("Unauthorized.")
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
        await _reply(update, card_header("Binance positions unavailable", "Check API credentials, read access and connectivity."))
        return
    blocks = [callout(f"Actual − model target on {_base(snapshot.manifest)} sizing capital. Aligned compares net signs.")]
    for symbol, amount in sorted(totals.items(), key=lambda item: -abs(item[1])):
        actual = amount / analytics.base
        blocks.append(card_header(f"{side_dot(actual)} {clean_coin(symbol)} · {_side(actual)} · {fmt_money(amount)}"))
        if symbol not in analytics.latest.index:
            blocks.append("No model data.")
            continue
        r = analytics.latest.loc[symbol]
        gap = actual - r.target_weight
        blocks.append(kv_lines([
            ("Actual / Target", f"{actual:+.2%} / {r.target_weight:+.2%}"),
            ("Δ wt / Δ $", f"{gap:+.2%} / {fmt_money(gap*analytics.base, True)}"),
            ("TS / XS", f"{r.trend_side} / {_side(r.xs_weight)}"),
            ("Aligned / SR", f"{'YES' if _side(actual) == _side(r.target_weight) else 'NO'} / {_sr(r.standalone_sr)}"),
        ]))
    if not totals:
        blocks.append("No open Binance futures positions were found.")
    await _reply(update, _title(snapshot, "Binance · account vs model"), blocks)


async def execution_command(update, context):
    await _chat_action(update, ChatAction.TYPING)
    path = Path(settings.telemetry_db_path)
    try:
        store = ExecutionTelemetryStore(path, readonly=True)
        rows = await asyncio.to_thread(store.load_records)
    except (sqlite3.Error, OSError, TypeError, ValueError, KeyError, ZeroDivisionError):
        await _reply(update, card_header("Execution telemetry unavailable", "Check the database and schema."))
        return
    if not rows:
        await _reply(update, card_header("No execution fills recorded."), [
            esc(path), "Log midnight and 01:00 UTC opens, submit mid, fill VWAP, fees and ADV tier. "
            "Legacy fields include latency_drift_bps, execution_shortfall_bps and total_slippage_bps."])
        return
    frame = pd.DataFrame(rows)
    # Old records default to midnight in the store. Never fold those synthetic
    # benchmarks into the measured overnight drift or 01:00 shortfall.
    benchmark = pd.to_datetime(frame.benchmark_open_ts, format="ISO8601", utc=True, errors="coerce")
    midnight = pd.to_datetime(frame.midnight_open_ts, format="ISO8601", utc=True, errors="coerce")
    measured = (frame.execution_basis.eq("0100utc") & benchmark.dt.hour.eq(1) & benchmark.dt.minute.eq(0)
                & benchmark.ne(midnight))
    blocks = [callout("Positive bps are adverse. ADV tiers group trades by liquidity."),
              section_header("01:00 UTC benchmark"),
              "Overnight drift · 00:00 → 01:00 UTC\nSubmit drift · 01:00 UTC → submit\nShortfall · 01:00 UTC → fill"]
    if not measured.any():
        blocks.append("No measured 01:00 UTC observations.")
    blocks.append("Legacy · midnight → submit, submit → fill and midnight → fill.")
    for label, group in [("Overall", frame), *frame.groupby("adv_tier")]:
        for source, metrics, sample in [
            ("Benchmark", {"midnight_to_benchmark_bps": "Overnight", "benchmark_drift_bps": "Submit",
                           "benchmark_shortfall_bps": "Shortfall"}, group.loc[measured.loc[group.index]]),
            ("Legacy", {"latency_drift_bps": "Latency", "execution_shortfall_bps": "Execution",
                        "total_slippage_bps": "Total", "fee_bps": "Fee"}, group),
        ]:
            if sample.empty:
                continue
            values = [(name, fmt_num(sample[k].mean()), fmt_num(sample[k].median()), fmt_num(sample[k].quantile(.95)))
                      for k, name in metrics.items() if k in sample]
            blocks.append(card_header(f"{label} · {source} · n={len(sample)}") + "\n" +
                          mobile_table(["bps", "mean", "median", "p95"], values))
    await _reply(update, card_header("Execution · read-only"), blocks)


async def health_command(update, context):
    snapshot = await _snapshot(update, warn_stale=False)
    m = snapshot.manifest
    status = "STALE" if get_xsec20_service().is_stale(snapshot) else "FRESH"
    execution = execution_label(m.get("execution_basis", EXECUTION_BASIS))
    blocks = [kv_lines([("Cutoff", str(snapshot.data_cutoff.date())), ("Generated", m.get("generated_at", "n/a")),
                        ("Universe", f"{m.get('universe_assets', '?')} · {m.get('universe_as_of') or 'n/a'}"),
                        ("Config", m.get("config_id", CONFIG_ID)),
                        ("Refresh fallback", "yes" if m.get("refresh_error") else "no")])]
    coverage = m.get("exec_0100utc_coverage")
    if isinstance(coverage, dict):
        blocks.extend([section_header("01:00 UTC coverage"), kv_lines([
            ("Exact", f"{fmt_pct(coverage.get('exact_fraction'), False)} · {coverage.get('exact', '?')}/{coverage.get('required', '?')}"),
            ("Daily fallback", coverage.get("daily_fallback", "?")), ("Missing final", len(coverage.get("missing_final", [])))])])
    elif coverage is not None:
        blocks.append(esc(f"01:00 UTC coverage {coverage}"))
    if m.get("incomplete_final_open"):
        settlement = execution.replace(":00 UTC", ":05 UTC")
        blocks.append(callout(f"Targets ready for {execution}. Returns settle after {settlement}.", "Final open pending"))
    elif "incomplete_final_open" in m:
        blocks.append("Final open complete · returns settled")
    await _reply(update, _title(snapshot, "Snapshot health", status), blocks)


async def manual_command(update, context):
    blocks = [
        "Use /commands or type them in private chat. All views are read-only.",
        section_header("Signals"),
        "/why ETH full · explain a target\n/speeds ETH 120d · five forecasts\n/eligibility ETH or /elig · rule gates\n"
        "/conflicts 10 · opposing sleeves\n/changes 10 7d · target drivers\n/distribution 180d · breadth\n"
        "/bc ETH 6m · /mc · /chart_breakout\n/mom_sig_str · /breakout_sig_str\n/mom_sig_sr · /breakout_sig_sr\n"
        "Both families also take l1, eth_beta, sol_beta, meme, sr_100 or str_100 as suffixes.",
        section_header("Portfolio"),
        "/portfolio usd 1y · share or usd\n/rebalance · preview trades\n/risk share 1y · exposures\n"
        "/diversification or /div · risk shares\n/portfolio_momo · /portfolio_breakout\nCompare Binance positions.",
        section_header("Performance"),
        "/performance 1y BTC · benchmark\n/sleeves 90d · TS, XS and total\n/pairs · /breakout_pairs · separate\n"
        "/attribution or /attr ETH 30d\nTry ticker, sector, strategy or drawdown instead of a coin.",
        section_header("Research"),
        "/model · settings and samples\n/forward · post-freeze tracking\n/regime 90d · market conditions\n"
        "/replay ETH YYYY-MM-DD\n/speeds perf 1y · horizon results\n/learn · ts, xs, pairs, buffering, fdm, vol, regime",
        section_header("Operations"),
        "/today · daily briefing\n/health · freshness and coverage\n/execution · benchmark and fills\n/manual or /help · this guide",
        callout("Use 7d, 12w, 6m, 1y or all. Counts range from 1 to 25. Append legacy to signal, chart, "
                "pairs or account commands for the previous engine when its files exist."),
    ]
    await _reply(update, card_header("Strategy A · Command guide"), blocks, ui.help_keyboard())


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
        "help": manual_command, "today": today_command, "learn": learn_command, "diversification": diversification_command,
    }
    try:
        action, args = ui.decode_cb(query.data if isinstance(query.data, str) else "")
        if action not in commands or not hasattr(query.message, "reply_text"):
            raise ValueError
        if action == "attr":
            valid = len(args) == 1 or (len(args) == 2 and args[0] in {"ticker", "sector", "strategy", "drawdown"}
                                      and lookback_token(args[1]))
        elif action == "learn":
            valid = not args or (len(args) == 1 and args[0] in {*_LESSONS, "buffer", "speeds"})
        elif action == "portfolio":
            valid = args in ([], ["usd"], ["share"])
        elif action in {"why", "speeds", "perf", "elig", "risk", "replay", "chart"}:
            valid = len(args) == 1
        else:
            valid = not args
        if not valid or not all(args):
            raise ValueError
    except ValueError:
        await query.answer("Button expired — re-run the command.", show_alert=False)
        return
    duplicate = _duplicate_callback(update, query)
    await query.answer()
    if duplicate:
        return
    view = SimpleNamespace(message=query.message, effective_message=query.message,
                           effective_chat=getattr(update, "effective_chat", None))
    options = SimpleNamespace(args=args)
    if action == "risk":
        await risk_command(view, options, symbol=args[0])
    else:
        await commands[action](view, options)
