"""Small Telegram HTML building blocks. Pass raw text except to paginate_html."""
from __future__ import annotations

import html
import math
import re
import secrets
import unicodedata
from collections import OrderedDict
from collections.abc import Sequence
from threading import Lock
from typing import Any

from telegram import InlineKeyboardButton, InlineKeyboardMarkup


def _width(char: str) -> int:
    if unicodedata.category(char) in {"Mn", "Me", "Cf"}:
        return 0
    return 2 if unicodedata.east_asian_width(char) in "WF" else 1


def display_width(text: str) -> int:
    return sum(map(_width, text))


def truncate_display(text: str, max_width: int, suffix: str = "…") -> str:
    if max_width <= 0:
        return ""
    if display_width(text) <= max_width:
        return text
    if display_width(suffix) > max_width:
        suffix = ""
    remaining = max_width - display_width(suffix)
    for index, char in enumerate(text):
        remaining -= _width(char)
        if remaining < 0:
            return text[:index] + suffix
    return text


def pad_display(text: str, width: int, align: str = "left") -> str:
    text = truncate_display(text, width)
    gap = max(0, width - display_width(text))
    left = {"left": 0, "right": gap, "center": gap // 2}[align]
    return " " * left + text + " " * (gap - left)


def _inline(value: Any) -> str:
    return " ".join(str(value).split())


def clean_coin(symbol: str, max_width: int = 8) -> str:
    return truncate_display(re.sub("USDT$", "", _inline(symbol), flags=re.I), max_width)


def esc(text: Any) -> str:
    return html.escape(str(text))


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def side_dot(value_or_side) -> str:
    side = str(value_or_side).upper()
    value = _number(value_or_side) or 0
    if side == "LONG" or value > 0:
        return "🟢"
    if side == "SHORT" or value < 0:
        return "🔴"
    return "⚪"


def fmt_num(val, signed=True, decimals=2) -> str:
    value = _number(val)
    if value is None:
        return "—"
    return f"{value:{'+' if signed else ''},.{decimals}f}"


def fmt_pct(val, signed=True, decimals=1) -> str:
    value = _number(val)
    return "—" if value is None else fmt_num(value * 100, signed, decimals) + "%"


def _compact(value: float) -> str:
    if value == 0:
        return "0"
    if abs(value) < 0.0001 or abs(value) >= 1e15:
        return f"{value:.2g}"
    for suffix in ("", "k", "m", "b", "t"):
        if abs(value) < 999.5:
            decimals = max(0, 2 - math.floor(math.log10(abs(value))))
            string = f"{value:.{decimals}f}"
            return (string.rstrip("0").rstrip(".") if decimals else string) + suffix
        value /= 1000
    return f"{value * 1e15:.2g}"


def fmt_money(val, signed=False, compact=False) -> str:
    value = _number(val)
    if value is None:
        return "—"
    sign = "-" if value < 0 else "+" if signed else ""
    amount = _compact(abs(value)) if compact else f"{abs(value):,.0f}"
    return f"{sign}${amount}"


def fmt_qty(val) -> str:
    value = _number(val)
    return "—" if value is None else _compact(value)


def bar_meter(fraction: float, width: int = 8) -> str:
    filled = round(min(1, max(0, _number(fraction) or 0)) * width)
    return "▓" * filled + "░" * (width - filled)


def card_header(title: str, subtitle: str | None = None, badge: str | None = None) -> str:
    result = f"<b>{esc(title)}</b>"
    if badge:
        result += f"  <code>{esc(badge)}</code>"
    if subtitle:
        result += f"\n<i>{esc(subtitle)}</i>"
    return result


def section_header(title: str) -> str:
    return f"\n<b>▸ {esc(title.upper())}</b>"


def kv_lines(pairs: Sequence[tuple[str, str]], *, quote: bool = False) -> str:
    rows = "\n".join(f"<b>{esc(k)}</b>  <code>{esc(v)}</code>" for k, v in pairs)
    return f"<blockquote>{rows}</blockquote>" if quote else rows


def callout(text: str, title: str | None = None) -> str:
    prefix = f"<b>{esc(title)}</b>\n" if title else ""
    return f"<blockquote>{prefix}{esc(text)}</blockquote>"


def mobile_table(headers: Sequence[str], rows: Sequence[Sequence[str]], *,
                 aligns: Sequence[str] | None = None, max_width: int = 34) -> str:
    """Fit cells before HTML escaping. Right-aligned columns have width priority."""
    n = len(headers)
    if not n or max_width < 1:
        raise ValueError("Need column headings and a positive width")
    aligns = aligns or ["left", *(["right"] * (n - 1))]
    data = [[_inline(cell) for cell in row] for row in (headers, *rows)]
    if len(aligns) != n or any(len(row) != n for row in data):
        raise ValueError("Table rows and alignments must match the headings")
    widths = [max(1, max(map(display_width, col))) for col in zip(*data)]
    space = " " if max_width >= 2 * n - 1 else ""
    budget = max_width - len(space) * (n - 1)
    # Keep a recognizable ticker when numbers also need shortening.
    for flexible in (True, False):
        while sum(widths) > budget:
            candidates = [i for i, w in enumerate(widths)
                          if (aligns[i] == "left" and w > 6) or (not flexible and w > 1)]
            if not candidates:
                break
            widest = max(candidates, key=widths.__getitem__)
            widths[widest] -= 1
    lines = [truncate_display(space.join(pad_display(cell, w, a)
                                        for cell, w, a in zip(row, widths, aligns)), max_width)
             for row in data]
    lines.insert(1, "─" * display_width(lines[0]))
    return "<pre>" + esc("\n".join(lines)) + "</pre>"


def card_list(items: Sequence[dict]) -> list[str]:
    """Cards accept symbol, side, primary, secondary, details (label/value pairs), and badge.

    Raw ticker-state fields are also accepted. Extra detail pairs go on a new
    line when needed so no financial figure is silently dropped.
    """
    cards = []
    for item in items:
        weight = item.get("target_weight", item.get("weight"))
        dot = side_dot(item.get("side", weight))
        coin = clean_coin(item.get("symbol", item.get("coin", "")))
        primary = item.get("primary", fmt_pct(weight, decimals=2))
        secondary = item.get("secondary", fmt_money(item.get("target_notional", item.get("notional")), compact=True))
        first = f"{dot} <b>{esc(coin)}</b>  <code>{esc(truncate_display(_inline(primary), 10))}</code>"
        if secondary:
            first += f" · <code>{esc(truncate_display(_inline(secondary), 8))}</code>"
        lines = [first]
        details = item.get("details")
        if details is None:
            details = [(k, v) for k, v in (
                ("TS", fmt_num(item.get("ts_forecast", item.get("ts")), decimals=1)),
                ("XS", fmt_pct(item.get("rank", item.get("xs")), signed=False, decimals=0)),
                ("SR", fmt_num(item.get("standalone_sr", item.get("sr")), decimals=1)),
            ) if v != "—"]
        if isinstance(details, dict):
            details = details.items()
        line, used = "", 3
        for key, value in details:
            key = truncate_display(_inline(key), 10)
            value = truncate_display(_inline(value), 18)
            size = display_width(key + " " + value)
            if line and used + 3 + size > 34:
                lines.append("   " + line)
                line, used = "", 3
            used += size + (3 if line else 0)
            line += (" · " if line else "") + f"{esc(key)} <code>{esc(value)}</code>"
        badge = truncate_display(_inline(item.get("badge", "")), 6)
        if badge and used + 1 + display_width(badge) <= 34:
            line += " " + esc(badge)
        if line:
            lines.append("   " + line)
        cards.append("\n".join(lines))
    return cards


# Only split oversized blocks. Never break a tag or entity, and reopen the
# active formatting on the next page (including attributes on links/code).
_TOKEN = re.compile(r"<(/?)([\w-]+)[^>]*>|&(?:#\d+|#x[\da-fA-F]+|\w+);|.", re.S)


def _split_html(block: str, limit: int) -> list[str]:
    stack, chunks = [], []
    current = closing = ""
    for match in _TOKEN.finditer(block):
        token = match[0]
        opening = match[2] and not match[1]
        extra = f"</{match[2]}>" if opening else ""
        if match[1]:
            if not stack or stack[-1][0] != token:
                raise ValueError("Unbalanced HTML block")
            stack.pop()
            closing = closing[len(token):]
        if len(current) + len(token) + len(extra) + len(closing) > limit:
            chunks.append(current + closing)
            current = "".join(start for _, start in stack)
            if len(current + token + extra + closing) > limit:
                raise ValueError("Formatting exceeds page budget")
        if opening:
            stack.append((extra, token))
            closing = extra + closing
        current += token
    if stack:
        raise ValueError("Unbalanced HTML block")
    if current:
        chunks.append(current)
    return chunks


def _pages(header: str, blocks: Sequence[str], limit: int) -> list[str]:
    budget = limit - len(header) - bool(header)
    if budget <= 0:
        raise ValueError("Header exceeds page budget")
    pages, page = [], header
    for block in blocks:
        for part in ([block] if len(block) <= budget else _split_html(block, budget)):
            if len(page) + bool(page) + len(part) > limit:
                pages.append(page)
                page = header
            page += ("\n" if page else "") + part
    if page:
        pages.append(page)
    return pages


def paginate_html(header: str, blocks: Sequence[str], *, max_chars: int = 3950,
                  show_page_footer: bool = True) -> list[str]:
    """Repeat a balanced HTML header and pack independent balanced blocks."""
    limit = min(4096, max_chars)
    pages = _pages(header, blocks, limit)
    if show_page_footer and len(pages) > 1:
        digits = len(str(len(pages)))
        while True:
            pages = _pages(header, blocks, limit - len("\n<i> / </i>") - 2 * digits)
            if len(str(len(pages))) <= digits:
                break
            digits += 1
        pages = [f"{page}\n<i>{i} / {len(pages)}</i>" for i, page in enumerate(pages, 1)]
    return pages


def paginate_pre_sections(header: str, sections: Sequence[tuple[str, list[str]]], *,
                          max_chars: int = 3950) -> list[str]:
    """Section titles and table lines are raw text. Repeat the heading and rule."""
    limit = min(max_chars, 4096)
    budget = limit - len(header) - bool(header)
    blocks = []
    for title, lines in sections:
        if not lines:
            continue
        n = 2 if len(lines) > 1 and re.fullmatch(r"[-─━ ]+", lines[1]) else 1
        prefix = f"<b>{esc(title)}</b>\n<pre>" + esc("\n".join(lines[:n]))
        available = budget - len(prefix) - len("</pre>") - 1
        if available < 1:
            raise ValueError("Section header exceeds page budget")
        block = prefix
        for line in lines[n:]:
            row = esc(line)
            for part in ([row] if len(row) <= available else _split_html(row, available)):
                if len(block) + 1 + len(part) + len("</pre>") > budget:
                    blocks.append(block + "</pre>")
                    block = prefix
                block += "\n" + part
        blocks.append(block + "</pre>")
    return _pages(header, blocks, limit)


# Normal callbacks survive restarts. Unusually long symbols use bounded,
# process-local references so truncation cannot select a different instrument.
_CALLBACKS: OrderedDict[str, tuple[str, ...]] = OrderedDict()
_CALLBACK_LOCK = Lock()


def encode_cb(action: str, *parts: str) -> str:
    fields = (action, *map(str, parts))
    if not action:
        raise ValueError("Missing callback action")
    data = ":".join(fields)
    if len(data.encode()) <= 64 and ":" not in action and not action.startswith("~") and all(":" not in p for p in fields):
        return data
    with _CALLBACK_LOCK:
        token = "~" + secrets.token_urlsafe(12)
        _CALLBACKS[token] = fields
        if len(_CALLBACKS) > 2048:
            _CALLBACKS.popitem(last=False)
    return token


def decode_cb(data: str) -> tuple[str, list[str]]:
    if not data or len(data.encode()) > 64:
        raise ValueError("Invalid callback length")
    if data.startswith("~"):
        with _CALLBACK_LOCK:
            if data not in _CALLBACKS:
                raise ValueError("Expired callback")
            action, *parts = _CALLBACKS[data]
    else:
        action, *parts = data.split(":")
    if not action:
        raise ValueError("Missing callback action")
    return action, parts


def _keyboard(buttons, active=None) -> InlineKeyboardMarkup:
    keys = [InlineKeyboardButton(("✓ " if active and active in (action, *args) else "") + title,
                                 callback_data=encode_cb(action, *args))
            for title, action, *args in buttons]
    return InlineKeyboardMarkup([keys[i:i+2] for i in range(0, len(keys), 2)])


def ticker_keyboard(symbol: str, *, active_tab: str | None = None) -> InlineKeyboardMarkup:
    return _keyboard([(label, action, symbol) for label, action in (
        ("Why this position?", "why"), ("Forecast speeds", "speeds"),
        ("Performance", "perf"), ("Contribution", "attr"),
        ("Cost eligibility", "elig"), ("Risk", "risk"),
        ("Historical replay", "replay"), ("View chart", "chart"))], active_tab)


def today_keyboard() -> InlineKeyboardMarkup:
    return _keyboard([("Portfolio", "portfolio"), ("Rebalance", "rebalance"),
                      ("Sleeves", "sleeves"), ("Regime", "regime"),
                      ("Conflicts", "conflicts"), ("Attribution 30d", "attr", "30d"),
                      ("Forward", "forward"), ("Help", "help")])


def help_keyboard() -> InlineKeyboardMarkup:
    return _keyboard([("Today Briefing", "today"), ("Portfolio", "portfolio"),
                      ("Regime", "regime"), ("Conflicts", "conflicts"),
                      ("Learn Strategy A", "learn")])


def learn_keyboard() -> InlineKeyboardMarkup:
    return _keyboard([("TS Trend", "learn", "ts"), ("XS Relative", "learn", "xs"),
                      ("Buffering", "learn", "buffer"), ("FDM & Speeds", "learn", "speeds"),
                      ("Isolated Pairs", "learn", "pairs")])


def portfolio_keyboard(unit: str = "share") -> InlineKeyboardMarkup:
    return _keyboard([("USD", "portfolio", "usd"), ("Share", "portfolio", "share"),
                      ("Rebalance", "rebalance"), ("Sleeves", "sleeves"),
                      ("Conflicts", "conflicts"), ("Diversification", "diversification")], unit.lower())


def attribution_keyboard(days_label: str = "30d") -> InlineKeyboardMarkup:
    return _keyboard([(label, "attr", mode, days_label) for label, mode in (
        ("Tickers", "ticker"), ("Sectors", "sector"), ("Strategy", "strategy"), ("Drawdown", "drawdown"))])
