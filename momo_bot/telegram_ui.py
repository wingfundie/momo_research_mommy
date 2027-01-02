"""Small Telegram HTML building blocks. Pass raw text except to paginate_html."""
from __future__ import annotations

import hashlib
import html
import logging
import math
import re
import secrets
import unicodedata
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from threading import Lock
from typing import Any

from telegram import InlineKeyboardButton, InlineKeyboardMarkup
from telegram.constants import ParseMode

from momo_bot.config import settings


logger = logging.getLogger(__name__)
DASH_RICH = "–"
DASH_ASCII = "-"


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


def _fixed(val: Any, decimals: int, signed: bool, ascii_only: bool) -> str:
    value = _number(val)
    if value is None:
        return DASH_ASCII if ascii_only else DASH_RICH
    if round(value, decimals) == 0:
        return f"{0:.{decimals}f}"
    return f"{value:{'+' if signed else ''}.{decimals}f}"


def fmt_signed(val, decimals=1, *, ascii_only=False) -> str:
    """Signed positions, trades and changes, in the caller's chosen units."""
    return _fixed(val, decimals, True, ascii_only)


def fmt_plain(val, decimals=1, *, ascii_only=False) -> str:
    return _fixed(val, decimals, False, ascii_only)


def fmt_dollars(val, *, signed=False, ascii_only=False) -> str:
    value = _number(val)
    if value is None:
        return DASH_ASCII if ascii_only else DASH_RICH
    if round(value) == 0:
        return "$0"
    sign = "-" if value < 0 else "+" if signed else ""
    amount = abs(value)
    for suffix in ("", "k", "m", "b", "t"):
        rounded = round(amount, 1 if suffix else 0)
        if rounded < 1000 or suffix == "t":
            return f"{sign}${rounded:.1f}".removesuffix(".0") + suffix
        amount /= 1000


def fmt_short_date(ts, *, include_year=False) -> str:
    try:
        day = date.fromisoformat(str(ts)[:10])
    except ValueError:
        return DASH_RICH
    month = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()[day.month - 1]
    return f"{day.day} {month}" + (f" {day:%y}" if include_year else "")


def _ascii_text(value: Any) -> str:
    text = _inline(value).translate(str.maketrans("–—−·", "---/"))
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    printable = "".join(c for c in folded if c.isprintable()).strip()
    if printable or not text:
        return printable
    return "SYM-" + hashlib.sha1(text.encode()).hexdigest()[:4].upper()


def ascii_coin(symbol: str, max_width: int = 8) -> str:
    raw = re.sub("USDT$", "", _inline(symbol), flags=re.I)
    return _ascii_text(raw)[:max(0, max_width)]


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
    lines = _table_lines(headers, rows, aligns, max_width)
    return "<pre>" + esc("\n".join(lines)) + "</pre>"


def _table_lines(headers, rows, aligns, max_width, *, ascii_only=False) -> list[str]:
    n = len(headers)
    if not n or max_width < 1:
        raise ValueError("Need column headings and a positive width")
    aligns = aligns or ["left", *(["right"] * (n - 1))]
    normalize = _ascii_text if ascii_only else _inline
    data = [[normalize(cell) for cell in row] for row in (headers, *rows)]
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
    if ascii_only:
        lines = [line.replace("…", "~") for line in lines]
    lines.insert(1, ("-" if ascii_only else "─") * display_width(lines[0]))
    return lines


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


@dataclass(frozen=True)
class ButtonSpec:
    label: str
    action: str
    args: tuple[str, ...] = ()
    style: str | None = None

    def __post_init__(self):
        if self.style not in (None, "primary", "success", "danger"):
            raise ValueError("Unknown Telegram button style")


@dataclass(frozen=True)
class TableBlock:
    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    aligns: tuple[str, ...] = ()
    caption: str | None = None
    highlight_row: int | None = None
    highlight_cell: tuple[int, int] | None = None
    striped: bool = True
    compact: bool = True
    max_rows: int = 12
    overflow_summary: str | None = None
    ascii_rows: tuple[tuple[str, ...], ...] | None = None

    def __post_init__(self):
        n = len(self.headers)
        if not 1 <= n <= 5 or self.max_rows < 1:
            raise ValueError("Expected 1–5 columns and a positive row limit")
        if not self.aligns:
            object.__setattr__(self, "aligns", ("left",) + ("right",) * (n - 1))
        if len(self.aligns) != n or any(a not in ("left", "center", "right") for a in self.aligns):
            raise ValueError("Invalid column alignments")
        if any(len(row) != n for row in self.rows):
            raise ValueError("Table rows must match the headings")
        if self.ascii_rows is not None and (
            len(self.ascii_rows) != len(self.rows) or any(len(row) != n for row in self.ascii_rows)
        ):
            raise ValueError("ASCII rows must match the rich table")
        if self.highlight_row is not None:
            if self.highlight_cell is not None or not 0 <= self.highlight_row < len(self.rows):
                raise ValueError("Highlight one valid row or one cell")
        if self.highlight_cell is not None:
            row, col = self.highlight_cell
            if not (0 <= row < len(self.rows) and 0 <= col < n):
                raise ValueError("Highlight cell is outside the table")


@dataclass(frozen=True)
class DetailSection:
    summary: str
    paragraphs: tuple[str, ...] = ()
    table: TableBlock | None = None


def _validate_buttons(buttons: Sequence[ButtonSpec]) -> None:
    if len(buttons) > 4:
        raise ValueError("At most four report buttons are allowed")
    if sum(b.style == "primary" for b in buttons) > 1:
        raise ValueError("At most one primary button is allowed")


@dataclass(frozen=True)
class Report:
    takeaway: str
    context: str = ""
    paragraphs: tuple[str, ...] = ()
    tables: tuple[TableBlock, ...] = ()
    details: tuple[DetailSection, ...] = ()
    footer: str = ""
    buttons: tuple[ButtonSpec, ...] = ()

    def __post_init__(self):
        _validate_buttons(self.buttons)
        if any(b.style == "danger" for b in self.buttons):
            raise ValueError("Read-only reports cannot use danger buttons")


def build_report_keyboard(buttons: Sequence[ButtonSpec]) -> InlineKeyboardMarkup | None:
    _validate_buttons(buttons)
    if not buttons:
        return None
    keys = [
        InlineKeyboardButton(b.label, callback_data=encode_cb(b.action, *b.args),
                             api_kwargs={"style": b.style} if b.style else None)
        for b in buttons
    ]
    return InlineKeyboardMarkup([keys[i:i + 2] for i in range(0, len(keys), 2)])


def _rich_row(table: TableBlock, index: int | None = None) -> str:
    tag = "th" if index is None else "td"
    row = table.headers if index is None else table.rows[index]
    cells = []
    for col, (value, align) in enumerate(zip(row, table.aligns)):
        attr = "" if align == "left" else f' align="{align}"'
        text = esc(value)
        if index is not None and (index == table.highlight_row or (index, col) == table.highlight_cell):
            text = f"<b>{text}</b>"
        cells.append(f"<{tag}{attr}>{text}</{tag}>")
    return "<tr>" + "".join(cells) + "</tr>"


_RICH_BYTES = 32768
_RICH_BLOCKS = 420  # Leave room for Telegram's internal block accounting.
_BLOCK_TAG = re.compile(r"<(?:h3|p|footer|details|summary|table|tr)\b")


def render_rich_html(report: Report) -> str:
    """Reserve labels, headers, omission notes and footer before allocating rows."""
    parts = [f"<h3>{esc(_inline(report.takeaway))}</h3>"]
    visible, collapsed = [], []

    def add_table(table: TableBlock, start: int, stop: int, *, hidden: bool) -> None:
        attrs = (" striped" if table.striped else "") + (" compact" if table.compact else "")
        parts.append(f"<table{attrs}>" + _rich_row(table))
        slots = collapsed if hidden else visible
        slots.append((len(parts), table, start, stop))
        parts.append("</table>" + (f"<p>…and {stop - start} more</p>" if stop > start else ""))

    if report.context:
        parts.append(f"<p>{esc(report.context)}</p>")
    parts.extend(f"<p>{esc(p)}</p>" for p in report.paragraphs)
    for table in report.tables:
        if table.caption:
            parts.append(f"<p>{esc(table.caption)}</p>")
        total = len(table.rows)
        add_table(table, 0, min(total, table.max_rows), hidden=False)
        if total > table.max_rows:
            summary = table.overflow_summary or f"Show all {total} rows"
            parts.append(f"<details><summary>{esc(summary)}</summary>")
            add_table(table, table.max_rows, total, hidden=True)
            parts.append("</details>")
    for detail in report.details:
        parts.append(f"<details><summary>{esc(detail.summary)}</summary>")
        parts.extend(f"<p>{esc(p)}</p>" for p in detail.paragraphs)
        if detail.table:
            if detail.table.caption:
                parts.append(f"<p>{esc(detail.table.caption)}</p>")
            add_table(detail.table, 0, len(detail.table.rows), hidden=True)
        parts.append("</details>")
    if report.footer:
        parts.append(f"<footer>{esc(report.footer)}</footer>")

    skeleton = "".join(parts)
    remaining = _RICH_BYTES - len(skeleton.encode())
    blocks = _RICH_BLOCKS - len(_BLOCK_TAG.findall(skeleton))
    if remaining < 0 or blocks < 0:
        raise ValueError("Rich report text exceeds Telegram limits")
    for slot, table, start, stop in visible + collapsed:
        rows = []
        for index in range(start, stop):
            row = _rich_row(table, index)
            size = len(row.encode())
            if blocks == 0 or size > remaining:
                break
            rows.append(row)
            remaining -= size
            blocks -= 1
        missing = stop - start - len(rows)
        note = f"<p>…and {missing} more</p>" if missing else ""
        parts[slot] = "".join(rows) + "</table>" + note
    return "".join(parts)


def _fallback_table(table: TableBlock, width: int, limit: int) -> list[str]:
    rows = table.ascii_rows if table.ascii_rows is not None else table.rows
    lines = _table_lines(table.headers, rows[:table.max_rows], table.aligns, width, ascii_only=True)
    blocks = [esc(table.caption)] if table.caption else []
    heading = "<pre>" + esc("\n".join(lines[:2]))
    block = heading
    for line in lines[2:]:
        row = "\n" + esc(line)
        if block != heading and len(block + row + "</pre>") > limit:
            blocks.append(block + "</pre>")
            block = heading
        block += row
    blocks.append(block + "</pre>")
    if len(rows) > table.max_rows:
        blocks.append(f"Showing {table.max_rows} of {len(rows)}")
    return blocks


def render_fallback_pages(report: Report, *, max_width: int = 34, max_chars: int = 3950,
                          include_details: bool = False) -> list[str]:
    """Standard Telegram HTML. Only the takeaway uses emphasis."""
    width, limit = min(34, max_width), min(4096, max_chars)
    blocks = [f"<b>{esc(_inline(report.takeaway))}</b>"]
    if report.context:
        blocks.append(esc(report.context))
    blocks.extend(map(esc, report.paragraphs))
    for table in report.tables:
        blocks.extend(_fallback_table(table, width, limit))
    if include_details:
        for detail in report.details:
            blocks.append(esc(detail.summary))
            blocks.extend(map(esc, detail.paragraphs))
            if detail.table:
                blocks.extend(_fallback_table(detail.table, width, limit))
    if report.footer:
        blocks.append(esc(report.footer))
    return _pages("", blocks, limit)


def _with_show_all(buttons: Sequence[ButtonSpec], extra: ButtonSpec) -> list[ButtonSpec]:
    if extra.style == "danger":
        raise ValueError("Read-only reports cannot use danger buttons")
    # Keep the primary action and replace the last secondary action when full.
    keys = [b for b in buttons if (b.action, b.args) != (extra.action, extra.args)]
    if extra.style == "primary":
        keys = [b for b in keys if b.style != "primary"]
    if len(keys) == 4:
        keys.pop(-2 if keys[-1].style == "primary" else -1)
    return [*keys, extra]


async def send_report(update, report: Report, *, prefer_rich: bool | None = None,
                      show_all_button: ButtonSpec | None = None) -> str:
    """Send a rich report when supported, otherwise reply with standard HTML."""
    use_rich = settings.telegram_rich_messages if prefer_rich is None else prefer_rich
    keyboard = build_report_keyboard(report.buttons)
    message = getattr(update, "message", None) or update.effective_message
    if use_rich:
        try:
            bot = getattr(message, "get_bot", lambda: None)() or getattr(update, "get_bot", lambda: None)()
            chat_id = getattr(getattr(update, "effective_chat", None), "id", None)
            if chat_id is None:
                chat_id = getattr(getattr(message, "chat", None), "id", None)
            if chat_id is not None and callable(getattr(bot, "do_api_request", None)):
                await bot.do_api_request("sendRichMessage", api_kwargs={
                    "chat_id": chat_id,
                    "rich_message": {"html": render_rich_html(report)},
                    "reply_markup": keyboard,
                })
                return "rich"
        except Exception as exc:
            logger.warning("Rich report failed (%s), sending standard HTML", type(exc).__name__)

    if show_all_button and any(len(t.rows) > t.max_rows for t in report.tables):
        keyboard = build_report_keyboard(_with_show_all(report.buttons, show_all_button))
    pages = render_fallback_pages(report)
    for i, page in enumerate(pages, 1):
        await message.reply_text(page, parse_mode=ParseMode.HTML,
                                 reply_markup=keyboard if i == len(pages) else None)
    return "fallback"
