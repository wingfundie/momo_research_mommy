"""Build the crypto momentum research report as one offline HTML file.

    python build_report.py                                   the real page
    python build_report.py --content DIR --out FILE.html     another content folder, another output file

Inputs: content/*.md in name order, figures/, data/verified_metrics.json, data/report_tables.md and
data/extra_checks.json. Output: the page and manifest.json beside it.

Markdown accepted: ## and ### headings with {nav:Label}, paragraphs, bullet and numbered lists, pipe tables under
{{table:Title|Units}}, {{figure:figNN|Caption}}, {{pipeline}}, {{metrics}}, {{scorecard}}, > [!MECHANISM|CONTEXT|TAKEAWAY]
callouts and [n] citations. All format errors are listed together and nothing is written until they are fixed.

The look comes from scripts/report_theme/report.css in the project, then report_page.css beside this script.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.metadata
import json
import platform
import re
import struct
import sys
from collections import Counter
from datetime import date
from html import escape, unescape
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent
PROJECT = REPORT.parents[1]
sys.path.insert(0, str(PROJECT / "scripts/report_theme"))
import report_theme as theme  # noqa: E402

METRICS, TABLES, CHECKS = (REPORT / "data" / name for name in ("verified_metrics.json", "report_tables.md", "extra_checks.json"))
STYLE, SCRIPT = HERE / "report_page.css", HERE / "report_page.js"
PAGE = REPORT / "crypto_momentum_comprehensive_report.html"
PAGE_TITLE = "Crypto momentum backtests: research report"
THREE = "three_sleeve_xs_ts_sym_pairs"

BOOKS = [  # Scorecard order and plain names
    (THREE, "Three-sleeve book"), ("two_sleeve_xs_ts_sym", "Two-sleeve book"),
    ("three_sleeve_xs_ts_asym_pairs", "Three-sleeve book with half-size shorts"),
    ("two_sleeve_xs_ts_asym", "Two-sleeve book with half-size shorts"),
    ("xs_only", "Cross-sectional sleeve (XS)"), ("ts_sym_only", "Trend and breakout sleeve (TS/BO)"),
    ("ts_asym_carry_only", "Trend and breakout sleeve with half-size shorts"), ("pairs_only", "Pairs sleeve"),
    ("pairs_ewmac_no28_reference", "Pairs, trend rules only (reference)"), ("btc_buy_hold", "Bitcoin buy and hold")]

NAMES = [  # Plain name, internal code, meaning
    ("Three-sleeve book", THREE, "XS, TS/BO and pairs at equal risk"),
    ("Two-sleeve book", "two_sleeve_xs_ts_sym", "XS and TS/BO at equal risk"),
    ("Cross-sectional sleeve (XS)", "xs_only", "Half trend-rank book, half breakout-rank book, both dollar-neutral with the 25% buffer"),
    ("Trend and breakout sleeve (TS/BO)", "ts_sym_only", "Half EWMAC trend book, half breakout book"),
    ("Trend and breakout sleeve with half-size shorts", "ts_asym_carry_only", "Half-size shorts plus the carry filter"),
    ("Pairs sleeve", "pairs_only", "Trend and breakout blend on five BTC ratios, dollar-neutral"),
    ("Three-sleeve book with half-size shorts", "three_sleeve_xs_ts_asym_pairs", "Three sleeves, using the half-size-shorts version of TS/BO"),
    ("Pairs, trend rules only (reference)", "pairs_ewmac_no28_reference", "Comparison book, not part of the portfolio"),
    ("Bitcoin buy and hold", "btc_buy_hold", "Benchmark"),
    ("v2 (no gold)", "v2", "Earlier build"),
    ("v2 with PAXG", "v2_paxg", "v2 with the gold token PAXG allowed in"),
    ("v3 (current build)", "v3", "v2 with PAXG plus the corrected cost filter"),
    ("Today's top 100 list, or static list", "repaired_static", "Today's large coins applied to all of history"),
    ("Point-in-time universe", "pit_universe_10m", "Coins that were tradable at the time"),
    ("2022 to 2023", "pre_val_2022_2023", "Window"),
    ("2024 to 2025", "val_2024_2025", "Window"),
    ("January to 20 September 2026", "holdout_2026_sep", "Window"),
    ("21 September to 20 December 2026", "prosp_oos_sep_dec", "Window"),
    ("Average of the top three", "regularized_top3", "Walk-forward choice"),
    ("Best training Sharpe", "raw_argmax", "Walk-forward choice"),
    ("Fixed rule", "fixed_zero_opt", "Nothing chosen from past results"),
    ("Rebalance daily", "daily_unbuffered", "Turnover control"),
    ("5-day smoothing", "target_ema_5d", "Turnover control"),
    ("25% buffer", "carver_buffer_25pct", "Turnover control: trade only to the edge of a band, a quarter of a typical position wide each side")]

LABELS = [  # Short names drawn on the charts
    ("XS", "Cross-sectional sleeve, which ranks coins against each other"),
    ("TS/BO", "Trend and breakout sleeve, which follows each coin's own history"),
    ("2-Sleeve", "XS and TS/BO combined"),
    ("3-Sleeve", "XS, TS/BO and pairs combined"),
    ("Sym, Symmetric", "Full-size shorts"),
    ("Asym, Asym + Carry", "Half-size shorts with the carry filter, which halves positions that are costly to fund"),
    ("Long-Only", "No shorts"),
    ("BTC-Gated", "Shorts only while Bitcoin trends down"),
    ("DN", "Dollar-neutral, with equal dollars long and short"),
    ("BN", "Beta-neutral, sized so Bitcoin moves cancel"),
    ("Daily", "Rebalances to the target every day"),
    ("5-Day EMA", "Smooths the target over five days"),
    ("25% Buffer", "Trades only to the edge of a band around the target"),
    ("All 5, Breakout 5", "All five speeds of the rule, equally weighted"),
    ("No 2/8", "Leaves out the fastest trend rule"),
    ("Slow 3", "The three slowest trend rules"),
    ("EWMAC Mid", "Two trend rules, 4 against 16 days and 8 against 32"),
    ("Breakout Mid, Mid 3", "The 10, 20 and 40-day ranges"),
    ("IC-20", "Weights each speed by how well it ranked 20-day returns in the past"),
    ("Divergent Blend", "Half trend rules, half breakout rules"),
    ("Raw Argmax", "Holds the book with the best past Sharpe"),
    ("Regularized Top-3", "Averages three books, chosen with penalties for instability and turnover"),
    ("Fixed Zero-Opt", "Never chooses from past results"),
    ("Repaired Static Top-100", "The static list"),
    ("Point-in-time 10M", "The monthly list, with its $10 million volume floor"),
    ("Naive Separate", "Each sleeve trades alone"),
    ("Crossed Netted", "Opposite trades between sleeves are offset first")]

PIPELINE = [
    ("Price history", "Daily closes known so far, dead coins included."),
    ("Monthly membership", "Up to 100 liquid coins, reset on the first of each month."),
    ("Forecast", "Each rule scores a coin from -20 to +20."),
    ("Sleeve weights", "Scores become positions. Small gaps to target are left alone."),
    ("Equal-risk blend", "Scaled to 15% volatility, gross capped at twice equity."),
    ("Netted trades", "Sleeves offset each other. The rest fills at the next open."),
    ("Costs and funding", "0.05% fee and 0.05% slippage per side, then funding.")]

ALT = {  # The title inside each image, then what the chart shows
    "fig01": ("Today's Top-100 list overstates equal-weight returns in every year since 2021",
              "Left, a line chart of active contracts and cumulative delistings, 2020 to 2026. Right, bars of yearly "
              "equal-weight return for the point-in-time and static lists."),
    "fig02": ("Point-in-time membership lowers all 9 ranking tests and raises 4 of 5 trend tests",
              "Dot pairs compare net Sharpe on the point-in-time and static lists for six ranking books, two trend and breakout books "
              "and six walk-forward choices."),
    "fig03": ("Most of the gain from $1.66 to $1.84 comes from the cost-filter fix, not gold",
              "Growth of one dollar for the v2 and v3 books and Bitcoin, 2022 to 2026, with drawdowns below."),
    "fig04": ("Sleeve correlations of 0.28 to 0.48 lift combined Sharpe to 0.75, above any single sleeve",
              "Left, growth of one dollar for each sleeve and the three-sleeve book. Right, a grid of daily return correlations, Bitcoin included."),
    "fig05": ("Leadership rotates: no sleeve ranks first in more than two of five calendar years",
              "Two colored grids of net Sharpe, by research window for eight books and by calendar year for five."),
    "fig06": ("The 25% buffer leads all dollar-neutral families, and funding adds 7 to 15% of equity",
              "Left, net Sharpe for three turnover controls by signal family. Right, the parts of the return with the 25% buffer."),
    "fig07": ("Scaling shorts down lowers Sharpe, and picking the best backtest scores -0.03 out of sample",
              "Left, net Sharpe and maximum drawdown by size of short positions. Right, net Sharpe by year for three ways of choosing a rule."),
    "fig08": ("Beta-neutral pairs lose in all 36 variants, and only ZEC/BTC profits in the original book",
              "Left, dots of net Sharpe for 72 pair variants. Right, profit by pair in the original book, and the book against the rescaled sleeve."),
    "fig09": ("The cost-filter fix adds 0.11 of Sharpe to the 3-sleeve book, while gold adds 0.01",
              "Left, change in net Sharpe with 95% intervals by book. Right, gold inside the three-sleeve book from July 2025."),
    "fig10": ("Combined books keep a 0.27 to 0.30 Sharpe at 25 bps, and netting saves 11 to 12% of turnover",
              "Left, net Sharpe falling as slippage rises, by book. Right, annual turnover before and after netting across sleeves."),
    "fig11": ("First-half Sharpe does not predict second-half Sharpe for individual contracts",
              "Left, the spread of single-coin Sharpe ratios. Right, a scatter of 64 contracts, first half against second half."),
    "fig12": ("ZEC and BTC lead ticker P&L, and 81 of 90 trend forecasts are negative on 22 December",
              "Left, the ten largest contributors and ten largest detractors. Right, trend forecasts for 90 contracts."),
    "fig13": ("The three-sleeve book took 695 days from peak to recovery and made money in 38 of 60 months",
              "Above, drawdown of the three-sleeve book and of Bitcoin, 2022 to 2026. Below, a grid of monthly net returns by year."),
    "fig14": ("Without ZEC/BTC the three-sleeve Sharpe falls from 0.75 to 0.58, below a book with no pairs",
              "Left, net Sharpe, change and drawdown with all five pairs, with none, and with each pair left out. "
              "Right, bars of profit by pair in the original book and the rescaled sleeve.")}

errors: list[str] = []


# Text

def minus(text):
    """True minus before a number. Dates, ranges, words and exponents have a letter or digit before the hyphen."""
    return re.sub(r"(?<![\w.,)\]%\-\u2013\u2212])-(?=\$?\.?\d)", "\u2212", text)


def inline(text, cite=False):
    """Escaped HTML for one run of Markdown text. Code and links are set aside so nothing rewrites them."""
    kept = []

    def keep(html):
        kept.append(html)
        return f"\0{len(kept) - 1}\0"

    def link(url, label):
        return keep(f'<a href="{escape(url)}" rel="noopener">{escape(label)}</a>')

    def cites(match):
        links = [f'<a href="#source-{n}" aria-label="Source {n}">{n}</a>' for n in re.findall(r"\d+", match[1])]
        return keep(f'<span class="cite">[{", ".join(links)}]</span>')

    text = re.sub(r"`([^`]+)`", lambda m: keep(f"<code>{escape(m[1])}</code>"), text)
    text = re.sub(r"<(https?://[^>\s]+)>", lambda m: link(m[1], re.sub(r"^https?://(www\.)?", "", m[1])), text)
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", lambda m: link(m[2], m[1]), text)
    if cite:
        text = re.sub(r" ?\[(\d+(?:, ?\d+)*)\]", cites, text)
    text = minus(escape(text, quote=False))
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*\s][^*]*)\*", r"<em>\1</em>", text)
    if cite:
        text = re.sub(r"\bSection (\d+)\b", r'<a href="#section-\1">Section \1</a>', text)
    return re.sub(r"\0(\d+)\0", lambda m: kept[int(m[1])], text)


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


# Components

def numeric(cell):
    units = r"\b(to|of|days?)\b|(?<=\d)(e|x|pp|bps?|[kMB])\b"
    return bool(re.search(r"\d", cell)) and not re.search(r"[A-Za-z]", re.sub(units, "", cell))


def table_html(rows, *, title="", units="", align=None, highlight=None, cite=False):
    head, *body = rows
    align = align or [""] * len(head)
    kinds = []
    for j, column in enumerate(zip(*body)):
        filled = [c for c in column if c not in ("", "n/a", "-")]
        right = align[j] == "right" or j > 0 and sum(map(numeric, filled)) > .6 * len(filled)
        longest = max(map(len, column))
        kinds.append("num" if right else "text long" if longest > 60 else "text wrap" if longest > 26 else "text")

    def row(cells, tag, scope=""):
        return "".join(f'<{tag} class="{kind}"{scope}>{inline(cell, cite)}</{tag}>' for cell, kind in zip(cells, kinds))

    top = f'<p class="table-title"><strong>{inline(title)}</strong><span>{inline(units)}</span></p>' if title else ""
    label = f' role="region" aria-label="{escape(minus(title))}"' if title else ""
    lines = "".join(f'<tr{" class=highlight" if i == highlight else ""}>{row(r, "td")}</tr>' for i, r in enumerate(body))
    head = row(head, "th", ' scope="col"')
    return (f'<div class="table-block">{top}<div class="scroller"><div class="table-wrap" tabindex="0"{label}><table><thead><tr>{head}'
            f'</tr></thead><tbody>{lines}</tbody></table></div></div></div>')


def pipe_table(lines, where):
    """Rows and column alignment of a pipe table."""
    rows = [[c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", line.strip()[1:].removesuffix("|"))] for line in lines]
    if len(rows) < 3 or not all(re.fullmatch(r":?-+:?", c) for c in rows[1]):
        errors.append(f"{where}: a pipe table needs a header, a |---| line and at least one row")
    elif len({len(r) for r in rows}) > 1:
        errors.append(f"{where}: table rows have different numbers of cells")
    else:
        return [rows[0]] + rows[2:], ["right" if c.endswith(":") else "" for c in rows[1]]
    return None, None


def pipeline_html():
    steps = "".join(f"<li><strong>{name}</strong><span>{minus(text)}</span></li>" for name, text in PIPELINE)
    return f'<div class="pipeline"><p class="table-title"><strong>One simulated day, in order</strong></p><ol>{steps}</ol></div>'


def percent(x):
    return f"{100 * x:.1f}%"


def metrics_html(data):
    book = next(r for r in data["multi_sleeve"]["summary"] if r["strategy"] == THREE)
    rank = data["cross_sectional"]["comparison"]
    return '<div class="metrics">' + "".join([
        theme.metric("Net Sharpe, three-sleeve book", f"{book['net_sharpe']:.2f}",
                     f"Standard error {book['sharpe_se']:.2f}, {book['days']:,} days"),
        theme.metric("Compound return a year (CAGR)", percent(book["cagr"]),
                     f"At {percent(book['annual_volatility'])} volatility, after costs"),
        theme.metric("Maximum drawdown", minus(percent(book["max_drawdown"])),
                     f"{data['extra']['path'][THREE]['deepest']['days_from_peak']} days from peak to recovery"),
        theme.metric("Average cross-sectional Sharpe", f"{rank['mean_sharpe_static']:.2f} \u2192 {rank['mean_sharpe_pit']:.2f}",
                     "Today's coin list, then point in time")]) + "</div>"


def scorecard_html(data):
    summary, cost = ({r["strategy"]: r for r in data["multi_sleeve"][k]} for k in ("summary", "risk_and_cost"))
    if set(summary) != {key for key, _ in BOOKS}:
        errors.append("scorecard: the books in verified_metrics.json differ from the list in this script")
        return ""
    rows = [["Book", "Net Sharpe", "Standard error", "CAGR", "Volatility", "Maximum drawdown", "Turnover a year", "Break-even cost per side"]]
    for key, name in BOOKS:
        r, limit = summary[key], cost[key]["cost_per_side_that_ends_profit_bps"]
        rows.append([name, f"{r['net_sharpe']:.2f}", f"{r['sharpe_se']:.2f}", percent(r["cagr"]), percent(r["annual_volatility"]),
                     percent(r["max_drawdown"]), f"{r['annual_turnover']:.1f}x", "n/a" if limit is None else f"{limit:.1f} bps"])
    return table_html(rows, title="All nine strategy books and Bitcoin", highlight=0, align=[""] + ["right"] * 7,
                      units="1 January 2022 to 20 December 2026, after costs and funding. Turnover is a multiple of equity. "
                            "The study charges 10 bps per side.")


def figure_html(key, caption, number, where):
    files = sorted((REPORT / "figures").glob(f"{key}_*.png"))
    if len(files) != 1 or key not in ALT:
        errors.append(f"{where}: figure {key} is missing")
        return ""
    raw = files[0].read_bytes()
    width, height = struct.unpack(">II", raw[16:24])  # From the PNG header
    alt = escape(minus(". ".join(ALT[key])))
    return (f'<figure id="figure-{number}"><div class="scroller"><div class="chart-scroll">'
            '<button type="button" class="zoom" aria-haspopup="dialog">'
            f'<img src="data:image/png;base64,{base64.b64encode(raw).decode()}" width="{width}" height="{height}" alt="{alt}">'
            f'</button></div></div><figcaption><span><strong>Figure {number}.</strong> {inline(caption, True)}</span>'
            '<span class="hint" aria-hidden="true"><span>Click to enlarge</span><span>Swipe sideways, or tap to enlarge</span></span>'
            '</figcaption></figure>')


# Markdown to sections

class Page:
    def __init__(self, data):
        self.data, self.nav, self.html, self.figures = data, [], [], []
        self.id = None  # Id of the open section

    def close(self):
        if self.id:
            self.html.append("</section>")
        self.id = None

    def section(self, title, label, where):
        self.close()
        number = re.match(r"(\d+)\. ", title)
        self.id = f"section-{number[1]}" if number else slug(label or title)
        if label:
            self.nav.append((self.id, label, number[1] if number else ""))
        else:
            errors.append(f"{where}: section without a {{nav:...}} label")
        self.html.append(f'<section id="{self.id}"><h2>{inline(title)}</h2>')

    def placeholder(self, line, lines, i, where):
        """HTML for a {{...}} line, and the index of the next unread line."""
        name, _, rest = line[2:-2].partition(":")
        first, _, second = (part.strip() for part in rest.partition("|"))
        blocks = {"pipeline": lambda _: pipeline_html(), "metrics": metrics_html, "scorecard": scorecard_html}
        if name in blocks and not rest:
            return blocks[name](self.data), i
        if name == "figure":
            if first in self.figures:
                errors.append(f"{where}: figure {first} is used twice")
            if not second:
                errors.append(f"{where}: figure {first} has no caption")
            self.figures.append(first)
            return figure_html(first, second, len(self.figures), where), i
        if name == "table":
            while i < len(lines) and not lines[i].strip():
                i += 1
            start = i
            while i < len(lines) and lines[i].startswith("|"):
                i += 1
            if i == start:
                errors.append(f"{where}: table line without a table below it")
                return "", i
            rows, align = pipe_table(lines[start:i], where)
            if rows and (len(rows) > 9 or len(rows[0]) > 7):
                print(f"note: {where}: table has {len(rows) - 1} rows and {len(rows[0])} columns, the brief allows 8 and 7")
            return table_html(rows, title=first, units=second, align=align, cite=True) if rows else "", i
        errors.append(f"{where}: unknown placeholder {line}")
        return "", i

    def add(self, path):
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        sources, summary = path.stem.endswith("sources"), path.name == "00_summary.md"
        i, last = 0, ""  # last is the kind of the previous block, used to spot the standfirst and the takeaways
        if summary and lines and lines[0].strip() == "---" and "---" in lines[1:]:
            i = lines.index("---", 1) + 1
        while i < len(lines):
            line, where = lines[i].rstrip(), f"{path.name} line {i + 1}"
            i += 1
            if not line:
                continue
            if heading := re.fullmatch(r"(#{2,3}) (.+?)(?: *\{nav:([^}]+)\})?", line):
                if len(heading[1]) == 2:
                    self.section(heading[2], heading[3], where)
                    last = "h2"
                else:
                    self.html.append(f'<h3 id="{self.id or "top"}-{slug(heading[2])}">{inline(heading[2])}</h3>')
                    last = "h3"
                continue
            if not self.id:
                self.id = "opening"
                self.html.append(f'<section id="{self.id}">')
            if re.fullmatch(r"\{\{.*\}\}", line):
                html, i = self.placeholder(line, lines, i, where)
                self.html.append(html)
                last = "block"
            elif line.startswith(">"):
                start = i - 1
                while i < len(lines) and lines[i].startswith(">"):
                    i += 1
                self.callout([x[1:].strip() for x in lines[start:i]], where)
                last = "block"
            elif line.startswith("|"):
                errors.append(f"{where}: pipe table without a {{{{table:...}}}} line above it")
                while i < len(lines) and lines[i].startswith("|"):
                    i += 1
            elif marker := re.match(r"[-*] |\d+\. ", line):
                ordered = line[0].isdigit()
                items = [line[marker.end():]]
                while i < len(lines):  # Items may be split by one blank line and may continue on indented lines
                    blank = int(not lines[i].strip() and i + 1 < len(lines))
                    if new := re.match(r"\d+\. " if ordered else r"[-*] ", lines[i + blank]):
                        items.append(lines[i + blank][new.end():])
                    elif not blank and lines[i].startswith(" "):
                        items[-1] += " " + lines[i].strip()
                    else:
                        break
                    i += blank + 1
                self.list(items, ordered, last, sources, summary)
                last = "list"
            elif re.match(r"#|!\[|```|---", line):
                errors.append(f"{where}: unsupported Markdown: {line[:60]}")
            else:
                while i < len(lines) and lines[i].strip() and not re.match(r"#|\||>|\{\{|- |\d+\. ", lines[i]):
                    line += " " + lines[i].strip()
                    i += 1
                stand = last == "h2" and not sources
                self.html.append(f'<p{" class=standfirst" if stand else ""}>{inline(line, not sources)}</p>')
                last = "standfirst" if stand else "p"
        self.close()

    def list(self, items, ordered, last, sources, summary):
        if ordered and summary and all(re.match(r"\*\*.+?\*\*", x) for x in items):
            cards = []
            for n, item in enumerate(items, 1):
                title, text = re.fullmatch(r"\*\*(.+?)\*\*\s*(.*)", item).groups()
                # The theme escapes its text, so the paragraph with links goes in afterwards.
                cards.append(theme.finding(n, minus(title.rstrip(".")), "@@").replace("@@", inline(text, True)))
            self.html.append('<div class="findings">' + "".join(cards) + "</div>")
        elif ordered:
            ids = [f' id="source-{n}"' if sources else "" for n in range(1, len(items) + 1)]
            rows = "".join(f"<li{a}>{inline(x, not sources)}</li>" for a, x in zip(ids, items))
            self.html.append(f'<ol class="{"sources" if sources else "steps"}">{rows}</ol>')
        else:
            kind = " class=takeaways" if last == "standfirst" else ""
            self.html.append(f"<ul{kind}>" + "".join(f"<li>{inline(x, not sources)}</li>" for x in items) + "</ul>")

    def callout(self, quote, where):
        kind = re.fullmatch(r"\[!(MECHANISM|CONTEXT|TAKEAWAY)\]", quote[0])
        if not kind or not any(quote[1:]):
            errors.append(f"{where}: a callout needs [!MECHANISM], [!CONTEXT] or [!TAKEAWAY] and text")
            return
        name = kind[1].lower()
        parts = "\n".join(quote[1:]).strip().split("\n\n")
        text = "".join(f"<p>{inline(' '.join(part.split()), True)}</p>" for part in parts)
        self.html.append(f'<aside class="callout {name}"><strong>{name.capitalize()}</strong>{text}</aside>')


# Appendix

def data_tables():
    """Chapters 1 to 9 of report_tables.md, one closed block each."""
    parts = re.split(r"^## (\d+)\. (.+)$", TABLES.read_text(encoding="utf-8"), flags=re.M)[1:]
    out = []
    for number, title, body in zip(*[iter(parts)] * 3):
        if int(number) > 9:
            continue
        html, i = [], 0
        body = re.sub(r" ?(?<!\w)(JSON: `.*|The JSON [^.]*\.)", "", body)  # Pointers to the data file mean nothing here
        lines = [x.strip() for x in body.splitlines()]
        while i < len(lines):
            line, start, i = lines[i], i, i + 1
            if line.startswith("### "):
                html.append(f"<h4>{inline(line[4:])}</h4>")
            elif line.startswith("|"):
                while i < len(lines) and lines[i].startswith("|"):
                    i += 1
                rows, align = pipe_table(lines[start:i], f"report_tables.md chapter {number}")
                html.append(table_html(rows, align=align) if rows else "")
            elif line:
                html.append(f'<p class="note">{inline(line.removeprefix("- "))}</p>')
        count = sum(x.startswith("<h4>") for x in html)
        out.append(f'<details><summary>Chapter {number}. {inline(title)} <span>{count} table{"s" * (count != 1)}</span>'
                   f'</summary>{"".join(html)}</details>')
    return "".join(out)


def extra_tables(extra):
    """The checks made for this report, which the saved studies do not hold."""
    names = dict(BOOKS)

    def signed(x, style="+.3f"):
        text = format(x, style)
        return text if re.search("[1-9]", text) else text[1:]  # No sign on a rounded zero

    def change(r, style="+.3f"):
        return [signed(r[k], style) for k in ("sharpe_change", "ci_low", "ci_high")]

    def ratio(pair):
        return pair.removesuffix("BTC") + "/BTC"

    late = [["Book", "Sharpe on time", "One day late", "Change", "95% low", "95% high", "CAGR on time", "CAGR late", "Max DD late"]]
    for key, r in extra["late_fills"]["books"].items():
        s, c = r["net_sharpe"], r["cagr"]
        late.append([names[key], f"{s['on_time']:.3f}", f"{s['one_day_late']:.3f}", *change(r), f"{c['on_time']:.2%}",
                     f"{c['one_day_late']:.2%}", f"{r['max_drawdown']['one_day_late']:.2%}"])

    path = [["Book", "Deepest loss", "Peak", "Low", "New high", "Days, peak to new high", "Longest wait, days", "Months positive"]]
    for key, r in extra["path"].items():
        d = r["deepest"]
        path.append([names[key], f"{d['depth']:.2%}", d["peak"], d["trough"], d["recovered"], str(d["days_from_peak"]),
                     str(r["longest"]["days_from_peak"]), f"{r['months_positive']} of {r['months']}"])

    pairs = extra["pairs"]
    whole = pairs["all_five"]
    versions = [("All five", whole["pairs_sleeve"], whole["three_sleeve"], None)]
    versions += [(f"Without {ratio(k)}", v["pairs_sleeve"], v["three_sleeve"], v["three_sleeve_change"]) for k, v in pairs["without"].items()]
    versions += [("None (two-sleeve book)", None, whole["two_sleeve"], whole["two_sleeve_change"])]
    left = [["Pairs held", "Pairs Sharpe", "Pairs CAGR", "Pairs max DD", "Book Sharpe", "Change", "95% low", "95% high", "Book CAGR", "Book max DD"]]
    for name, sleeve, book, shift in versions:
        left.append([name, *([f"{sleeve['net_sharpe']:.3f}", f"{sleeve['cagr']:.2%}", f"{sleeve['max_drawdown']:.2%}"] if sleeve else ["n/a"] * 3),
                     f"{book['net_sharpe']:.3f}", *(change(shift) if shift else ["n/a"] * 3), f"{book['cagr']:.2%}", f"{book['max_drawdown']:.2%}"])

    both = [["Pairs held", "Original book", "Rescaled sleeve", "Gain from rescaling", "Trades deleted, nothing resized"]]
    for name, v in [("All five", whole)] + [(f"Without {ratio(k)}", v) for k, v in pairs["without"].items()]:
        first, last = v["original_sharpe"], v["pairs_sleeve"]["net_sharpe"]
        both.append([name, f"{first:.3f}", f"{last:.3f}", signed(last - first), f"{v['trades_deleted_sharpe']:.3f}" if v is not whole else "n/a"])
    eth = pairs["without"]["ETHBTC"]
    grown = eth["most_enlarged"]

    kinds = [(name, pairs["profit"][key], pairs["worst_day"][key], None) for name, key in (("Original book", "original"), ("Rescaled sleeve", "rescaled"))]
    kinds += [(f"Rescaled, without {ratio(k)}", v["profit"], v["worst_day"], k) for k, v in pairs["without"].items()]
    profit = [["Version", *map(ratio, pairs["without"]), "All pairs", "Worst day", "Date"]]
    for name, made, (day, loss), gone in kinds:
        profit.append([name, *("n/a" if k == gone else signed(made[k], "+.2%") for k in pairs["without"]), signed(sum(made.values()), "+.2%"),
                       f"{loss:.2%}", day])

    sleeves, order = extra["sleeves"], ("XS", "TS_sym", "Pairs")
    coins = [["Coin", "XS profit", "TS/BO profit", "Pairs profit", "XS position", "TS/BO position", "Pairs position"]]
    for coin, r in sleeves["profit_before_costs"].items():
        held = sleeves["last_positions"][coin]
        coins.append([coin.removesuffix("USDT"), *(signed(x[s], "+.2%") for x in (r, held) for s in order)])
    coins.append(["All contracts", *(signed(sleeves["profit_before_costs_total"][s], "+.2%") for s in order), *["n/a"] * 3])

    orders = extra["small_orders"]
    small = [["Account size", "Orders too small", "Share of value traded", "Net Sharpe", "Change", "95% low", "95% high", "CAGR", "Max DD", "Turnover a year"]]
    for size, r in orders["accounts"].items():
        small.append([f"${int(size):,}", f"{r['share_of_orders']:.1%}", f"{r['share_of_value']:.1%}", f"{r['net_sharpe']:.3f}", *change(r, "+.4f"),
                      f"{r['cagr']:.2%}", f"{r['max_drawdown']:.2%}", f"{r['annual_turnover']:.1f}x"])
    usual, listed = orders["contracts_with_a_5_dollar_minimum"]
    least = orders["minimum_order_usd"]

    static = [["Books", "Number", "Point-in-time", "Static list", "Static minus point-in-time", "95% low", "95% high"]]
    for name, key in (("All ranking books", "all_ranking_books"), ("The two in the portfolio", "in_the_portfolio")):
        r = extra["static_gap"][key]
        static.append([name, str(r["books"]), f"{r['point_in_time']:.3f}", f"{r['static']:.3f}", *(signed(r[k]) for k in ("gap", "ci_low", "ci_high"))])

    rules = extra["typical_coin"]
    years = list(rules["ts_ewmac"]["by_year"])
    typical = [["Rule", "Coins", "Median Sharpe", "Before trading costs", "Before costs and funding", *years]]
    for name, key in (("EWMAC trend", "ts_ewmac"), ("Breakout", "ts_breakout")):
        r = rules[key]
        typical.append([name, str(r["coins"]), *(signed(r[k]) for k in ("median", "before_costs", "before_costs_and_funding")),
                        *(signed(r["by_year"][y]["median"]) for y in years)])

    trend, breakout = rules["ts_ewmac"], rules["ts_breakout"]
    exit_breakout = breakout["including_exit_days"]
    year_changes = ", ".join(
        f"{y} from {breakout['by_year'][y]['median']:.3f} to {exit_breakout['by_year'][y]['median']:.3f}"
        for y in years if round(breakout["by_year"][y]["median"], 3) != round(exit_breakout["by_year"][y]["median"], 3)
    )
    tables = [
        ("Delaying targets by one full day", late,
         "Each symbol stays in the accounts through its exit, including terminal closing costs and midnight funding. "
         f"No trade fills without an opening price. This affected {extra['late_fills']['books'][THREE]['missing_open_targets']} "
         "nonzero targets in the three-sleeve book. All five on-time books reproduced the saved daily net returns."),
        ("Drawdown lengths and months", path, "From the saved daily returns, 1 January 2022 to 20 December 2026."),
        ("The pairs study rebuilt without one pair", left,
         "Book means the three-sleeve book. The study was rebuilt from its saved prices, cut at 21 December 2026, then rescaled and blended "
         "as before. With all five pairs the rebuilt positions match the saved ones."),
        ("Pairs Sharpe at both sizes", both,
         "The original book sizes by conviction. The portfolio rescales it daily. The last column deletes one pair from the saved sleeve "
         f"without resizing the others. Removing ETH/BTC this way gives a Sharpe of {eth['trades_deleted_sharpe']:.3f}. "
         f"Daily risk rescaling alone gives {eth['rescaled_only_sharpe']:.3f}. Rebuilding and rescaling gives "
         f"{eth['pairs_sleeve']['net_sharpe']:.3f}. On the {grown['days']} days when the rebuild enlarged the remaining positions "
         f"most ({grown['average_enlargement']:.1f} times on average), summed net losses were {-grown['profit_before']:.1%} of equity "
         f"for deletion alone, {-grown['profit_rescaled_only']:.1%} with rescaling alone and {-grown['profit_after']:.1%} after rebuilding."),
        ("Net profit by pair", profit,
         "Share of equity added up over the study, with each pair costed alone before the shared Bitcoin legs are netted. "
         "The worst day is the net return of the whole pairs book."),
        ("Three-sleeve book by sleeve, main coins", coins,
         "Profit is price moves and funding before trading costs, as a share of equity added up over the study. "
         "Positions are a share of equity from the 21 December 2026 open."),
        ("Orders below the exchange minimum left out", small,
         f"Three-sleeve book. On 21 December 2026 the minimum was $5 for {usual} of {listed} contracts, ${least['ETHUSDT']:.0f} for ETH and "
         f"${least['BTCUSDT']:.0f} for BTC. The {len(orders['fallback_symbols'])} symbols absent from that Binance exchange snapshot "
         f"({orders['fallback_orders']:,} original orders) use the standard ${orders['fallback_minimum_usd']} minimum. "
         f"Both shares use all {orders['original_orders']:,} original orders as the base. The {orders['exempt_closes']:,} full closes "
         "are exempt and never count as too small. Only exposure increases are trimmed at the gross cap. Subminimum orders wait. "
         "Account size is held constant and contract step sizes are ignored."),
        ("What the static list added to the ranking books", static, "Average net Sharpe, January 2022 to 20 December 2026."),
        ("The typical coin", typical,
         "The frozen study counts only eligible days, omitting closing costs and midnight funding on later exit days. "
         "Coins need 365 eligible days overall or 180 within a year. Keeping those samples and including post-eligibility exits "
         f"leaves the full-period EWMAC median at {trend['including_exit_days']['median']:.3f} and moves breakout from "
         f"{breakout['median']:.3f} to {exit_breakout['median']:.3f}. The annual breakout medians that change at three decimals are "
         f"{year_changes}.")]
    body = "".join(f'<h4>Table 10.{n}. {title}</h4>{table_html(rows)}<p class="note">{inline(note)}</p>'
                   for n, (title, rows, note) in enumerate(tables, 1))
    return f'<details><summary>Chapter 10. Checks made for this report <span>{len(tables)} tables</span></summary>{body}</details>'


def appendix_html(command, extra):
    rows = [["Name in this report", "Internal name", "What it is"]] + [[name, f"`{code}`", what] for name, code, what in NAMES]
    labels = [["Label on a chart", "What it means"]] + [list(x) for x in LABELS]
    return ('<section id="appendix"><h2>Appendix</h2><h3 id="appendix-names">A. Key to names and labels</h3>'
            '<p>The report uses plain names. The data tables below keep the names used in the code, and the charts use short labels.</p>'
            + table_html(rows) + table_html(labels) + '<h3 id="appendix-tables">B. All data tables</h3><p>These tables hold the result numbers behind the report. '
            f'PIT means the point-in-time universe.</p>{data_tables()}{extra_tables(extra)}'
            '<h3 id="appendix-rebuild">C. How to rebuild, and what was checked</h3>'
            '<p>The page is generated from the written sections, the saved charts and the verified metrics. '
            f'From the project folder, run:</p><pre tabindex="0"><code>{escape(command)}</code></pre>'
            '<p>In the same folder, <code>generate_figures.py</code> draws the charts and <code>extra_checks.py</code> runs the checks in '
            'chapter 10. Redrawing all 14 charts from the saved data gave identical images.</p>'
            '<p>The manifest beside the page lists every input with its SHA-256 hash, the data cutoff and the package versions. '
            'All 109 of 109 cross-checks between the tables and the saved studies passed, and 240 automated tests passed.</p></section>')


# Page

def hero_html(content):
    meta = dict(kicker="RESEARCH REPORT", title="Crypto momentum backtests.", accent="Summary to follow.",
                dek="The summary for this report has not been written yet.", tags="Draft")
    path = content / "00_summary.md"
    if path.is_file():
        block = re.match(r"---\n(.*?)\n---(\n|$)", path.read_text(encoding="utf-8-sig"), re.S)
        found = dict(re.findall(r"^(\w+): *(.+?) *$", block[1], re.M)) if block else {}
        if set(found) != set(meta):
            errors.append(f"00_summary.md: the front matter needs exactly {', '.join(meta)}")
        meta |= {k: v[1:-1] if v[0] == v[-1] == '"' else v for k, v in found.items()}
    meta = {k: minus(v) for k, v in meta.items()}
    return theme.hero(meta["kicker"], meta["title"], meta["accent"], meta["dek"], [t.strip() for t in meta["tags"].split(" | ")])


def check(html):
    """Faults that only show once the page is assembled."""
    text = re.sub(r"data:image/png;base64,[^\"]+", "", html)
    ids = re.findall(r'\sid="([^"]+)"', text)
    errors.extend(f"duplicate id: {x}" for x, n in Counter(ids).items() if n > 1)
    for target in sorted(set(re.findall(r'href="#([^"]+)"', text)) - set(ids)):
        kind, _, number = target.partition("-")
        errors.append(f"citation [{number}] has no source" if kind == "source" else f"link to a missing part: {target}")
    text = unescape(text)
    errors.extend(f"leftover placeholder: {m}" for m in re.findall(r"\{\{.{0,40}", text))
    private = [r"\b[A-Za-z]:[\\/](?!/).{0,20}", r"file://", r"\blocalhost\b|\b127\.0\.0\.1\b", rf"\b{re.escape(Path.home().name)}\b"]
    errors.extend(f"private path, address or name: {m}" for p in private for m in re.findall(p, text, re.I))


def manifest(inputs, out, command, data):
    def name(path):
        return path.relative_to(PROJECT).as_posix() if path.is_relative_to(PROJECT) else f"{path.parent.name}/{path.name}"

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    packages = ("pandas", "pyarrow", "numpy", "matplotlib")
    return {"page": out.name, "page_sha256": sha(out), "build_date": date.today().isoformat(),
            "data_cutoff": data["universe"]["panel"]["cutoff"], "result_window": data["meta"]["window"],
            "rebuild_command": command, "theme_version": theme.VERSION,
            "versions": {"python": platform.python_version()} | {p: importlib.metadata.version(p) for p in packages},
            "inputs": [{"path": name(p), "sha256": sha(p)} for p in inputs]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--content", type=Path, default=REPORT / "content", metavar="DIR")
    parser.add_argument("--out", type=Path, default=PAGE, metavar="FILE")
    args = parser.parse_args()
    content, out = args.content.resolve(), args.out.resolve()
    command = f"python {Path(__file__).resolve().relative_to(PROJECT).as_posix()}"

    data = json.loads(METRICS.read_text(encoding="utf-8"))
    data["extra"] = json.loads(CHECKS.read_text(encoding="utf-8"))
    files, charts = sorted(content.glob("*.md")), sorted((REPORT / "figures").glob("fig*.png"))
    page = Page(data)
    for path in files:
        page.add(path)
    unused = sorted({p.name[:5] for p in charts} - set(page.figures))
    if unused:
        errors.append(f"figures missing from the text: {', '.join(unused)}")
    page.nav.append(("appendix", "Appendix", ""))
    nav = "".join(f'<a href="#{target}"><span>{number}</span>{escape(label)}</a>' for target, label, number in page.nav)
    cutoff, today = pd.Timestamp(data["universe"]["panel"]["cutoff"]), date.today()
    body = (hero_html(content) + f'<div class="layout"><nav aria-label="Sections">{nav}</nav><div class="body">'
            + "".join(page.html) + appendix_html(command, data["extra"]) + "</div></div>"
            + f'<footer>Data to {cutoff.day} {cutoff:%B %Y}. Page built {today.day} {today:%B %Y}. '
              'Simulated results, not a record of live trading.</footer>')
    dialog = ('<dialog aria-label="Enlarged chart"><header><span></span><button type="button">Close</button></header>'
              '<div class="view" tabindex="0"><img alt=""></div></dialog>')
    html = theme.render_page(PAGE_TITLE, body, plotly=False)
    html = html.replace("</head>", f"<style>{STYLE.read_text(encoding='utf-8')}</style></head>")
    html = html.replace("</body>", f"{dialog}<script>{SCRIPT.read_text(encoding='utf-8')}</script></body>")
    check(html)
    if errors:
        sys.exit("Build stopped, nothing written:\n" + "\n".join("  " + e for e in errors))

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8", newline="\n")
    theme_files = [Path(theme.__file__), Path(theme.__file__).with_name("report.css")]
    inputs = files + charts + [METRICS, TABLES, CHECKS, Path(__file__).resolve(), STYLE, SCRIPT] + theme_files
    record = manifest(inputs, out, command, data)
    out.with_name("manifest.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"{out.name}: {out.stat().st_size / 1e6:.1f} MB, {len(page.figures)} figures, {len(files)} content files")


if __name__ == "__main__":
    main()
