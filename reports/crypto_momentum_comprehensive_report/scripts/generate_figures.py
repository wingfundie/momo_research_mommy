"""Publication figures for the crypto momentum monograph.

    python generate_figures.py          all fourteen figures
    python generate_figures.py 3 9      only figures 3 and 9

Every plotted value and every number in a title or label is read or computed from the frozen research
archive, or for figure 14 from data/extra_checks.json. Project files are only read. PNGs go to the figures
folder beside this one.

Layout is in inches from the lower left corner of an 11 inch canvas. Every figure is audited before it is
accepted: text may not overlap other text, sit on a line, bar edge or marker, leave the canvas or break house style.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
from functools import cache
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_hex, to_rgb
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter

REPORT = Path(__file__).resolve().parents[1]
PROJECT = REPORT.parents[1]
DATA = PROJECT / "data_store/crypto_momentum_research"
FIGURES = REPORT / "figures"
START, END = pd.Timestamp("2022-01-01"), pd.Timestamp("2026-12-20")  # First and last realized daily return
HOLDOUT, PROSPECTIVE = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-09-21")
DAY = pd.Timedelta(days=1)

WHITE, INK, MUTED, GRID, SPINE = "#ffffff", "#1c2430", "#5a6573", "#e5e8ec", "#cfd6de"
NAVY, TEAL, AMBER, SLATE, CRIMSON, GOLD = "#1b365d", "#0e7c7b", "#c86d2d", "#6c7a89", "#a63a3a", "#b8860b"
WIDTH, DPI, PAD = 11.0, 200, .18
MINUS, DASH, DOT = "\u2212", "\u2013", "\u00b7"
COSTS = "Net of 0.05% taker fees, 5 bps one-way slippage and realized funding."

THREE, TWO = "three_sleeve_xs_ts_sym_pairs", "two_sleeve_xs_ts_sym"
THREE_ASYM, TWO_ASYM = "three_sleeve_xs_ts_asym_pairs", "two_sleeve_xs_ts_asym"
XS_ONLY, TS_ONLY, TS_ASYM, PAIRS_ONLY, BTC = "xs_only", "ts_sym_only", "ts_asym_carry_only", "pairs_only", "btc_buy_hold"
POINT_IN_TIME, STATIC, BUFFER = "pit_universe_10m", "repaired_static", "carver_buffer_25pct"
XS_FAMILY = {"xsb_carver5": "Breakout 5", "xsm_equal_all5": "EWMAC All 5", "xsm_ic20_all5": "EWMAC IC-20",
             "xsm_no28_equal4": "EWMAC No 2/8", "xsb_mid3": "Breakout Mid 3", "xsm_slow3": "EWMAC Slow 3"}
SELECTION = {"fixed_zero_opt": "Fixed Zero-Opt", "regularized_top3": "Regularized Top-3", "raw_argmax": "Raw Argmax"}
PAIR_SPEC = "divergent_blend__dollar_neutral__buffer_25pct__no_carry"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK, "axes.unicode_minus": True,
    "figure.facecolor": WHITE, "axes.facecolor": WHITE, "savefig.facecolor": WHITE, "axes.linewidth": .8,
    "axes.edgecolor": SPINE, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "text.parse_math": False,  # Dollar signs are dollars
})


# Formatting and small numeric helpers

def tint(color, share):
    """The color at a given strength over white."""
    return to_hex([1 - share * (1 - channel) for channel in to_rgb(color)])


def legible(fill):
    """White or ink, whichever has more contrast on the fill."""
    channels = np.array(to_rgb(fill))
    linear = np.where(channels <= .04045, channels / 12.92, ((channels + .055) / 1.055) ** 2.4)
    return WHITE if linear @ [.2126, .7152, .0722] < .215 else INK


BLUE = "#4a78b5"  # A lighter step of the navy hue. Mixing navy with white alone reads as slate
WASH, AMBER_SOFT, SLATE_SOFT = tint(BLUE, .1), tint(AMBER, .6), tint(SLATE, .6)
PALE = {NAVY: tint(BLUE, .5), AMBER: tint(AMBER, .45)}
HALO = [effects.withStroke(linewidth=2.4, foreground=WHITE)]
CLEAR = dict(fc=WHITE, ec="none", pad=1)  # White backing for a label that sits on a gridline


def num(value, digits=2, plus=False):
    rounded = round(float(value), digits)
    sign = MINUS if rounded < 0 else "+" if plus and rounded > 0 else ""
    return f"{sign}{abs(rounded):,.{digits}f}"


def pct(value, digits=0, plus=False):
    return num(100 * value, digits, plus) + "%"


def day(date, year=True):
    return f"{date.day} {date:%B}" + (f" {date.year}" if year else "")


def sharpe(x):
    return x.mean() / x.std(ddof=1) * np.sqrt(365)


def growth(net):
    """Growth of $1. A day's open-to-open return is earned by the next open."""
    return pd.Series(np.r_[1, (1 + net.to_numpy()).cumprod()], net.index.insert(len(net), net.index[-1] + DAY))


def drawdown(equity):
    return equity / equity.cummax() - 1


def spread(values, gap, low=-np.inf, high=np.inf):
    """Closest positions to values, in the same order, with at least gap between neighbours."""
    values = np.asarray(values, float)
    order, blocks = np.argsort(values, kind="stable"), []
    for rank, i in enumerate(order):
        blocks.append([values[i] - rank * gap, 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            total, count = blocks.pop()
            blocks[-1][0] += total
            blocks[-1][1] += count
    steps = gap * np.arange(len(values))
    placed = np.concatenate([np.full(n, total / n) for total, n in blocks])
    placed = np.clip(placed, low, high - steps[-1]) + steps
    out = np.empty(len(values))
    out[order] = placed
    return out


# Archive readers

@cache
def table(path):
    path = DATA / path
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf8"))
    return pd.read_csv(path)


@cache
def books(version):
    d = pd.read_parquet(DATA / f"multi_sleeve_{version}/daily_state.parquet")
    d = d[d.timestamp.between(START, END)]
    return {name: g.set_index("timestamp") for name, g in d.groupby("strategy", sort=False)}


def full_window(frame):
    return frame[frame.window.eq("full_2022_2026")]


# Figure canvas

class Plate:
    def __init__(self, height, title, subtitle, source):
        self.height = height
        self.fig = plt.figure(figsize=(WIDTH, height), dpi=DPI, facecolor=WHITE)
        # A white frame the size of the canvas keeps every exported figure equally wide.
        self.fig.add_artist(Rectangle((0, 0), 1, 1, transform=self.fig.transFigure, fc=WHITE, ec="none", zorder=-10))
        self.renderer = self.fig.canvas.get_renderer()
        self.text(0, height - .02, title, size=16, weight="bold", va="top")
        self.text(0, height - .35, subtitle, size=11, color=MUTED, va="top")
        self.text(0, .02, f"Source: Binance USD-M perpetual archive (frozen {day(END + DAY)}). {source}",
                  size=8.8, color=MUTED, va="bottom")
        self.top = height - .78  # Where panel headers start

    def text(self, x, y, s, *, size=10, color=INK, va="baseline", **kw):
        if va != "baseline" and "\n" not in s and "rotation" not in kw:
            # Placed by baseline, so a bracket or dollar sign cannot shift a label off its row.
            _, high, deep = self.renderer.get_text_width_height_descent("lp", FontProperties(size=size), False)
            y, va = y - {"top": high - deep, "center": high / 2 - deep, "bottom": -deep}[va] / DPI, "baseline"
        return self.fig.text(x / WIDTH, y / self.height, s, size=size, color=color, va=va, **kw)

    def line(self, x, y, **kw):
        style = dict(color=SPINE, lw=.8, solid_capstyle="butt") | kw
        self.fig.add_artist(Line2D(np.divide(x, WIDTH), np.divide(y, self.height), transform=self.fig.transFigure, **style))

    def width(self, artist):
        return artist.get_window_extent(self.renderer).width / DPI

    def rich(self, x, y, parts, *, size=10, ha="left", va="center"):
        """Pieces of text side by side on one line, each with its own style."""
        texts = [self.text(x, y, s, size=size, va=va, **style) for s, style in parts]
        widths = [self.width(t) for t in texts]
        x -= sum(widths) * {"left": 0, "center": .5, "right": 1}[ha]
        for t, w in zip(texts, widths):
            t.set_x(x / WIDTH)
            x += w
        return x

    def panel(self, x, letter, title, unit="", y=None):
        y = self.top if y is None else y
        self.rich(x, y, [(letter + "   ", dict(weight="bold", color=NAVY)), (title, dict(weight="semibold"))],
                  size=11.5, va="top")
        self.text(x, y - .215, unit, size=9.8, color=MUTED, va="top")

    def key(self, x, y, items, *, size=9.8, gap=.22):
        """One row of colored samples and names. Returns the x where the row ends."""
        for label, kind, color in items:
            if kind in ("line", "dash"):
                self.line([x, x + .26], [y, y], color=color, lw=2.2, ls=(0, (2.2, 1.2)) if kind == "dash" else "-")
                x += .33
            else:
                marker, face, size_pt = {"box": ("s", color, 7.2), "dot": ("o", color, 7), "ring": ("o", WHITE, 6.2),
                                         "diamond": ("D", color, 6), "open": ("D", WHITE, 5.4),
                                         "tick": ("|", color, 9)}[kind]
                self.line([x + .06], [y], marker=marker, ms=size_pt, mfc=face, mec=color, mew=1.4, ls="none")
                x += .17
            label = self.text(x, y, label, size=size, color=INK, va="center")
            x += self.width(label) + gap
        return x - gap

    def axes(self, left, bottom, width, height, *, grid="y", spines=("bottom",), **kw):
        ax = self.fig.add_axes((left / WIDTH, bottom / self.height, width / WIDTH, height / self.height), **kw)
        ax.set_axisbelow(True)
        if grid:
            ax.grid(axis=grid, color=GRID, lw=.8)
        for side, spine in ax.spines.items():
            spine.set_visible(side in spines)
        ax.tick_params(length=0, colors=MUTED, labelsize=10, pad=5)
        ax.tick_params(axis="x", pad=7)
        ax.margins(0)
        return ax

    def at(self, ax, x, y):
        """Data coordinates of an axes in figure inches."""
        return ax.transData.transform((ax.convert_xunits(x), ax.convert_yunits(y))) / DPI

    def end_labels(self, ax, items, *, gap=.19, reach=.2, size=10):
        """Names in the right margin, tied to line ends. Items are (x, y, color, text parts)."""
        edge = ax.get_position().x1 * WIDTH
        ends = [self.at(ax, x, y) for x, y, *_ in items]
        for (x0, y0), y1, (x, y, color, parts) in zip(ends, spread([e[1] for e in ends], gap), items):
            ax.plot([x], [y], "o", ms=6, color=color, mec=WHITE, mew=1.2, zorder=9, clip_on=False)
            self.line([max(x0, edge) + .05, edge + reach - .05], [y0, y1], color=color, lw=.9)
            self.rich(edge + reach, y1, parts, size=size)

    # Checks and export

    def visible_text(self):
        for t in self.fig.texts:
            yield t
        for ax in self.fig.axes:
            yield from ax.texts
            for axis in (ax.xaxis, ax.yaxis):
                yield axis.label
                if axis.get_visible():
                    for tick in axis._update_ticks():
                        yield from (tick.label1, tick.label2)

    def audit(self):
        self.fig.canvas.draw()
        found = [t for t in self.visible_text() if t.get_visible() and t.get_text().strip()]
        boxes = [t.get_window_extent(self.renderer) for t in found]
        problems = []
        for t, box in zip(found, boxes):
            s = t.get_text()
            if box.x0 < -1 or box.y0 < -1 or box.x1 > WIDTH * DPI + 1 or box.y1 > self.height * DPI + 1:
                problems.append(f"outside canvas: {s!r}")
            if re.search(r"\u2014|!|_|\.(parquet|csv|json|npz)\b|(?<![\w)])-\d", s):
                problems.append(f"style: {s!r}")
            if t.get_fontsize() < 8.5:
                problems.append(f"too small: {s!r}")
        for (a, p), (b, q) in combinations(zip(found, boxes), 2):
            if min(p.x1, q.x1) - max(p.x0, q.x0) > 1 and min(p.y1, q.y1) - max(p.y0, q.y0) > 3:
                problems.append(f"overlap: {a.get_text()!r} and {b.get_text()!r}")
        return problems + self.obstructed(found, boxes)

    def obstructed(self, found, boxes):
        """Text whose background is not one flat color, seen by drawing the figure without its letters."""
        for t in found:
            t.set_alpha(0)
        self.fig.canvas.draw()
        pixels = np.asarray(self.renderer.buffer_rgba())[::-1, :, :3].astype(int)
        for t in found:
            t.set_alpha(None)
        problems = []
        for t, box in zip(found, boxes):
            x0, x1, y0, y1 = (int(round(v)) for v in (box.x0, box.x1, box.y0, box.y1))
            trim = round(.2 * t.get_fontsize() * DPI / 72)  # Ignores the empty space above and below the letters
            behind = pixels[max(y0 + trim, 0):y1 - trim + 1, max(x0, 0):x1 + 1]
            if not t.get_path_effects() and np.ptp(behind, axis=(0, 1)).max() > 12:
                problems.append(f"drawn over marks: {t.get_text()!r}")
        return problems

    def save(self, name):
        problems = self.audit()
        path = FIGURES / name
        self.fig.savefig(path, dpi=DPI, facecolor=WHITE, bbox_inches="tight", pad_inches=PAD)
        plt.close(self.fig)
        pixels = plt.imread(path)[..., :3]
        border = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])
        if not (border == 1).all():
            problems.append("border is not pure white")
        print(f"{name}  {pixels.shape[1]} x {pixels.shape[0]} px", *("\n   " + p for p in problems))
        return not problems


def years(ax, first, last):
    ticks = pd.date_range(f"{first}-01-01", f"{last}-01-01", freq="YS")
    ax.set_xticks(mdates.date2num(ticks), ticks.year)


def ticks(ax, axis, values, fmt):
    getattr(ax, f"set_{axis}ticks")(values, [fmt(v) for v in values])


BOLD, PLAIN, SOFT = dict(weight="semibold"), {}, dict(color=MUTED)


# Figures

def fig01():
    manifest = table("inputs_pit_v2/pit_manifest.json")
    member = pd.read_parquet(DATA / "inputs_pit_v2/pit_universe_10m.parquet")
    active = member.sum(axis=1).resample("MS").first().loc["2020":]
    active[member.index[-1]] = member.iloc[-1].sum()
    final_day = pd.to_datetime([manifest["symbol_history"][s]["last"] for s in manifest["delisted"]]).sort_values()
    gone = pd.Series(final_day.searchsorted(member.index), member.index).loc["2020":]
    returns = pd.DataFrame(manifest["annualized_equal_weight"]).T
    gap = returns.pit_minus_static_pp
    assert (gap < 0).all() and gone.iloc[-1] == len(manifest["delisted"])

    p = Plate(5.7, f"Today{chr(8217)}s Top-100 list overstates equal-weight returns in every year since {gap.index[0]}",
              f"Contracts and gross annualized return (%) {DOT} January 2020{DASH}December 2026",
              "Point-in-time 10M: up to 100 contracts, 90 days of history, $10 million median daily volume. "
              "Spreads use unrounded returns.")
    p.panel(0, "A", "Investable universe and cumulative delistings", "Number of contracts")
    ax = p.axes(.38, .5, 4.72, 3.75)
    ax.set(xlim=(pd.Timestamp("2020-01-01"), member.index[-1]), ylim=(0, 180))
    years(ax, 2020, 2026)
    ax.set_yticks(range(0, 151, 50))
    ax.fill_between(active.index, active, step="post", color=WASH, lw=0)
    ax.step(active.index, active, where="post", color=NAVY, lw=2)
    ax.step(gone.index, gone, where="post", color=CRIMSON, lw=2)
    ax.text(pd.Timestamp("2020-02-10"), 104, "Cap of 100 names", color=MUTED, size=9.8)
    ax.plot(ax.get_xlim(), [100, 100], color=MUTED, lw=1, ls=(0, (6, 4)), zorder=1)
    p.end_labels(ax, [(member.index[-1], active.iloc[-1], NAVY, [(f"{active.iloc[-1]:.0f} ", BOLD), ("active", SOFT)]),
                      (member.index[-1], gone.iloc[-1], CRIMSON, [(f"{gone.iloc[-1]:.0f} ", BOLD), ("delisted", SOFT)])])
    luna = pd.Timestamp(manifest["key_delisted"]["LUNAUSDT"]["last"])
    for date, height, label, ha in ((luna, 128, "LUNA collapse", "center"), (member.PAXGUSDT.idxmax(), 122, "PAXG admitted", "right"),
                                    (member.HYPEUSDT.idxmax(), 154, "HYPE admitted", "right")):
        ax.plot([date, date], [0, height], color=INK, lw=.9)
        ax.annotate(f"{label}\n{day(date)}", (date, height), (4 if ha == "right" else 0, 3), textcoords="offset points",
                    ha=ha, va="bottom", size=9.8, linespacing=1.25)

    p.panel(6.12, "B", "Equal-weight basket return by universe", "Gross annualized return, log growth scale")
    left, bottom, width = 7.28, 1.36, 3.7
    ax = p.axes(left, bottom, width, 2.89, spines=())
    ax.set(xlim=(-.5, len(returns) - .5), ylim=np.log([.165, 9]))
    ticks(ax, "y", np.log([.2, .5, 1, 2, 4, 8]), lambda v: pct(np.exp(v) - 1, plus=True))
    x = np.arange(len(returns))
    for column, color, offset in (("pit_universe_10m", NAVY, -.19), ("static_top100_fdv", AMBER, .19)):
        ax.bar(x + offset, np.log1p(returns[column]), .34, color=color)
    ax.axhline(0, color=INK, lw=1)
    ax.set_xticks([])
    rows = [("", returns.index, dict(weight="semibold")), ("Point-in-time", [pct(v, plus=True) for v in returns.pit_universe_10m], {}),
            ("Static Top-100", [pct(v, plus=True) for v in returns.static_top100_fdv], {}),
            ("Spread", [num(v, 0) + " pp" for v in gap], dict(weight="bold", color=CRIMSON))]
    for i, (name, cells, style) in enumerate(rows):
        y = bottom - .17 - .225 * i
        if i in (1, 2):
            p.key(6.12, y, [(name, "box", (NAVY, AMBER)[i - 1])], size=10)
        else:
            p.text(6.29, y, name, va="center", **style)
        for j, cell in enumerate(cells):
            p.text(left + width * (j + .5) / len(cells), y, cell, ha="center", va="center", **style)
    p.line([6.12, left + width], [bottom - .17 - .225 * 2.5] * 2)
    return p.save("fig01_pit_universe_survivorship.png")


def fig02():
    summary = table("cross_sectional_trend_v3/summary.csv")
    fixed = summary[summary.neutrality.eq("dollar_neutral") & summary.turnover_control.eq(BUFFER)]
    fixed = fixed.pivot(index="family", columns="universe", values="net_sharpe").rename(index=XS_FAMILY)
    trend = table("production_like_walkforward_v3/summary.csv").pivot(index="strategy", columns="universe", values="net_sharpe")
    trend = trend.rename(index={"ts_equal_vol60_buffered": "EWMAC All 5", "bo_carver5_q_vol60_buffered": "Breakout 5"})
    trend = trend.loc[["EWMAC All 5", "Breakout 5"]]
    selected = []
    for style, path in (("Ranking", "cross_sectional_trend_v3/rolling_stitched_metrics.csv"),
                        ("Trend", "production_like_walkforward_v3/stitched_oos_metrics.csv")):
        d = table(path).pivot(index="strategy", columns="universe", values="net_sharpe").rename(index=SELECTION)
        selected.append(d.set_index(style + "  " + d.index))
    bands = [("Ranking books, fixed rules (dollar-neutral, 25% Buffer)", fixed),
             ("Trend and breakout books in the portfolio, fixed rules (full-size shorts, 25% Buffer)", trend),
             ("Walk-forward selection, refit each January on the prior 730 days", pd.concat(selected))]
    ranking, trends = (pd.concat(x).eval(f"{POINT_IN_TIME} - {STATIC}") for x in ([fixed, selected[0]], [trend, selected[1]]))
    gaps = pd.concat([ranking, trends])
    assert (ranking < 0).all()

    p = Plate(7.3, f"Point-in-time membership lowers all {len(ranking)} ranking tests and raises {(trends > 0).sum()} of {len(trends)} trend tests",
              f"Net Sharpe ratio {DOT} January 2022{DASH}December 2026",
              COSTS + " Gaps use unrounded ratios. One standard error is about 0.45.")
    left, width, pitch, gap_at, y = 2.62, 6.75, .302, 10.3, p.top - .06
    p.key(left, y, [("Point-in-time 10M", "dot", NAVY), ("Repaired Static Top-100", "dot", AMBER)], size=10.5)
    p.text(gap_at, y, "Point-in-time\nminus static", weight="semibold", ha="center", va="center", linespacing=1.15)
    y -= .48
    for title, d in bands:
        p.text(0, y, title, weight="semibold", size=10.8, va="center")
        p.line([0, WIDTH], [y - .16] * 2)
        height = pitch * len(d)
        ax = p.axes(left, y - .2 - height, width, height, grid="x", spines=())
        ax.set(xlim=(-.2, 1.5), ylim=(-len(d), 0))
        ticks(ax, "x", np.arange(0, 1.6, .25), num if title == bands[-1][0] else lambda v: "")
        ax.set_yticks([])
        ax.axvline(0, color=INK, lw=1)
        d = d.assign(gap=d[POINT_IN_TIME] - d[STATIC]).sort_values("gap")
        for i, (name, row) in enumerate(d.iterrows()):
            at, middle, loss = -i - .5, y - .2 - pitch * (i + .5), row.gap < 0
            ax.plot(row[[POINT_IN_TIME, STATIC]], [at, at], color=tint(CRIMSON if loss else TEAL, .3), lw=5, zorder=2,
                    solid_capstyle="butt")
            for column, color, side in ((POINT_IN_TIME, NAVY, -1), (STATIC, AMBER, 1)):
                side = side if loss else -side
                ax.plot(row[column], at, "o", ms=9.5, color=color, mec=WHITE, mew=1.3, zorder=3)
                ax.annotate(num(row[column]), (row[column], at), (9 * side, 0), textcoords="offset points",
                            ha="left" if side > 0 else "right", va="center", bbox=CLEAR)
            style, _, rule = name.rpartition("  ")
            p.rich(left - .2, middle, [(style + "  ", SOFT), (rule, PLAIN)] if style else [(rule, PLAIN)], size=10.5, ha="right")
            p.text(gap_at, middle, num(row.gap, plus=True), ha="center", va="center", size=10.5,
                   weight="bold" if row.gap == gaps.min() else "semibold", color=CRIMSON if loss else TEAL)
        y -= height + .2 + .33
    return p.save("fig02_survivorship_sharpe_collapse.png")


def fig03():
    v2, gold, v3 = books("v2"), books("v2_paxg"), books("v3")
    curves = {
        "BTC Buy & Hold": (growth(v3[BTC].net_return), tint(SLATE, .6), 1.1),
        "3-Sleeve (v2, no gold)": (growth(v2[THREE].net_return), SLATE, 1.5),
        "3-Sleeve (v2 with PAXG)": (growth(gold[THREE].net_return).loc["2025-07-01":], GOLD, 1.5),
        "2-Sleeve (v3)": (growth(v3[TWO].net_return), BLUE, 1.5),
        "3-Sleeve (v3)": (growth(v3[THREE].net_return), NAVY, 2.4),
    }
    # Both v2 books are the same until gold is admitted, so the gold line starts there.
    assert gold[THREE].net_return.sub(v2[THREE].net_return).loc[:"2025-06-30"].eq(0).all()
    ends = {name: c[0].iloc[-1] for name, c in curves.items()}
    first, middle, last = (ends[f"3-Sleeve ({v})"] for v in ("v2, no gold", "v2 with PAXG", "v3"))
    assert last - middle > 5 * (middle - first) > 0

    p = Plate(6.35, f"Most of the gain from ${first:.2f} to ${last:.2f} comes from the cost-filter fix, not gold",
              f"Growth of $1 and drawdown from peak (%), after costs {DOT} January 2022{DASH}December 2026", COSTS)
    p.panel(0, "A", "Compounded growth of $1", "US dollars, linear scale")
    p.rich(WIDTH, p.top, [("Shaded  ", BOLD), (f"holdout, January{DASH}September 2026, and prospective out-of-sample (OOS), "
                                              f"September{DASH}December 2026", SOFT)], size=9.8, ha="right", va="top")
    left, width = .52, 8.0
    top, low = p.axes(left, 2.62, width, 2.4), p.axes(left, .5, width, 1.3)
    for ax in (top, low):
        ax.set_xlim(START, END + DAY)
        years(ax, 2022, 2026)
        ax.axvspan(HOLDOUT, PROSPECTIVE, color=WASH, lw=0, zorder=0)
        ax.axvspan(PROSPECTIVE, END + DAY, color=tint(BLUE, .2), lw=0, zorder=0)
    for a, b, name in ((HOLDOUT, PROSPECTIVE, "Holdout"), (PROSPECTIVE, END, "OOS")):
        top.annotate(name, (a + (b - a) / 2, 1), (0, 4), xycoords=("data", "axes fraction"), textcoords="offset points", ha="center", size=9.8)
    top.set_ylim(.25, 2.85)
    ticks(top, "y", np.arange(.5, 2.6, .5), lambda v: f"${v:.2f}")
    top.axhline(1, color=tint(MUTED, .7), lw=.8, zorder=1)
    labels = []
    for name, (curve, color, lw) in curves.items():
        top.plot(curve, color=color, lw=lw)
        labels.append((curve.index[-1], curve.iloc[-1], color, [(name + "  ", BOLD if name == "3-Sleeve (v3)" else PLAIN),
                                                                (f"${curve.iloc[-1]:.2f}", BOLD)]))
    p.end_labels(top, labels, gap=.2)
    p.panel(0, "B", "Drawdown from the running peak", y=2.2)
    low.set_ylim(-.7, .02)
    ticks(low, "y", [-.6, -.4, -.2, 0], pct)
    edge = left + width + .2
    p.text(edge, 1.72, "Deepest drawdown", size=9.8, color=MUTED, va="center")
    for i, name in enumerate(("3-Sleeve (v3)", "2-Sleeve (v3)", "3-Sleeve (v2, no gold)", "BTC Buy & Hold")):
        curve, color, lw = curves[name]
        fall, y = drawdown(curve), 1.48 - .235 * i
        low.plot(fall, color=color, lw=lw * .85, zorder=3 - .1 * i)
        p.key(edge, y, [(name, "line", color)], size=10)
        p.text(WIDTH, y, pct(fall.min(), 1), weight="semibold", ha="right", va="center")
    return p.save("fig03_research_progression_equity.png")


def heat(p, left, top, cells, size, limit, digits=2, plain=(), text_size=10.5):
    """Colored cells with their values. Positions are inches, cells maps (row, column) to a value."""
    w, h = size
    for (row, x), value in cells.items():
        strength = .85 * min(abs(value) / limit, 1)
        color = WHITE if (row, x) in plain else tint(NAVY if value > 0 else CRIMSON, strength)
        y = top - row * h
        p.fig.add_artist(Rectangle(((left + x) / WIDTH, (y - h) / p.height), (w - .03) / WIDTH, (h - .03) / p.height,
                                   transform=p.fig.transFigure, fc=color, ec=GRID if (row, x) in plain else "none", lw=.8))
        p.text(left + x + (w - .03) / 2, y - h / 2 - .015, num(value, digits), size=text_size, ha="center", va="center",
               weight="normal" if (row, x) in plain else "semibold",
               color=MUTED if (row, x) in plain else legible(color))


def fig04():
    v3 = books("v3")
    lines = [(XS_ONLY, "XS Only", TEAL, 1.6, "-"), (TS_ONLY, "TS/BO Symmetric", AMBER, 1.6, "-"),
             (TS_ASYM, "TS/BO Asym + Carry", AMBER_SOFT, 1.5, (0, (3, 1.2))), (PAIRS_ONLY, "Pairs Only", SLATE, 1.6, "-"),
             (THREE, "3-Sleeve (v3)", NAVY, 2.3, "-")]
    names = [XS_ONLY, TS_ONLY, TS_ASYM, PAIRS_ONLY, BTC]
    corr = pd.DataFrame({k: v3[k].net_return for k in names}).corr()
    np.testing.assert_allclose(corr, table("multi_sleeve_v3/sleeve_correlations.csv").iloc[:, 1:], atol=1e-10)
    used = [corr.loc[a, b] for a, b in combinations((XS_ONLY, TS_ONLY, PAIRS_ONLY), 2)]
    ratio = {k: sharpe(v3[k].net_return) for k, *_ in lines}
    assert ratio[THREE] == max(ratio.values())

    p = Plate(5.45, f"Sleeve correlations of {min(used):.2f}{DASH}{max(used):.2f} lift combined Sharpe to {ratio[THREE]:.2f}, "
                    "above any single sleeve", f"Growth of $1 after costs, and daily return correlation {DOT} "
              f"January 2022{DASH}December 2026", COSTS + " Every sleeve targets 15% annual volatility.")
    p.panel(0, "A", "Volatility-normalized sleeves", "Growth of $1, US dollars")
    ax = p.axes(.52, .5, 4.45, 3.65)
    ax.set(xlim=(START, END + DAY), ylim=(.6, 2.05))
    years(ax, 2022, 2026)
    ticks(ax, "y", np.arange(.75, 2.1, .25), lambda v: f"${v:.2f}")
    ax.axhline(1, color=tint(MUTED, .7), lw=.8, zorder=1)
    labels = []
    for name, label, color, lw, ls in lines:
        curve = growth(v3[name].net_return)
        ax.plot(curve, color=color, lw=lw, ls=ls)
        labels.append((curve.index[-1], curve.iloc[-1], color, [(label, BOLD), (f"\n${curve.iloc[-1]:.2f}, Sharpe {ratio[name]:.2f}", SOFT)]))
    edge = .52 + 4.45
    ends = [p.at(ax, x, y)[1] for x, y, *_ in labels]
    for (x, y, color, (name, detail)), y0, y1 in zip(labels, ends, spread(ends, .42)):
        ax.plot([x], [y], "o", ms=6, color=color, mec=WHITE, mew=1.2, zorder=9, clip_on=False)
        p.line([edge + .05, edge + .17], [y0, y1], color=color, lw=.9)
        p.text(edge + .22, y1 + .085, name[0], va="center", **name[1])
        p.text(edge + .22, y1 - .085, detail[0].strip(), va="center", size=9.8, **detail[1])

    p.panel(7.0, "B", "Daily return correlation", "Correlation coefficient")
    short = ["XS", "TS/BO\nSym", "TS/BO\nAsym", "Pairs", "BTC"]
    left, top, size = 7.62, 3.8, .672
    heat(p, left, top, {(i, j * size): corr.iloc[i, j] for i in range(5) for j in range(5)}, (size, .66), 1,
         plain={(i, i * size) for i in range(5)})
    for i, name in enumerate(short):
        p.text(left - .1, top - .66 * (i + .5), name, ha="right", va="center", linespacing=1.1)
        p.text(left + size * (i + .5) - .015, top + .06, name, ha="center", va="bottom", linespacing=1.1)
    return p.save("fig04_sleeve_equity_and_correlation.png")


def fig05():
    v3 = books("v3")
    regime = table("multi_sleeve_v3/regime_breakdown.csv")
    columns = [("pre_val_2022_2023", f"2022{DASH}2023", "Pre-validation"), ("val_2024_2025", f"2024{DASH}2025", "Validation"),
               ("holdout_2026_sep", f"Jan{DASH}Sep\n2026", "Holdout"), ("prosp_oos_sep_dec", f"Sep{DASH}Dec\n2026", "Prospective"),
               ("full_2022_2026", f"2022{DASH}2026", "Full period")]
    rows = [(THREE, "3-Sleeve Sym"), (TWO, "2-Sleeve Sym"), (THREE_ASYM, "3-Sleeve Asym"), (XS_ONLY, "XS Only"),
            (TS_ONLY, "TS/BO Sym"), (TS_ASYM, "TS/BO Asym"), (PAIRS_ONLY, "Pairs Only"), (BTC, "BTC Buy & Hold")]
    windows = regime.pivot(index="strategy", columns="regime", values="net_sharpe")
    errors = regime.pivot(index="strategy", columns="regime", values="sharpe_se")
    yearly = pd.DataFrame({k: d.net_return.groupby(d.index.year).agg(sharpe) for k, d in v3.items()}).T
    sleeves = {XS_ONLY: "XS", TS_ONLY: "TS/BO", PAIRS_ONLY: "Pairs"}
    leader = yearly.loc[list(sleeves)].idxmax()
    most = leader.value_counts().max()
    assert most == 2

    p = Plate(5.6, "Leadership rotates: no sleeve ranks first in more than two of five calendar years",
              f"Net Sharpe ratio {DOT} January 2022{DASH}December 2026", COSTS + " Each window is measured separately.")
    size, limit = (.79, .415), 3.0
    p.panel(0, "A", "Research regimes", "Net Sharpe ratio by chronological window")
    left, top = 1.42, 3.92
    offsets = [j * size[0] + (.1 if j == 4 else 0) for j in range(5)]
    heat(p, left, top, {(i, x): windows.loc[k, c] for i, (k, _) in enumerate(rows) for x, (c, *_) in zip(offsets, columns)}, size, limit)
    for x, (_, name, role) in zip(offsets, columns):
        p.text(left + x + size[0] / 2 - .015, top + .2, name, ha="center", va="bottom", size=9.8, weight="semibold", linespacing=1.1)
        p.text(left + x + size[0] / 2 - .015, top + .04, role, ha="center", va="bottom", size=9.2, color=MUTED)
    for i, (key, name) in enumerate(rows):
        p.text(0, top - size[1] * (i + .5) - .015, name, va="center", weight="semibold" if key == THREE else "normal")

    x0, left = 6.05, 7.06
    p.panel(x0, "B", "Calendar years", "Net Sharpe ratio, best sleeve outlined, 2026 through 20 December")
    annual = [(XS_ONLY, "XS Only"), (TS_ONLY, "TS/BO Sym"), (PAIRS_ONLY, "Pairs Only"), (THREE, "3-Sleeve"), (BTC, "BTC")]
    heat(p, left, top, {(i, j * size[0]): yearly.loc[k, y] for i, (k, _) in enumerate(annual) for j, y in enumerate(yearly)}, size, limit)
    for i, (key, name) in enumerate(annual):
        p.text(x0, top - size[1] * (i + .5) - .015, name, va="center", weight="semibold" if key == THREE else "normal")
    y = top - size[1] * 5 - .2
    p.text(x0, y, "Best sleeve", va="center", color=MUTED)
    for j, year in enumerate(yearly):
        x = left + j * size[0]
        p.text(x + size[0] / 2 - .015, top + .04, str(year), ha="center", va="bottom", size=9.8, weight="semibold")
        p.text(x + size[0] / 2 - .015, y, sleeves[leader[year]], ha="center", va="center", weight="semibold")
        i = [k for k, _ in annual].index(leader[year])
        p.fig.add_artist(Rectangle(((x - .005) / WIDTH, (top - size[1] * (i + 1) - .005) / p.height), (size[0] - .02) / WIDTH,
                                   (size[1] - .02) / p.height, transform=p.fig.transFigure, fc="none", ec=GOLD, lw=2, zorder=5))

    y, x, span = 1.2, left, 5 * size[0] - .03
    p.text(x0, y - .07, "Color scale", va="center", color=MUTED)
    steps = np.linspace(-limit, limit, 101)
    for a, b in zip(steps[:-1], steps[1:]):
        value = (a + b) / 2
        p.fig.add_artist(Rectangle(((x + span * (a + limit) / (2 * limit)) / WIDTH, (y - .14) / p.height), span / 100 / WIDTH * 1.02,
                                   .14 / p.height, transform=p.fig.transFigure, lw=0,
                                   fc=tint(NAVY if value > 0 else CRIMSON, .85 * abs(value) / limit)))
    for value, ha in ((-limit, "left"), (0, "center"), (limit, "right")):
        name = {-limit: f"{num(-limit, 1)} or lower", 0: "0", limit: f"{num(limit, 1, plus=True)} or higher"}[value]
        p.text(x + span * (value + limit) / (2 * limit), y - .19, name, ha=ha, va="top", size=9.5, color=MUTED)
    typical = errors.drop(BTC).median()
    p.text(x0, .56, f"One standard error is about {typical.full_2022_2026:.2f} over the full period, 1.0 for a year\n"
                    f"and {typical.prosp_oos_sep_dec:.1f} for the 91-day prospective window.", size=9.8, color=MUTED, va="center", linespacing=1.35)
    return p.save("fig05_regime_and_annual_heatmap.png")


def fig06():
    grid = table("cross_sectional_trend_v3/summary.csv")
    grid = grid[grid.universe.eq(POINT_IN_TIME)].set_index(["family", "neutrality", "turnover_control"]).sort_index()
    controls = [("daily_unbuffered", "Daily", "ring"), ("target_ema_5d", "5-Day EMA", "open"), (BUFFER, "25% Buffer", "dot")]
    sides = [("dollar_neutral", "DN", TEAL), ("beta_neutral", "BN", SLATE)]
    held = grid.xs(BUFFER, level="turnover_control")
    parts = pd.DataFrame(dict(funding=held.funding_return, fees=-held.fees_return, slippage=-held.slippage_return,
                              net=held.annual_return * held.days / 365))
    parts["price"] = parts.net - parts.funding - parts.fees - parts.slippage
    order = list(XS_FAMILY)
    assert order == list(grid.net_sharpe.xs(("dollar_neutral", BUFFER), level=(1, 2)).sort_values(ascending=False).index)
    best = grid.net_sharpe.unstack("turnover_control").xs("dollar_neutral", level="neutrality").idxmax(axis=1)
    assert best.eq(BUFFER).all() and parts.funding.gt(0).all()

    p = Plate(5.9, f"The 25% buffer leads all dollar-neutral families, and funding adds {100 * parts.funding.min():.0f}{DASH}"
                   f"{pct(parts.funding.max())} of equity",
              f"Net Sharpe ratio and cumulative return contribution (% of equity) {DOT} January 2022{DASH}December 2026",
              COSTS + " Contributions are sums of daily returns.")
    bottom, height, keys = .5, 3.6, 4.52
    pitch = height / 6
    p.panel(0, "A", "Turnover control by signal family", "Net Sharpe ratio, point-in-time 10M universe, overlapping markers are near equal")
    p.key(1.78, keys, [(name, kind, INK) for _, name, kind in reversed(controls)], gap=.2)
    p.key(1.78, keys - .22, [("DN  Dollar-Neutral", "dot", TEAL), ("BN  Beta-Neutral", "dot", SLATE)], gap=.2)
    left = p.axes(1.78, bottom, 3.5, height, grid="x", spines=())
    left.set(xlim=(.25, .8), ylim=(0, height))
    ticks(left, "x", np.arange(.3, .85, .1), lambda v: num(v, 1))
    x0 = 5.75
    p.panel(x0, "B", "Return attribution, 25% Buffer", "Cumulative contribution, % of equity")
    p.key(x0, keys, [("Price", "box", NAVY), ("Funding", "box", TEAL), ("Fees", "box", CRIMSON),
                     ("Slippage", "box", tint(CRIMSON, .5)), ("Net", "diamond", INK)], gap=.17)
    right = p.axes(x0, bottom, 3.9, height, grid="x", spines=())
    right.set(xlim=(-.42, .94), ylim=(0, height))
    ticks(right, "x", np.arange(-.4, .9, .2), pct)
    right.axvline(0, color=INK, lw=1, zorder=4)
    columns = (10.08, 10.72)
    for column, name in zip(columns, ("Funding", "Net")):
        p.text(column, keys, name, ha="center", va="center", weight="semibold")
    for ax in (left, right):
        ax.set_yticks([])
    for i, family in enumerate(order):
        middle = height - pitch * (i + .5)
        p.text(0, bottom + middle, XS_FAMILY[family], va="center", weight="semibold", size=10.5)
        if i:
            p.line([0, WIDTH], [bottom + middle + pitch / 2] * 2, lw=.7, color=GRID)
        for (side, tag, color), y in zip(sides, (middle + .13, middle - .13)):
            p.text(1.6, bottom + y, tag, ha="right", va="center", size=9.8, color=MUTED)
            points = grid.net_sharpe.loc[family, side]
            left.plot([points.min(), points.max()], [y, y], color=tint(color, .35), lw=2, zorder=1)
            for control, _, kind in controls:
                left.plot(points[control], y, {"open": "D"}.get(kind, "o"), color=color, mfc=color if kind == "dot" else WHITE, mew=1.4,
                          ms={"dot": 8.5, "ring": 6.4, "open": 4.9}[kind], mec=WHITE if kind == "dot" else color, zorder=5 if kind == "dot" else 3)
            row, up, down = parts.loc[(family, side)], 0, 0
            for part, shade in (("price", NAVY), ("funding", TEAL), ("fees", CRIMSON), ("slippage", tint(CRIMSON, .5))):
                start = up if row[part] > 0 else down
                right.barh(y, row[part], .19, left=start, color=shade, ec=WHITE, lw=.8, zorder=3)
                up, down = up + max(row[part], 0), down + min(row[part], 0)
            right.plot(row.net, y, "D", ms=6.2, color=INK, mec=WHITE, mew=1.1, zorder=6)
            p.text(columns[0], bottom + y, pct(row.funding, 1, plus=True), ha="center", va="center", size=9.8)
            p.text(columns[1], bottom + y, pct(row.net, 1, plus=True), ha="center", va="center", size=9.8, weight="semibold")
    return p.save("fig06_xs_grid_and_funding.png")


def fig07():
    ablation = table("production_like_walkforward_v3/asymmetric_and_carry_ablation.csv")
    ablation = ablation[ablation.universe.eq(POINT_IN_TIME) & ablation.regime.eq("full_2022_2026")]
    ablation = ablation.set_index(["short_scale", "family", "carry_filter"]).sort_index()[["net_sharpe", "max_drawdown"]]
    scales = [("1.0", "100%"), ("0.5", "50%"), ("0.25", "25%"), ("0.0", "Long-Only"), ("gated", "BTC-Gated")]
    folds = table("production_like_walkforward_v3/outer_fold_metrics.csv")
    folds = folds[folds.universe.eq(POINT_IN_TIME)].pivot(index="strategy", columns="fold", values="net_sharpe")
    whole = table("production_like_walkforward_v3/stitched_oos_metrics.csv")
    whole = whole[whole.universe.eq(POINT_IN_TIME)].set_index("strategy").net_sharpe
    assert all(ablation.net_sharpe.xs((f, False), level=(1, 2)).drop("gated").idxmax() == "1.0" for f in ("ts", "bo"))

    p = Plate(5.75, f"Scaling shorts down lowers Sharpe, and picking the best backtest scores {num(whole.raw_argmax)} out of sample",
              f"Net Sharpe ratio and maximum drawdown (%) {DOT} January 2022{DASH}December 2026",
              COSTS + " Point-in-time 10M universe.")
    p.panel(0, "A", "Short-side scaling and carry filter", "Net Sharpe ratio by size of short positions, maximum drawdown below")
    left, width = .5, 5.05
    top, low = p.axes(left, 1.92, width, 2.22), p.axes(left, .5, width, 1.1, spines=("top",))
    marks = [("ts", False, NAVY), ("ts", True, PALE[NAVY]), ("bo", False, AMBER), ("bo", True, PALE[AMBER])]
    p.key(0, 4.36, [("EWMAC", "box", NAVY), ("with carry filter", "box", PALE[NAVY]),
                    ("Breakout", "box", AMBER), ("with carry filter", "box", PALE[AMBER])], gap=.18)
    for ax, metric in ((top, "net_sharpe"), (low, "max_drawdown")):
        ax.set_xlim(-.5, 4.5)
        for i, (scale, name) in enumerate(scales):
            for j, (family, carry, color) in enumerate(marks):
                offset = (j - 1.5) * .18 + (.03 if j > 1 else -.03)
                ax.bar(i + offset, ablation.loc[(scale, family, carry), metric], .165, color=color)
            for family, offset in (("ts", -.21), ("bo", .21)):
                pair = ablation.loc[(scale, family), metric]
                value, edge = pair[False], pair.max() if metric == "net_sharpe" else pair.min()
                ax.annotate(num(value) if metric == "net_sharpe" else pct(value), (i + offset, edge), (0, 3 if metric == "net_sharpe" else -3),
                            textcoords="offset points", ha="center", va="bottom" if metric == "net_sharpe" else "top", size=9.8)
    top.set_ylim(0, .76)
    ticks(top, "y", np.arange(0, .8, .25), num)
    top.set_xticks(range(5), [name for _, name in scales])
    top.tick_params(axis="x", labelcolor=INK)
    low.set_ylim(-.25, 0)
    ticks(low, "y", [-.1, 0], pct)
    low.set_xticks([])

    x0 = 6.15
    p.panel(x0, "B", "Walk-forward selection by outer year", "Net Sharpe ratio, dashed lines show 2022\u20132026 stitched")
    rules = [("fixed_zero_opt", NAVY), ("regularized_top3", TEAL), ("raw_argmax", CRIMSON)]
    p.key(x0, 4.36, [(SELECTION[k], "box", c) for k, c in rules])
    span = 3.42
    ax = p.axes(x0 + .35, .5, span, 3.64, spines=())
    ax.set(xlim=(-.5, 4.5), ylim=(-1.95, 1.35))
    ticks(ax, "y", np.arange(-1.5, 1.1, .5), lambda v: num(v, 1))
    ax.set_xticks(range(5), folds.columns)
    ax.tick_params(axis="x", labelcolor=INK)
    ax.axhline(0, color=INK, lw=1, zorder=4)
    for j, (rule, color) in enumerate(rules):
        ax.bar(np.arange(5) + (j - 1) * .26, folds.loc[rule], .24, color=color, zorder=3)
        ax.axhline(whole[rule], color=color, lw=1.3, ls=(0, (5, 3)), zorder=2)
    worst = folds.loc["raw_argmax"].idxmin()
    ax.annotate(num(folds.loc["raw_argmax", worst]), (list(folds.columns).index(worst) + .26, folds.loc["raw_argmax", worst]), (0, -3),
                textcoords="offset points", ha="center", va="top", size=9.8)
    edge = x0 + .35 + span
    ends = [p.at(ax, 0, whole[k])[1] for k, _ in rules]
    short = {"fixed_zero_opt": "Fixed", "regularized_top3": "Top-3", "raw_argmax": "Argmax"}
    for (rule, color), y0, y1 in zip(rules, ends, spread(ends, .19)):
        p.line([edge + .03, edge + .13], [y0, y1], color=color, lw=.9)
        p.rich(edge + .17, y1, [(short[rule] + " ", PLAIN), (num(whole[rule]), BOLD)], size=9.8)
    return p.save("fig07_ts_ablation_and_walkforward.png")


def fig08():
    grid = table("pairs_momentum_v1/portfolio_summary.csv")
    families = {"breakout_v2_mid": "Breakout Mid", "ewmac_mid": "EWMAC Mid", "ewmac_all5": "EWMAC All 5",
                "breakout_v2_all5": "Breakout All 5", "ewmac_no28": "EWMAC No 2/8", "divergent_blend": "Divergent Blend"}
    median = grid.groupby(["hedge_mode", "family"]).net_sharpe.median()
    order = list(median["dollar_neutral"].sort_values(ascending=False).index)
    beta = grid[grid.hedge_mode.eq("beta_neutral")].net_sharpe
    assert len(grid) == 72 and beta.lt(0).all() and set(order) == set(families)
    own = grid.set_index("spec").loc[PAIR_SPEC]
    pairs = table("pairs_momentum_v1/pair_summary.csv")
    pairs = pairs[pairs.spec.eq(PAIR_SPEC)].set_index("pair")
    pairs["total"] = pairs.annual_return * pairs.days / 365
    pairs = pairs.sort_values("total", ascending=False)
    assert (pairs.total > 0).sum() == 1
    sleeve = books("v3")[PAIRS_ONLY]

    winner = pairs.index[0].removesuffix("BTC") + "/BTC"
    p = Plate(5.8, f"Beta-neutral pairs lose in all {len(beta)} variants, and only {winner} profits in the original book",
              f"Net Sharpe ratio and cumulative contribution (% of equity) {DOT} January 2022{DASH}December 2026", COSTS)
    p.panel(0, "A", "All 72 pair specifications by signal family", "Net Sharpe ratio, six variants per hedge and family, medians labeled")
    p.key(0, 4.42, [("Dollar-Neutral", "dot", TEAL), ("Beta-Neutral", "dot", CRIMSON)])
    left, bottom, width, height = 1.3, .5, 4.35, 3.72
    ax = p.axes(left, bottom, width, height, grid="x", spines=())
    ax.set(xlim=(-.36, .26), ylim=(0, height))
    ax.set_yticks([])
    ticks(ax, "x", np.arange(-.3, .25, .1), lambda v: num(v, 1))
    ax.axvline(0, color=INK, lw=1.6, zorder=2)
    pitch = height / 6
    jitter = np.array([-1, 1, -.35, .35, -1, 1]) * .07
    for i, family in enumerate(order):
        y = height - pitch * (i + .5)
        p.text(0, bottom + y, families[family], va="center", size=10.5)
        for mode, color in (("dollar_neutral", TEAL), ("beta_neutral", CRIMSON)):
            values = np.sort(grid[grid.family.eq(family) & grid.hedge_mode.eq(mode)].net_sharpe)
            ax.plot(values[[0, -1]], [y, y], color=tint(color, .25), lw=6, zorder=1)
            ax.plot(values, y + jitter, "o", ms=6.5, color=color, mec=WHITE, mew=.8, alpha=.9, zorder=3)
            middle = median[mode, family]
            ax.plot([middle] * 2, [y - .15, y + .15], color=INK, lw=2, zorder=4, solid_capstyle="butt")
            ax.annotate(num(middle, plus=True), (middle, y + .16), (0, 2), textcoords="offset points", ha="center", va="bottom", size=9.8, bbox=CLEAR)

    x0 = 6.2
    p.panel(x0, "B", "Profit by pair in the original book", "Divergent Blend, Dollar-Neutral, 25% Buffer, net % of equity")
    ax = p.axes(x0 + .85, 2.62, 2.95, 1.62, grid=None, spines=())
    ax.set(xlim=(-.068, .128), ylim=(-.5, 4.5))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.axvline(0, color=INK, lw=1)
    p.text(10.62, 4.38, "Net Sharpe", weight="semibold", ha="center", va="center")
    for i, (pair, row) in enumerate(pairs.iterrows()):
        y = 4 - i
        ax.barh(y, row.total, .56, color=TEAL if row.total > 0 else CRIMSON)
        ax.annotate(pct(row.total, 1, plus=True), (row.total, y), (4 if row.total > 0 else -4, 0), textcoords="offset points",
                    ha="left" if row.total > 0 else "right", va="center", size=10)
        height_in = p.at(ax, 0, y)[1]
        p.text(x0, height_in, pair.removesuffix("BTC") + "/BTC", va="center", size=10.5)
        p.text(10.62, height_in, num(row.net_sharpe), va="center", ha="center", size=10.5)

    y = 2.3
    p.text(x0, y, "The same signals under two sizing rules", weight="semibold", size=10.8, va="center")
    columns = (9.05, 10.45)
    y -= .34
    for x, name in zip(columns, ("Original\nbook", "Rescaled\nsleeve")):
        p.text(x, y, name, ha="center", va="center", size=9.8, color=MUTED, linespacing=1.15)
    y -= .25
    p.line([x0, WIDTH], [y, y])
    rows = [("Net Sharpe", num(own.net_sharpe), num(sharpe(sleeve.net_return))),
            ("Realized volatility", pct(own.annual_volatility, 1), pct(sleeve.net_return.std(ddof=1) * np.sqrt(365), 1)),
            ("Mean gross exposure", num(own.mean_gross_exposure) + "x", num(sleeve.gross_exposure.mean()) + "x"),
            ("Annual turnover", num(own.annual_turnover, 1) + "x", num(sleeve.turnover.mean() * 365, 1) + "x")]
    for i, (name, a, b) in enumerate(rows):
        y -= .215
        p.text(x0, y, name, va="center")
        for x, value in zip(columns, (a, b)):
            p.text(x, y, value, ha="center", va="center", weight="bold" if i == 0 else "normal")
    y -= .15
    p.line([x0, WIDTH], [y, y])
    saved = own.annual_turnover / own.standalone_sum_turnover - 1
    p.text(x0, y - .17, f"Netting the shared BTC leg cuts turnover from {own.standalone_sum_turnover:.1f}x to {own.annual_turnover:.1f}x "
                        f"({pct(saved)}).", size=9.8, color=MUTED, va="center")
    return p.save("fig08_pairs_architecture.png")


def fig09():
    sys.path.insert(0, str(PROJECT))
    sys.dont_write_bytecode = True
    from momo_bot.research.config import CARVER_BREAKOUT_TURNOVER
    impact = full_window(table("multi_sleeve_v3/cost_filter_impact.csv")).set_index(["study", "strategy"])
    placed = "three_sleeve_filter_placement"
    rows = [("Fix applied everywhere", None), ("3-Sleeve", ("multi_sleeve_v3", THREE)), ("2-Sleeve", ("multi_sleeve_v3", TWO)),
            ("TS/BO Only", ("multi_sleeve_v3", TS_ONLY)), ("XS Only", ("multi_sleeve_v3", XS_ONLY)),
            ("TS/BO Breakout", ("production_like_walkforward_v3", "bo_carver5_q_vol60_buffered")),
            ("XS Breakout", ("cross_sectional_trend_v3", f"xsb_carver5__dollar_neutral__{BUFFER}")),
            ("3-Sleeve, one fix at a time", None), ("TS/BO Only Fix", (placed, "ts_bo_only")), ("XS Only Fix", (placed, "xs_only"))]
    gold = full_window(table("multi_sleeve_v2_paxg/paxg_impact.csv")).set_index(["study", "strategy"]).loc[("multi_sleeve_v2_paxg", THREE)]
    fix = impact.loc[("multi_sleeve_v3", THREE)]

    p = Plate(6.1, f"The cost-filter fix adds {fix.delta_sharpe:.2f} of Sharpe to the 3-sleeve book, while gold adds {gold.delta_sharpe:.2f}",
              f"Change in net Sharpe ratio and share of equity (%) {DOT} January 2022{DASH}December 2026",
              "Intervals are 95%, from 4,000 paired stationary bootstrap draws with 20-day mean blocks.")
    p.panel(0, "A", "Effect of the breakout cost-filter fix", "Change in net Sharpe ratio, v3 against v2 with PAXG, 95% interval")
    left, width, high = 1.86, 2.4, 4.72
    ax = p.axes(left, 1.98, width, high - 1.98, grid="x", spines=())
    ax.set(xlim=(-.17, .37), ylim=(0, high - 1.98))
    ax.set_yticks([])
    ticks(ax, "x", np.arange(-.1, .35, .1), lambda v: num(v, 1, plus=True))
    ax.axvline(0, color=INK, lw=1.2)
    y = high - 1.98 - .03
    for name, key in rows:
        y -= .262 if key or y > 2.6 else .3
        if key is None:
            p.text(0, 1.98 + y, name, va="center", weight="semibold")
            continue
        row = impact.loc[key]
        sure = row.delta_ci_low > 0
        color = NAVY if sure else SLATE
        ax.plot([row.delta_ci_low, row.delta_ci_high], [y, y], color=color if sure else SLATE_SOFT, lw=2.2, solid_capstyle="butt")
        ax.plot(row.delta_sharpe, y, "o", ms=8, color=color, mec=WHITE, mew=1.2, zorder=4)
        p.text(.14, 1.98 + y, name, va="center")
        p.text(4.44, 1.98 + y, num(row.delta_sharpe, 3, plus=True), size=9.8, va="center", weight="semibold" if sure else "normal")
        p.text(5.82, 1.98 + y, f"[{num(row.delta_ci_low, 3)}, {num(row.delta_ci_high, 3)}]", size=9.8, ha="right", va="center", color=MUTED)
    p.text(0, 1.42, "10-day breakout speed assumed by the filter", va="center", weight="semibold")
    p.text(0, 1.21, f"Round trips per year, measured on 2020{DASH}2021 with the 25% Buffer", va="center", size=9.8, color=MUTED)
    measured = {k: table(f"{folder}/study_manifest.json")["breakout_turnover"][BUFFER][0] for k, folder in
                (("xs", "cross_sectional_trend_v3"), ("ts", "production_like_walkforward_v3"))}
    speeds = [("Carver, published", dict(CARVER_BREAKOUT_TURNOVER)[10] * 365 / 256, CRIMSON), ("Measured, XS", measured["xs"], TEAL),
              ("Measured, TS/BO", measured["ts"], AMBER)]
    ax = p.axes(left, .32, width, .74, grid=None, spines=())
    ax.set(xlim=(0, 112), ylim=(-.5, 2.5))
    ax.set_xticks([])
    ax.set_yticks([])
    for i, (name, value, color) in enumerate(speeds):
        ax.barh(2 - i, value, .62, color=color)
        p.text(.14, p.at(ax, 0, 2 - i)[1], name, va="center")
        ax.annotate(num(value, 1), (value, 2 - i), (4, 0), textcoords="offset points", va="center", weight="semibold", annotation_clip=False)

    x0 = 6.45
    held = pd.read_parquet(DATA / "ticker_analytics_v3/daily_ticker_pnl.parquet",
                           filters=[("symbol", "==", "PAXGUSDT"), ("book", "==", "three_sleeve")]).set_index("trade_date")
    weight, earned = held.weight, held.net_return.loc[:END].cumsum()
    assert weight.index[0] == pd.Timestamp("2025-07-01") and weight.index.is_monotonic_increasing
    p.panel(x0, "B", "PAXG inside the 3-Sleeve (v3) book", f"% of equity, July 2025{DASH}December 2026")
    axes = p.axes(x0 + .5, 2.98, 3.42, 1.6), p.axes(x0 + .5, .92, 3.42, 1.42)
    months = pd.date_range("2025-07-01", "2026-10-01", freq="QS")
    for ax in axes:
        ax.set_xlim(weight.index[0], END + DAY)
        ax.set_xticks(months, [f"{m:%b}\n{m.year}" if m.month in (1, 7) else f"{m:%b}" for m in months])
        ax.axhline(0, color=INK, lw=1, zorder=4)
        ax.spines["bottom"].set_visible(False)
    top, low = axes
    top.fill_between(weight.index, weight, 0, step="post", color=tint(GOLD, .35), lw=0)
    top.step(weight.index, weight, where="post", color=GOLD, lw=1.6)
    top.set_ylim(-.12, .32)
    ticks(top, "y", [-.1, 0, .1, .2, .3], pct)
    top.set_xticklabels([])
    peak = weight.abs().idxmax()
    top.annotate(f"Peak of {pct(weight[peak], 1)}\non {day(peak)}", (peak, weight[peak]), (12, -2), textcoords="offset points",
                 va="top", size=9.8, linespacing=1.25)
    path = pd.concat([pd.Series([0.], [earned.index[0]]), earned.set_axis(earned.index + DAY)])
    low.plot(path, color=NAVY, lw=2)
    low.set_ylim(-.004, .028)
    ticks(low, "y", [0, .01, .02], pct)
    p.text(x0 + .5, 4.72, "Daily weight", va="center", weight="semibold")
    p.text(x0 + .5, 2.52, "Cumulative net contribution", va="center", weight="semibold")
    p.end_labels(low, [(path.index[-1], path.iloc[-1], NAVY, [(pct(path.iloc[-1], 1, plus=True), BOLD)])])
    p.rich(x0, .36, [("Adding PAXG to 3-Sleeve (v2) changes Sharpe by ", SOFT), (num(gold.delta_sharpe, 3, plus=True), BOLD),
                     (f" [{num(gold.delta_ci_low, 3)}, {num(gold.delta_ci_high, 3)}]", SOFT)], size=9.8)
    return p.save("fig09_cost_filter_and_paxg_impact.png")


def fig10():
    stress = table("multi_sleeve_v3/slippage_sensitivity.csv").pivot(index="slippage_bps", columns="strategy", values="net_sharpe")
    v3 = books("v3")

    def cheaper(book, fee):
        d = v3[book]
        return sharpe(d.gross_return + d.funding_return - d.turnover * (fee + .0005))

    np.testing.assert_allclose(cheaper(THREE, .0005), stress.loc[5, THREE], atol=1e-9)
    lines = [(THREE, "3-Sleeve (v3)", NAVY, 2.6, "-"), (TWO, "2-Sleeve (v3)", BLUE, 1.7, "-"), (XS_ONLY, "XS Only", TEAL, 1.7, "-"),
             (TS_ONLY, "TS/BO Sym", AMBER, 1.7, "-"), (PAIRS_ONLY, "Pairs Only", SLATE, 1.7, "-")]
    names = [(TWO, "2-Sleeve Sym"), (TWO_ASYM, "2-Sleeve Asym"), (THREE, "3-Sleeve Sym"), (THREE_ASYM, "3-Sleeve Asym")]
    saved = pd.Series({k: 1 - v3[k].turnover.sum() / v3[k].naive_turnover.sum() for k, _ in names})
    last = stress.loc[25, [THREE, TWO]]

    p = Plate(5.5, f"Combined books keep a {last.min():.2f}{DASH}{last.max():.2f} Sharpe at 25 bps, and netting saves "
                   f"{100 * saved.min():.0f}{DASH}{pct(saved.max())} of turnover",
              f"Net Sharpe ratio, annual turnover (x equity) and cost drag (% of equity) {DOT} January 2022{DASH}December 2026",
              "Baseline costs are 0.05% taker fees, 5 bps one-way slippage and realized funding.")
    p.panel(0, "A", "Slippage sensitivity", "Net Sharpe ratio by one-way slippage (bps)")
    ax = p.axes(.4, .5, 3.95, 3.7)
    ax.set(xlim=(3, 25), ylim=(0, .98))
    ax.set_xticks(stress.index, [f"{b} bps" for b in stress.index])
    ax.tick_params(axis="x", labelcolor=INK)
    ticks(ax, "y", np.arange(0, .85, .2), lambda v: num(v, 1))
    labels = []
    for book, name, color, lw, ls in lines:
        ax.plot(stress.index, stress[book], color=color, lw=lw, ls=ls, marker="o", ms=5.5 if book != THREE else 7, mec=WHITE, mew=1.1, clip_on=False, zorder=4)
        labels.append((25, stress.loc[25, book], color, [(name + "  ", BOLD if book == THREE else PLAIN), (num(stress.loc[25, book]), BOLD)]))
    p.end_labels(ax, labels, gap=.2)
    # A fee cut of f bps moves the book along its own curve exactly like f bps less slippage.
    for fee, x, target, text in ((.0004, 4, (5.2, .945), "0.04% historical taker fee"), (.00045, 4.5, (6.6, .875), "10% BNB fee discount")):
        value = cheaper(THREE, fee)
        ax.plot(x, value, "o", ms=6, mfc=WHITE, mec=NAVY, mew=1.4, zorder=6)
        ax.annotate("", (x, value), target, arrowprops=dict(arrowstyle="-", color=MUTED, lw=.8, shrinkA=1, shrinkB=4))
        x_in, y_in = p.at(ax, *target)
        p.rich(x_in + .03, y_in, [(text + "  ", SOFT), (num(value), BOLD)], size=9.8)

    x0 = 6.35
    p.panel(x0, "B", "Netting common legs across sleeves", "Annual turnover, x equity")
    keys, drag = 4.16, 10.5
    p.key(x0, keys, [("Naive Separate", "box", SLATE_SOFT), ("Crossed Netted", "box", NAVY)])
    p.text(drag, keys, "Cumulative\ncost drag", ha="center", va="center", weight="semibold", linespacing=1.1)
    ax = p.axes(x0 + 1.08, .5, 2.45, 3.4, grid=None, spines=())
    ax.set(xlim=(0, 58), ylim=(0, 4))
    ax.set_xticks([])
    ax.set_yticks([])
    for i, (book, name) in enumerate(names):
        d, y = v3[book], 3.5 - i
        p.text(x0, p.at(ax, 0, y)[1], name, va="center", size=10.5)
        for turnover, fees, color, offset in ((d.naive_turnover, d.naive_fees, SLATE_SOFT, .165), (d.turnover, d.fees, NAVY, -.165)):
            level = turnover.mean() * 365
            ax.barh(y + offset, level, .29, color=color)
            weight = "semibold" if color == NAVY else "normal"
            ax.annotate(num(level, 1) + "x", (level, y + offset), (4, 0), textcoords="offset points", va="center", weight=weight)
            p.text(drag, p.at(ax, 0, y + offset)[1], pct(fees.sum() + turnover.sum() * .0005, 1), ha="center", va="center", weight=weight)
    ax.axvline(0, color=INK, lw=1)
    return p.save("fig10_costs_slippage_and_netting.png")


@cache
def split_half():
    """Each contract's standalone Sharpe in both halves of the study.

    The archive saves full-sample Sharpes only, so this reruns the study's own code (about a minute) and
    checks the result against the saved rank correlations. The table is cached in the system temp folder.
    """
    saved = table("ticker_analytics_v3/manifest.json")
    stamp = hashlib.sha256(json.dumps(saved, sort_keys=True).encode()).hexdigest()[:16]
    file = Path(tempfile.gettempdir()) / f"momentum_split_half_{stamp}.csv"
    if not file.exists():
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(PROJECT))
        from scripts.build_ticker_analytics_v2 import signal_panels, standalone
        from scripts.phase5 import PIT, Market, full
        market = Market(PIT, pairs=True)
        panels = signal_panels(market)
        parts = []
        for signal in ("ts_ewmac", "ts_breakout"):
            net = full(standalone(market, panels[signal], panels["volatility_60d"]))
            split = pd.Timestamp(saved["ticker_sharpe_reliability"][signal]["split"])
            halves = net.loc[:split - DAY], net.loc[split:]
            keep = np.logical_and(*(h.count() >= 180 for h in halves))
            a, b = (h.loc[:, keep].mean() / h.loc[:, keep].std() * np.sqrt(365) for h in halves)
            parts.append(pd.DataFrame(dict(first=a, second=b, signal=signal)).rename_axis("symbol"))
        pd.concat(parts).to_csv(file)
    d = pd.read_csv(file)
    for signal, g in d.groupby("signal"):
        check = saved["ticker_sharpe_reliability"][signal]
        assert len(g) == check["tickers"]
        np.testing.assert_allclose(g["first"].corr(g.second, method="spearman"), check["rank_correlation"], atol=1e-9)
    return d


def coin(symbol):
    return re.sub(r"^1000+", "", symbol.removesuffix("USDT"))


def fig11():
    solo = table("ticker_analytics_v3/ticker_standalone_sharpes.csv")
    checks = table("ticker_analytics_v3/manifest.json")["ticker_sharpe_reliability"]
    signals = [("ts_ewmac", "EWMAC", NAVY), ("ts_breakout", "Breakout", AMBER)]
    halves = split_half()
    assert all(checks[s]["p_value"] > .3 for s, *_ in signals)

    p = Plate(6.5, "First-half Sharpe does not predict second-half Sharpe for individual contracts",
              f"Net Sharpe ratio {DOT} January 2022{DASH}December 2026",
              "Each contract is its own 15% volatility book, net of 0.05% taker fees, 5 bps slippage and funding.")
    p.panel(0, "A", "Standalone Sharpe by contract", "Contracts with at least 365 eligible days, triangles mark medians")
    left, width = 1.02, 4.05
    ax = p.axes(left, 3.96, width, 1.26, grid=None, spines=())
    edges = np.arange(-1.6, 2.21, .2)
    ax.set(xlim=(-1.65, 2.35), ylim=(-35, 35))
    ax.set_xticks([])
    ax.set_yticks([])
    for (signal, name, color), side in zip(signals, (1, -1)):
        x = solo[solo.signal.eq(signal) & solo.days.ge(365)].net_sharpe
        assert len(x) == checks[signal]["tickers_with_a_year"] and np.isclose(x.median(), checks[signal]["median_sharpe"])
        counts = np.histogram(x, edges)[0]
        assert counts.sum() == len(x)
        ax.bar(edges[:-1] + .1, side * counts, .18, color=color)
        near = counts[(edges[:-1] < x.median() + .05) & (edges[1:] > x.median() - .05)].max()
        ax.plot(x.median(), side * (near + 3), "v" if side > 0 else "^", ms=5, color=INK, mec="none", clip_on=False)
        y = p.at(ax, 0, side * 17)[1]
        p.key(0, y + .18, [(name, "box", color)])
        p.text(.17, y, f"{len(x)} contracts", size=9.8, color=MUTED, va="center")
        p.text(.17, y - .18, f"Median {num(x.median())}", size=9.8, color=MUTED, va="center")
    ax.axhline(0, color=WHITE, lw=1.4)
    coins = "BTC ETH SOL XRP BNB DOGE ADA LINK AVAX LTC ZEC HYPE PAXG".split()
    wide = solo.assign(coin=solo.symbol.map(coin)).set_index(["signal", "coin"]).sort_index()[["net_sharpe", "sharpe_se"]]
    coins.sort(key=lambda c: -wide.net_sharpe["ts_ewmac", c])
    p.text(0, 3.78, f"Key coins, whiskers show {chr(177)}1 standard error", size=9.8, color=MUTED, va="center")
    ax = p.axes(left, .5, width, 3.12, grid="x", spines=())
    ax.set(xlim=(-1.65, 2.35), ylim=(-.6, len(coins) - .4))
    ax.set_yticks([])
    ticks(ax, "x", np.arange(-1.5, 2.1, .5), lambda v: num(v, 1))
    ax.axvline(0, color=INK, lw=1)
    for i, name in enumerate(coins):
        y = len(coins) - 1 - i
        p.text(0, p.at(ax, 0, y)[1], name, va="center", weight="semibold")
        for (signal, _, color), offset in zip(signals, (.19, -.19)):
            value, error = wide.loc[(signal, name)]
            ax.plot([value - error, value + error], [y + offset] * 2, color=PALE[color], lw=1.8, solid_capstyle="butt")
            ax.plot(value, y + offset, "o", ms=5.8, color=color, mec=WHITE, mew=.8, zorder=4)

    x0, side = 5.62, 2.4
    p.panel(x0, "B", f"Split-half persistence, {len(halves) // 2} contracts",
            f"First half January 2022{DASH}June 2024, second half July 2024{DASH}December 2026")
    # Named contracts with the label offset in points and its alignment, chosen to clear the neighbouring dots
    beside, before, above = (6, 0, "left"), (-6, 0, "right"), (-2, 9, "left")
    notable = {"ts_ewmac": dict(CHZ=beside, XRP=before, ETH=(1, 10, "left"), BTC=beside, SOL=(4, 9, "left"), ARKM=above, WLD=(5, 10, "right"),
                                ENS=(-4, 10, "center"), ICP=beside, AXS=beside),
               "ts_breakout": dict(CHZ=beside, ETH=(0, 10, "right"), BTC=(6, -3, "left"), AVAX=(6, 1, "left"), SOL=(6, -2, "left"), ARKM=beside,
                                   WLD=before, ENS=beside, XRP=before, ICP=beside, XLM=before)}
    for (signal, name, color), x in zip(signals, (x0 + .38, x0 + .38 + side + .2)):
        d = halves[halves.signal.eq(signal)].assign(coin=lambda f: f.symbol.map(coin)).set_index("coin")
        ax = p.axes(x, .92, side, 3.62, grid="both", spines=())
        ax.set(xlim=(-2.4, 2.7), ylim=(-1.2, 1.75))
        ticks(ax, "x", range(-2, 3), lambda v: num(v, 0))
        ticks(ax, "y", np.arange(-1, 1.6, .5), (lambda v: num(v, 1)) if signal == "ts_ewmac" else (lambda v: ""))
        ax.axhline(0, color=INK, lw=.9)
        ax.axvline(0, color=INK, lw=.9)
        named = d.loc[list(notable[signal])]
        rest = d.drop(named.index)
        ax.plot(rest["first"], rest.second, "o", ms=6, color=PALE[color], mec=WHITE, mew=.7, zorder=3)
        ax.plot(named["first"], named.second, "o", ms=7, color=color, mec=WHITE, mew=.9, zorder=4)
        for c, (dx, dy, ha) in notable[signal].items():
            ax.annotate(c, (named["first"][c], named.second[c]), (dx, dy), textcoords="offset points", size=9.5, ha=ha, va="center",
                        zorder=5, path_effects=HALO)
        check = checks[signal]
        p.key(x, 4.95, [(name, "dot", color)], size=10.5)
        p.text(x + .17, 4.75, f"Spearman {chr(961)} = {num(check['rank_correlation'])}, p = {check['p_value']:.2f}", size=9.8, va="center", color=MUTED)
        p.text(x + side / 2, .55, "First-half Sharpe", ha="center", va="center", color=MUTED)
    p.text(x0 - .02, .92 + 3.62 / 2, "Second-half Sharpe", rotation=90, ha="center", va="center", color=MUTED)
    return p.save("fig11_ticker_sharpe_and_persistence.png")


def fig12():
    ledger = table("ticker_analytics_v3/ticker_contributions.csv")
    ledger = ledger[ledger.book.eq("three_sleeve")].sort_values("net_contribution", ascending=False)
    np.testing.assert_allclose(ledger.net_contribution, ledger.gross_contribution + ledger.funding - ledger.costs, atol=1e-12)
    ends = pd.concat([ledger.head(10), ledger.tail(10)])
    latest = table("ticker_analytics_v3/latest_ticker_signals.csv").sort_values("ts_ewmac", ascending=False, kind="stable").reset_index(drop=True)
    negative = int(latest.ts_ewmac.lt(0).sum())
    leaders = [coin(s) for s in ends.symbol[:2]]
    opened = pd.Timestamp(latest.trade_date.iloc[0])

    p = Plate(6.5, f"{leaders[0]} and {leaders[1]} lead ticker P&L, and {negative} of {len(latest)} trend forecasts are negative on {day(opened, year=False)}",
              f"Cumulative contribution (% of equity) and forecast units {DOT} January 2022{DASH}December 2026",
              COSTS + f" {len(ledger)} contracts traded.")
    p.panel(0, "A", "Largest contributors to the 3-Sleeve (v3) book", "Top 10 and bottom 10 contracts, % of equity")
    p.key(0, 5.12, [("Price", "box", NAVY), ("Funding", "box", TEAL), ("Costs", "box", CRIMSON), ("Net", "diamond", INK)])
    left, bottom, width, height = .72, .5, 4.1, 4.42
    ax = p.axes(left, bottom, width, height, grid="x", spines=())
    ax.set(xlim=(-.07, .17), ylim=(-20.8, .5))
    ax.set_yticks([])
    ticks(ax, "x", np.arange(-.05, .16, .05), pct)
    ax.axvline(0, color=INK, lw=1, zorder=5)
    for i, (_, row) in enumerate(ends.iterrows()):
        y = -i - (.3 if i > 9 else 0)
        up = down = 0
        for value, color in ((row.gross_contribution, NAVY), (row.funding, TEAL), (-row.costs, CRIMSON)):
            ax.barh(y, value, .66, left=up if value > 0 else down, color=color, zorder=3)
            up, down = up + max(value, 0), down + min(value, 0)
        ax.plot(row.net_contribution, y, "D", ms=5, color=INK, mec=WHITE, mew=1, zorder=6)
        p.text(0, p.at(ax, 0, y)[1], coin(row.symbol), va="center")
        p.text(5.32, p.at(ax, 0, y)[1], pct(row.net_contribution, 1, plus=True), va="center", ha="right", weight="semibold")
    p.text(5.32, 5.12, "Net", weight="semibold", ha="right", va="center")
    p.line([0, 5.32], [p.at(ax, 0, -9.65)[1]] * 2)

    x0 = 6.0
    p.panel(x0, "B", f"Signals at the {day(opened)} open", f"Composite forecast, {MINUS}20 to +20, all {len(latest)} eligible contracts")
    p.key(x0, 5.12, [("EWMAC", "box", NAVY), ("Breakout", "dot", AMBER)])
    edge = x0 + 3.5
    ax = p.axes(x0, bottom, edge - x0, height, grid="x", spines=())
    ax.patch.set_visible(False)  # Leader lines run behind the plot
    ax.set(xlim=(-21, 11), ylim=(-len(latest), 0))
    ax.set_yticks([])
    ticks(ax, "x", [-20, -10, 0, 10], lambda v: num(v, 0, plus=True))
    ax.axvline(0, color=INK, lw=1, zorder=5)
    latest["coin"] = latest.symbol.map(coin)
    watch = "BTC ETH SOL XRP HYPE ZEC PAXG".split()
    shown = latest[latest.coin.isin(watch) | latest.index.isin([*range(6), *range(len(latest) - 6, len(latest))])]
    rank = -latest.index.to_numpy() - .5
    ax.barh(rank, latest.ts_ewmac, .72, color=np.where(latest.index.isin(shown.index), NAVY, PALE[NAVY]))
    ax.plot(latest.ts_breakout, rank, "o", ms=3.3, color=AMBER, mec="none", zorder=4)
    places = [p.at(ax, 0, -i - .5)[1] for i in shown.index]
    for (i, row), y0, y1 in zip(shown.iterrows(), places, spread(places, .205, bottom + .05, bottom + height)):
        start = p.at(ax, max(row.ts_ewmac, 0 if np.isnan(row.ts_breakout) else row.ts_breakout, 0), 0)[0] + .05
        p.line([start, edge - .05, edge + .16], [y0, y0, y1], color=SPINE, lw=.8, zorder=-1)
        p.rich(edge + .21, y1, [(row.coin, BOLD if row.coin in watch else PLAIN)])
        p.text(WIDTH, y1, num(row.ts_ewmac, 1, plus=True), ha="right", va="center")
    p.text(WIDTH, 5.12, "EWMAC", weight="semibold", ha="right", va="center")
    return p.save("fig12_ticker_contributions_and_snapshot.png")


def fig13():
    v3 = books("v3")
    net = v3[THREE].net_return
    # Indexed by the day that earned the return, so dates match the monthly table below.
    falls = {k: drawdown((1 + v3[k].net_return).cumprod()) for k in (THREE, BTC)}
    highs = falls[THREE].index[falls[THREE].eq(0)]
    wait = pd.Series(highs[1:] - highs[:-1], highs[:-1])
    peak, days = wait.idxmax(), wait.max().days
    back, low = peak + wait.max(), falls[THREE].idxmin()
    assert peak < low < back
    months = (1 + net).groupby([net.index.year, net.index.month]).prod().sub(1).unstack()
    annual = (1 + net).groupby(net.index.year).prod() - 1
    gains, count = int((months > 0).sum().sum()), int(months.notna().sum().sum())

    p = Plate(6.75, f"The three-sleeve book took {days} days from peak to recovery and made money in {gains} of {count} months",
              f"Drawdown from the running peak, and monthly net return {DOT} January 2022{DASH}December 2026",
              COSTS + " December 2026 runs to the 20th.")
    p.panel(0, "A", "Drawdown from the running peak", "Percent below the highest value so far")
    left, width = .52, 8.6
    ax = p.axes(left, 3.42, width, 2.0)
    ax.set(xlim=(START, END), ylim=(-.72, .13))
    years(ax, 2022, 2026)
    ticks(ax, "y", [-.6, -.4, -.2, 0], pct)
    ends = []
    for key, name, color, lw in ((BTC, "Bitcoin", SLATE, 1.3), (THREE, "Three-sleeve", NAVY, 2)):
        ax.plot(falls[key], color=color, lw=lw)
        ends.append((END, falls[key].iloc[-1], color, [(name + "  ", BOLD), (pct(falls[key].iloc[-1], 1), PLAIN)]))
    ax.fill_between(falls[THREE].index, falls[THREE], color=WASH, lw=0, zorder=1)
    p.end_labels(ax, ends)
    ax.plot([peak, back], [.05, .05], color=NAVY, lw=1.2, marker="|", ms=8, mew=1.2)
    ax.annotate(f"{days} days, {day(peak)} to {day(back)}", (peak + (back - peak) / 2, .05), (0, 5),
                textcoords="offset points", ha="center", size=9.8, weight="semibold", color=NAVY)
    recent = falls[BTC].loc[back:].idxmin()
    for key, date, color, side in ((THREE, low, NAVY, -1), (BTC, falls[BTC].idxmin(), SLATE, 1), (BTC, recent, SLATE, -1)):
        value = falls[key][date]
        ax.plot(date, value, "o", ms=5.5, color=color, mec=WHITE, mew=1, zorder=9)
        ax.annotate(f"{pct(value, 1)} on {day(date)}", (date, value), (9 * side, -4 if key == BTC else -6),
                    textcoords="offset points", ha="left" if side > 0 else "right", va="center", size=9.8, color=color,
                    path_effects=HALO)

    p.panel(0, "B", "Monthly net return of the three-sleeve book", "Percent, compounded daily, with the year total at right", y=2.93)
    left, top, size = .62, 2.2, (.79, .335)
    heat(p, left, top, {(i, j * size[0]): 100 * months.loc[y, m] for i, y in enumerate(months.index) for j, m in enumerate(months)},
         size, 100 * months.abs().max().max(), 1)
    for j, m in enumerate(months):
        p.text(left + size[0] * (j + .5) - .015, top + .05, f"{pd.Timestamp(2022, m, 1):%b}", ha="center", weight="semibold", size=9.8)
    p.text(WIDTH, top + .05, "Year", ha="right", weight="semibold", size=9.8)
    for i, y in enumerate(months.index):
        at = top - size[1] * (i + .5) - .015
        p.text(0, at, str(y), va="center", weight="semibold")
        p.text(WIDTH, at, pct(annual[y], 1, plus=True), ha="right", va="center", weight="bold")
    return p.save("fig13_drawdown_and_months.png")


def fig14():
    d = json.loads((REPORT / "data/extra_checks.json").read_text(encoding="utf8"))["pairs"]

    def label(pair):
        return pair.removesuffix("BTC") + "/BTC"

    whole, none = d["all_five"]["three_sleeve"], d["all_five"]["two_sleeve"]
    left_out = sorted(d["without"].items(), key=lambda kv: -kv[1]["three_sleeve"]["net_sharpe"])
    worst, result = left_out[-1]
    low = result["three_sleeve"]
    assert low["net_sharpe"] < none["net_sharpe"]
    rows = [("All five pairs", whole, None, NAVY), ("No pairs (two-sleeve book)", none, d["all_five"]["two_sleeve_change"], BLUE)]
    rows += [(f"Without {label(k)}", v["three_sleeve"], v["three_sleeve_change"], CRIMSON if k == worst else SLATE) for k, v in left_out]

    p = Plate(4.75, f"Without {label(worst)} the three-sleeve Sharpe falls from {num(whole['net_sharpe'])} to {num(low['net_sharpe'])}, "
                    "below a book with no pairs",
              f"Net Sharpe ratio, and cumulative net profit (% of equity) {DOT} January 2022{DASH}December 2026",
              COSTS + " Intervals are 95%, from 4,000 paired bootstrap draws.")
    p.panel(0, "A", "Three-sleeve book with one pair left out", "Net Sharpe ratio, pairs study rebuilt each time")
    left, bottom, width, pitch = 2.05, .62, 1.95, .355
    height = pitch * len(rows) + .1
    ax = p.axes(left, bottom, width, height, grid="x", spines=())
    ax.set(xlim=(.5, .9), ylim=(0, height))
    ax.set_yticks([])
    ticks(ax, "x", np.arange(.5, .95, .1), lambda v: num(v, 1))
    ax.axvline(whole["net_sharpe"], color=NAVY, lw=1.2, ls=(0, (2.2, 1.6)), zorder=1)
    top = bottom + height + .13
    for x, name in ((4.42, "Sharpe"), (6.5, "Drawdown")):
        p.text(x, top, name, ha="right", va="center", weight="semibold", size=9.8)
    p.text(5.12, top, "Change", ha="center", va="center", weight="semibold", size=9.8)
    for i, (name, r, shift, color) in enumerate(rows):
        y = height - .05 - pitch * (i + .5) - (.06 if i > 1 else 0)
        strong = i == 0 or name.endswith(label(worst))
        style = dict(weight="semibold") if strong else {}
        ax.plot([whole["net_sharpe"], r["net_sharpe"]], [y, y], color=tint(color, .35), lw=5, solid_capstyle="butt", zorder=2)
        ax.plot(r["net_sharpe"], y, "o", ms=8, color=color, mec=WHITE, mew=1.2, zorder=4)
        p.text(0, bottom + y, name, va="center", size=10.5, **style)
        p.text(4.42, bottom + y, num(r["net_sharpe"]), ha="right", va="center", size=10.5, **style)
        if shift:
            p.text(4.92, bottom + y, num(shift["sharpe_change"], plus=True), ha="right", va="center", size=9.8, **style)
            p.text(5.82, bottom + y, f"[{num(shift['ci_low'], plus=True)}, {num(shift['ci_high'], plus=True)}]", ha="right", va="center",
                   size=9, color=MUTED)
        p.text(6.5, bottom + y, pct(r["max_drawdown"], 1), ha="right", va="center", size=10.5, **style)
    y = bottom + height - .05 - 2 * pitch - .03
    p.line([0, 6.5], [y, y])

    x0 = 7.15
    p.panel(x0, "B", "Profit by pair, two sizing rules", "Net % of equity, each pair costed alone")
    order = sorted(d["profit"]["rescaled"], key=lambda k: -d["profit"]["rescaled"][k])
    p.key(x0, bottom + height + .13, [("Original book", "box", SLATE_SOFT), ("Rescaled sleeve", "box", NAVY)])
    ax = p.axes(x0 + .98, bottom, 2.55, height, grid=None, spines=())
    ax.set(xlim=(-.21, .355), ylim=(0, height))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.axvline(0, color=INK, lw=1)
    step = height / len(order)
    for i, pair in enumerate(order):
        y = height - step * (i + .5)
        p.text(x0, bottom + y, label(pair), va="center", size=10.5)
        for value, at, color in ((d["profit"]["original"][pair], y + .11, SLATE_SOFT), (d["profit"]["rescaled"][pair], y - .11, NAVY)):
            ax.barh(at, value, .19, color=color)
            ax.annotate(pct(value, 1, plus=True), (value, at), (4 if value > 0 else -4, 0), textcoords="offset points",
                        ha="left" if value > 0 else "right", va="center", size=9.5)
    return p.save("fig14_pairs_left_out.png")


ALL = [fig01, fig02, fig03, fig04, fig05, fig06, fig07, fig08, fig09, fig10, fig11, fig12, fig13, fig14]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("numbers", nargs="*", type=int, metavar="number", help="figures to draw, 1 to 14 (default all)")
    chosen = parser.parse_args().numbers or range(1, len(ALL) + 1)
    if not set(chosen) <= set(range(1, len(ALL) + 1)):
        parser.error("figures are numbered 1 to 14")
    FIGURES.mkdir(parents=True, exist_ok=True)
    clean = [ALL[n - 1]() for n in chosen]
    sys.exit(0 if all(clean) else 1)
