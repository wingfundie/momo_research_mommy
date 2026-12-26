"""Verified metrics for the crypto momentum monograph.

Recomputes what the report depends on from the frozen studies, then writes two files:
  ../data/verified_metrics.json  every figure, with null where a value is undefined
  ../data/report_tables.md       the same figures as numbered Markdown tables

Everything else is read only. A run takes about three minutes. From any folder:
  python reports/crypto_momentum_comprehensive_report/scripts/extract_all_metrics.py
"""
import copy
import hashlib
import json
import math
import platform
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True  # leave no __pycache__ behind in the project
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
REPO, DATA = HERE.parents[3], HERE.parents[1] / "data"
sys.path.insert(0, str(REPO))

from momo_bot.research.config import CARVER_BREAKOUT_HORIZONS, CARVER_BREAKOUT_TURNOVER
from momo_bot.research.study_metrics import REGIMES
from scripts.compare_runs import BLOCK, DRAWS, annual_sharpe, bootstrap_index
from scripts.execute_carver_breakout_v2 import EXPECTED_TURNOVER, HORIZONS, eligibility_path
from scripts.execute_complete_crypto_study import refit_indices
from scripts.execute_multi_sleeve_v2 import BOOKS, PAIRS, TS, XS, combine
from scripts.phase5 import (BPS, BREAKOUT_TURNOVER, BUFFER, CONTROLS, GOLD, MULTI_DIR, NO_GOLD, PAIRS_DIR, PIT, ROOT,
                            STATIC, TS_DIR, XS_DIR, Market, average, breakouts, full, metrics, signals)

START, END = REGIMES["full_2022_2026"]
YEARS = range(2022, 2027)
THREE, TWO = "three_sleeve_xs_ts_sym_pairs", "two_sleeve_xs_ts_sym"
WEIGHTS = {folder: ROOT / folder / f"{PIT}_weights.npz" for folder in (XS_DIR, TS_DIR)}
WEIGHTS[MULTI_DIR] = ROOT / MULTI_DIR / "weights.npz"
TICKERS_NEW, TICKERS_OLD = ROOT / "ticker_analytics_v3", ROOT / "ticker_analytics_v2_paxg"
MAJORS = [s + "USDT" for s in "BTC ETH SOL XRP BNB DOGE ADA LINK AVAX LTC ZEC HYPE PAXG".split()]
T0 = time.time()


# ---------------------------------------------------------------- helpers

def log(message):
    print(f"[{time.time() - T0:6.1f}s] {message}", flush=True)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def clean(x):
    """Plain JSON types. Undefined numbers become null and floats keep 10 significant digits."""
    if x is None or x is pd.NaT:
        return None
    if isinstance(x, pd.DataFrame):
        return clean(x.to_dict("records"))
    if isinstance(x, pd.Series):
        return clean(x.to_dict())
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (set, frozenset)):
        return [clean(v) for v in sorted(x)]
    if isinstance(x, (list, tuple, np.ndarray, pd.Index)):
        return [clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(f"{x:.10g}") if math.isfinite(x) else None
    if isinstance(x, datetime):
        return x.strftime("%Y-%m-%d") if x == x.replace(hour=0, minute=0, second=0, microsecond=0) else x.isoformat()
    return str(x)


CHECKS = []


def check(name, actual, expected, tol=0.0):
    """Record one cross-check. Any failure makes the run exit with an error.

    A value that is undefined on both sides is a match. One that is undefined on one side is a failure."""
    a, b = np.asarray(actual), np.asarray(expected)
    if a.dtype.kind in "iuf" and b.dtype.kind in "iuf":
        gap = math.inf
        if a.shape == b.shape:
            x, y = a.astype(float), b.astype(float)
            gap = float(np.max(np.where(np.isnan(x) & np.isnan(y), 0, np.abs(x - y)), initial=0))
        passed = gap <= tol
        shown = (a.item(), b.item()) if a.ndim == 0 else (f"{a.size:,} values", f"{b.size:,} values")
    else:
        gap, passed = None, bool(actual == expected)
        shown = actual, expected
    CHECKS.append(dict(check=name, actual=shown[0], expected=shown[1], tolerance=tol, largest_gap=gap, passed=passed))
    if not passed:
        log(f"FAILED CHECK {name}: {shown[0]} against {shown[1]}, gap {gap}")


FORMATS = {"int": (1, ",.0f", ""), "x1": (1, ",.1f", ""), "x2": (1, ",.2f", ""), "x3": (1, ".3f", ""),
           "x4": (1, ".4f", ""), "d3": (1, "+.3f", ""), "d2": (1, "+,.2f", ""), "pct": (100, ",.2f", "%"),
           "pct1": (100, ",.1f", "%"), "dpct": (100, "+,.2f", "%"), "sci": (1, ".1e", ""), "usdm": (1e-6, ",.1f", "M"),
           "rate": (100, "+.4f", "%"), "fee": (100, ".3f", "%")}


def show(value, kind):
    if value is None or value is pd.NaT or (isinstance(value, (float, np.floating)) and not math.isfinite(value)):
        return "n/a"
    if kind == "text":
        if isinstance(value, (bool, np.bool_)):
            return "yes" if value else "no"
        if isinstance(value, datetime):
            return value.strftime("%Y-%m-%d")
        return str(value).replace("|", "\\|")
    if kind == "sci" and value == 0:
        return "0"
    scale, spec, suffix = FORMATS[kind]
    out = format(value * scale, spec)
    return (out if re.search("[1-9]", out) else format(0.0, spec)) + suffix


class Doc:
    """Collect numbered Markdown tables."""

    def __init__(self):
        self.lines, self.contents, self.paths, self.chapter_no, self.table_no = [], [], [], 0, 0

    def chapter(self, title, *text):
        self.chapter_no, self.table_no = self.chapter_no + 1, 0
        self._heading(2, f"{self.chapter_no}. {title}")
        self.text(*text)

    def _heading(self, level, title):
        slug = re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")
        self.contents.append(f"{'  ' * (level - 2)}- [{title}](#{slug})")
        self.lines += [f"{'#' * level} {title}", ""]

    def text(self, *paragraphs):
        for p in paragraphs:
            self.lines += [p, ""]

    def bullets(self, items):
        self.lines += [f"- {x}" for x in items] + [""]

    def table(self, title, rows, columns, note=None, path=None):
        """columns are (key, header, format). path, or a tuple of paths, locates the same rows in the JSON file."""
        rows = rows.to_dict("records") if isinstance(rows, pd.DataFrame) else list(rows)
        self.table_no += 1
        self._heading(3, f"Table {self.chapter_no}.{self.table_no}. {title}")
        self.lines.append("| " + " | ".join(h for _, h, _ in columns) + " |")
        self.lines.append("|" + "|".join("---" if kind == "text" else "---:" for *_, kind in columns) + "|")
        self.lines += ["| " + " | ".join(show(r.get(k), kind) for k, _, kind in columns) + " |" for r in rows]
        self.lines.append("")
        if note:
            self.text(note)
        if path:
            paths = [path] if isinstance(path, str) else list(path)
            self.paths += paths
            self.text("JSON: " + ", ".join(f"`{p}`" for p in paths))


METRIC_COLUMNS = [
    ("net_sharpe", "Net Sharpe", "x3"), ("cagr", "CAGR", "pct"), ("annual_volatility", "Ann. vol", "pct"),
    ("max_drawdown", "Max DD", "pct"), ("annual_turnover", "Turnover/yr", "x2"), ("funding_return", "Funding", "dpct"),
    ("fees_return", "Fees", "pct"), ("slippage_return", "Slippage", "pct"), ("btc_beta", "BTC beta", "d3"),
    ("btc_corr", "BTC corr", "d3"), ("btc_alpha_ann", "Alpha/yr", "dpct"), ("btc_alpha_tstat", "Alpha t", "x2"),
    ("dsr", "DSR", "x3"), ("sharpe_se", "Sharpe SE", "x3")]
SHORT_COLUMNS = [c for c in METRIC_COLUMNS if c[0] in (
    "net_sharpe", "cagr", "annual_volatility", "max_drawdown", "annual_turnover", "funding_return", "btc_beta")]
NET_EXPOSURE = ("max_abs_net_exposure", "Max abs net", "sci")


def with_(columns, *first, last=()):
    return [*first, *columns, *last]


def daily_of(frame, name, column="strategy"):
    """One book's daily rows, indexed by date without a time zone."""
    d = frame[frame[column].eq(name)].set_index("timestamp")
    return d.tz_localize(None) if d.index.tz is not None else d


def detail(d, trials=1, bps=5):
    """phase5.metrics plus downside, cost and exposure figures. Sortino and Calmar follow research.pairs."""
    f = d.loc[d.gross_return.notna()]
    out = metrics(f, trials, bps)
    before = (f.gross_return + f.funding_return).to_numpy()
    cost = (f.fees + f.turnover * bps / 1e4).to_numpy()
    downside = np.sqrt(365 * np.mean(np.minimum(before - cost, 0) ** 2))
    out.update(sortino=out["annual_return"] / downside, calmar=out["cagr"] / -out["max_drawdown"],
               sharpe_before_costs=annual_sharpe(before), annual_price_return=f.gross_return.mean() * 365,
               annual_funding=f.funding_return.mean() * 365, annual_costs=cost.mean() * 365,
               mean_gross_exposure=f.gross_exposure.mean(), median_gross_exposure=f.gross_exposure.median(),
               max_gross_exposure=f.gross_exposure.max(), idle_capital=(1 - f.gross_exposure).clip(lower=0).mean())
    if "ex_ante_vol" in f:
        out.update(mean_ex_ante_vol=f.ex_ante_vol.mean(), median_ex_ante_vol=f.ex_ante_vol.median())
    return out


INDEX = {}


def paired(before, after):
    """Sharpe of after minus before, with the studies' own paired stationary bootstrap."""
    x, y = np.asarray(before, float), np.asarray(after, float)
    if len(x) not in INDEX:
        INDEX[len(x)] = bootstrap_index(len(x))
    i = INDEX[len(x)]
    shift = annual_sharpe(y[i]) - annual_sharpe(x[i])
    return dict(delta_sharpe=annual_sharpe(y) - annual_sharpe(x), ci_low=np.quantile(shift, .025),
                ci_high=np.quantile(shift, .975), share_of_draws_above_zero=(shift > 0).mean())


def replay(frame, summary, trials, name, keys=("universe", "strategy")):
    """Recompute a saved summary table from its saved daily rows."""
    fields = ["net_sharpe", "cagr", "annual_volatility", "max_drawdown", "annual_turnover", "funding_return",
              "fees_return", "slippage_return", "btc_beta", "btc_alpha_tstat", "dsr"]
    keys = [k for k in keys if k in summary]
    groups = dict(tuple(frame.groupby(keys, sort=False)))
    found, saved = [], []
    for row in summary.to_dict("records"):
        d = groups[tuple(row[k] for k in keys)].set_index("timestamp")
        d = d.tz_localize(None) if d.index.tz is not None else d
        r = metrics(full(d), trials)
        found.append([r[f] for f in fields])
        saved.append([row[f] for f in fields])
    check(f"{name}: {len(found)} books recomputed from daily rows", np.array(found), np.array(saved), 1e-9)


# ---------------------------------------------------------------- 1. universe

def universe(doc):
    folder = ROOT / GOLD
    manifest = read_json(folder / "pit_manifest.json")
    rules, coverage = manifest["membership"], manifest["funding_coverage"]
    close = pd.read_parquet(folder / "pit_close_prices.parquet")
    mask, low = (pd.read_parquet(folder / f"pit_universe_{s}.parquet") for s in ("10m", "1m"))
    old_mask = pd.read_parquet(ROOT / NO_GOLD / "pit_universe_10m.parquet")
    events = pd.read_parquet(folder / "pit_funding_events.parquet",
                             columns=["symbol", "funding_time", "mark_price_source"])
    traded, cutoff = close.notna(), close.index[-1]
    covered = np.zeros(close.shape, bool)
    row = (events.funding_time.dt.tz_localize(None).dt.normalize() - close.index[0]).dt.days.to_numpy()
    covered[row, close.columns.get_indexer(events.symbol)] = True
    first, last = (close.apply(f) for f in (pd.Series.first_valid_index, pd.Series.last_valid_index))
    gone = last[last < cutoff]
    ever = mask.any()
    sources = events.mark_price_source.value_counts()

    panel = dict(
        start=manifest["start"], cutoff=manifest["cutoff"], calendar_days=len(close), total_symbols=close.shape[1],
        delisted_symbols=len(gone), symbols_ever_eligible_10m=int(ever.sum()),
        symbols_never_eligible_10m=int((~ever).sum()), symbols_ever_eligible_1m=int(low.any().sum()),
        delisted_symbols_ever_eligible_10m=int(ever[gone.index].sum()), member_days_10m=int(mask.to_numpy().sum()),
        member_days_1m=int(low.to_numpy().sum()), member_days_10m_gold_free=int(old_mask.to_numpy().sum()),
        funding_events=len(events), traded_days=int(traded.to_numpy().sum()),
        covered_days=int((traded.to_numpy() & covered).sum()),
        uncovered_member_days=int((mask.to_numpy() & ~covered).sum()),
        cutoff_active_members=int(mask.iloc[-1].sum()))
    panel["coverage_pct"] = 100 * panel["covered_days"] / panel["traded_days"]
    for key in ("total_symbols", "delisted_symbols", "start", "cutoff"):
        check(f"PIT panel: {key} matches manifest", panel[key], manifest[key])
    for key in ("traded_days", "covered_days", "uncovered_member_days", "coverage_pct"):
        check(f"PIT panel: {key} matches manifest", panel[key], coverage[key], 1e-9)
    check("PIT panel: member_days_10m matches manifest", panel["member_days_10m"], coverage["member_days"])
    check("PIT panel: member_days_1m matches manifest", panel["member_days_1m"],
          manifest["verification"]["member_days_1m"])
    check("PIT panel: funding events match manifest", panel["funding_events"], coverage["events"])
    check("PIT panel: mark sources match manifest", sources.to_dict(), coverage["mark_sources"])
    check("PIT panel: delisted list matches manifest", set(gone.index), set(manifest["delisted"]))

    marks = [dict(source=k, events=v, share=v / len(events)) for k, v in sources.items()]
    ranks, key_rows, recomputed = manifest["verification"]["min_eligible_rank"], [], []
    for s, h in manifest["key_delisted"].items():
        x = close[s].dropna()
        recomputed.append([len(x), mask[s].sum(), x.iloc[-1] / x.iloc[-2] - 1])
        key_rows.append(dict(symbol=s, first=h["first"], last=h["last"], days_traded=h["days"],
                             member_days=h["member_days"], min_eligible_rank=ranks[s],
                             terminal_return=h["terminal_return"], return_last_30_days=x.iloc[-1] / x.iloc[-31] - 1,
                             drawdown_at_last_close=x.iloc[-1] / x.max() - 1))
    check("Key delisted contracts: days, member days and terminal returns", np.array(recomputed, float),
          np.array([[r["days_traded"], r["member_days"], r["terminal_return"]] for r in key_rows], float), 1e-12)

    # Survivorship: equal weight, gross, close to close.
    canonical = pd.read_pickle(ROOT.parent / "crypto_research_prices_1d.pkl")[manifest["static_members"]]
    daily = pd.DataFrame(dict(
        pit=close.pct_change(fill_method=None).where(mask).mean(axis=1),
        static=canonical.pct_change(fill_method=None).mean(axis=1).reindex(close.index)))
    equal_weight = []
    for year, d in daily.loc["2021":].groupby(daily.loc["2021":].index.year):
        pit, static = (1 + d).prod() ** (365 / len(d)) - 1
        equal_weight.append(dict(year=year, days=len(d), pit_return=pit, static_return=static,
                                 spread_pp=100 * (pit - static)))
        saved = manifest["annualized_equal_weight"][str(year)]
        check(f"Equal-weight returns {year}: PIT, static and spread", [pit, static, 100 * (pit - static)],
              [saved["pit_universe_10m"], saved["static_top100_fdv"], saved["pit_minus_static_pp"]], 1e-9)

    # Membership through time.
    count, month = mask.sum(axis=1), close.index.to_period("M")
    monthly = count.groupby(month).agg(["first", "min", "max"])
    for name, dates in (("contracts_listed_to_date", first), ("contracts_delisted_to_date", gone),
                        ("former_members_delisted_to_date", gone[ever[gone.index]])):
        monthly[name] = dates.dt.to_period("M").value_counts().reindex(monthly.index, fill_value=0).cumsum()
    monthly = monthly.rename(columns=dict(first="members_on_first_day", min="members_min", max="members_max"))
    monthly = monthly.rename_axis("month").reset_index().assign(month=lambda d: d.month.astype(str))
    since = count.loc[START:]
    member_stats = [dict(window=w, days=len(x), min=int(x.min()), max=int(x.max()), mean=x.mean(), median=x.median())
                    for w, x in (("since first member (2020-01-01)", count.loc["2020-01-01":]),
                                 ("study window and cutoff (2022-01-01 to 2026-12-21)", since),
                                 *((str(y), count[count.index.year == y]) for y in range(2020, 2027)))]
    key_months = ["2020-01", "2021-01", "2022-01", "2023-01", "2024-01", "2025-01", "2025-07", "2026-01", "2026-12"]
    yearly = [dict(year=y, listed=int((first.dt.year == y).sum()), delisted=int((gone.dt.year == y).sum()),
                   former_members_delisted=int((gone[ever[gone.index]].dt.year == y).sum()),
                   cumulative_listed=int((first.dt.year <= y).sum()), cumulative_delisted=int((gone.dt.year <= y).sum()),
                   cumulative_former_members_delisted=int((gone[ever[gone.index]].dt.year <= y).sum()))
              for y in range(2019, 2027)]

    # Gold.
    gold = close.PAXGUSDT.dropna()
    audit = [dict(month=k, rank=v["rank"], median_daily_volume_usd=v["median_usdt"], prior_days=v["prior_days"],
                  member=bool(mask.PAXGUSDT[k]),
                  rule="entry, rank 90 or better" if v["rank"] <= rules["entry_rank"] else "retained, rank 110 or better")
             for k, v in rules["paxg_eligible_months"].items()]
    lost, gained = ((a & ~b).sum().drop("PAXGUSDT") for a, b in ((old_mask, mask), (mask, old_mask)))
    paxg = dict(listing_date=gold.index[0], ninetieth_close=gold.index[89], first_eligible=audit[0]["month"],
                first_eligible_rank=audit[0]["rank"], first_eligible_median_volume_usd=audit[0]["median_daily_volume_usd"],
                first_eligible_prior_days=audit[0]["prior_days"], months_eligible=len(audit),
                member_days_to_cutoff=int(mask.PAXGUSDT.sum()),
                net_member_days_added=panel["member_days_10m"] - panel["member_days_10m_gold_free"],
                member_days_displaced=int(lost.sum()), member_days_gained_by_others=int(gained.sum()),
                displaced_symbols=lost[lost > 0].sort_values(ascending=False).to_dict(), monthly_audit=audit)
    check("PAXG: first member day is the first eligible month", str(mask.PAXGUSDT.idxmax().date()), audit[0]["month"])
    check("PAXG: member in every audited month", all(r["member"] for r in audit), True)
    check("PAXG: member-day changes add up to the net change", paxg["member_days_to_cutoff"] - paxg["member_days_displaced"]
          + paxg["member_days_gained_by_others"], paxg["net_member_days_added"])
    ftt = [dict(month=k, rank=v["rank"], median_daily_volume_usd=v["median_usdt"], prior_days=v["prior_days"],
                member=bool(mask.FTTUSDT[k])) for k, v in rules["ftt_eligible_months"].items()]
    metals, euro, failed = {"XAG", "XAU", "XAUT"}, {"EUR", "EURC"}, {"USTC"}
    excluded = [dict(base=b, reason="metal contract" if b in metals else "euro peg" if b in euro else
                     "failed dollar stablecoin" if b in failed else "dollar stablecoin") for b in rules["excluded_bases"]]
    out = dict(panel=panel, mark_price_sources=marks, key_delisted=key_rows, ftt_rank_audit=ftt,
               equal_weight_returns=equal_weight, member_count_stats=member_stats, monthly=monthly,
               listings_by_year=yearly, paxg=paxg, excluded_bases=excluded,
               membership_rules={k: rules[k] for k in ("floors_usdt", "median_days", "minimum_history", "entry_rank",
                                                       "exit_rank", "cap", "method")},
               days_without_settlement=coverage["dates_without_settlements"],
               unavailable_candidates=manifest["unavailable_candidates"], funding_notes=manifest["funding_notes"])

    doc.chapter("Point-in-time universe and data plumbing",
                "Binance USD-M perpetuals quoted in USDT, daily UTC candles. Membership is rebuilt on the first day of "
                "each month from completed history only: at least 90 prior closes, a 30-day median daily volume of $10M "
                "or more, entry at rank 90 or better, exit past rank 110, at most 100 names.")
    labels = [("Archive start", "start", "text"), ("Cutoff", "cutoff", "text"), ("Contracts, total", "total_symbols", "int"),
              ("Contracts delisted before the cutoff", "delisted_symbols", "int"),
              ("Contracts ever eligible, $10M floor", "symbols_ever_eligible_10m", "int"),
              ("Contracts never eligible, $10M floor", "symbols_never_eligible_10m", "int"),
              ("Delisted contracts that were once eligible", "delisted_symbols_ever_eligible_10m", "int"),
              ("Member-days, $10M floor", "member_days_10m", "int"), ("Member-days, $1M floor", "member_days_1m", "int"),
              ("Member-days, $10M floor, gold-free v2 mask", "member_days_10m_gold_free", "int"),
              ("Funding settlements", "funding_events", "int"), ("Traded contract-days", "traded_days", "int"),
              ("Traded contract-days with a settlement", "covered_days", "int"), ("Coverage (%)", "coverage_pct", "x4"),
              ("Member-days without a settlement", "uncovered_member_days", "int"),
              ("Members at the cutoff", "cutoff_active_members", "int")]
    doc.table("Panel size and funding coverage", [dict(item=a, value=show(panel[b], c)) for a, b, c in labels],
              [("item", "Item", "text"), ("value", "Value", "text")],
              "The four traded days without a settlement are BTCUSDT 2019-09-08 and 2019-09-09, JUPUSDT 2024-01-31 and "
              "USDCUSDT 2023-03-12. None falls on a member-day.", "universe.panel")
    doc.table("Mark-price source of each funding settlement", marks,
              [("source", "Source", "text"), ("events", "Settlements", "int"), ("share", "Share", "pct")],
              "`kline_proxy` uses a trade price, the hourly or daily open, where no historical mark was available.",
              "universe.mark_price_sources")
    doc.table("Key delisted contracts", key_rows,
              [("symbol", "Contract", "text"), ("first", "First day", "text"), ("last", "Last day", "text"),
               ("days_traded", "Days traded", "int"), ("member_days", "Member-days", "int"),
               ("min_eligible_rank", "Best rank", "int"), ("terminal_return", "Last-day return", "dpct"),
               ("return_last_30_days", "Last 30 days", "dpct"), ("drawdown_at_last_close", "Below peak close", "dpct")],
              "The last-day return is the final close over the close before it. It is not a lifetime or delisting loss. "
              "FTT never became a member: its best rank was 92 against an entry limit of 90, so the rule excluded it.",
              "universe.key_delisted")
    doc.table("FTT rank audit", ftt, [("month", "Month", "text"), ("rank", "Rank", "int"),
                                      ("median_daily_volume_usd", "Median daily volume ($)", "usdm"),
                                      ("prior_days", "Prior closes", "int"), ("member", "Member", "text")],
              path="universe.ftt_rank_audit")
    doc.table("Equal-weight annual returns, point-in-time against today's top 100", equal_weight,
              [("year", "Year", "text"), ("days", "Days", "int"), ("pit_return", "PIT universe", "dpct"),
               ("static_return", "Static top 100", "dpct"), ("spread_pp", "PIT minus static (pp)", "d2")],
              "Gross, close to close, annualized to 365 days. 2026 runs to 21 December (355 days). Different selection "
              "rules (volume against fully diluted value) also contribute, so the spread is not survivorship alone.",
              "universe.equal_weight_returns")
    doc.table("Active members per day", member_stats,
              [("window", "Window", "text"), ("days", "Days", "int"), ("min", "Min", "int"), ("max", "Max", "int"),
               ("mean", "Mean", "x1"), ("median", "Median", "x1")],
              f"At the cutoff {panel['cutoff_active_members']} contracts are active.", "universe.member_count_stats")
    doc.table("Members and cumulative delistings on key dates", monthly[monthly.month.isin(key_months)],
              [("month", "Month", "text"), ("members_on_first_day", "Members on day 1", "int"),
               ("contracts_listed_to_date", "Listed to date", "int"),
               ("contracts_delisted_to_date", "Delisted to date", "int"),
               ("former_members_delisted_to_date", "Of which former members", "int")],
              "Listing and delisting counts include the whole month shown. The JSON holds all 88 months.",
              "universe.monthly")
    doc.table("Listings and delistings by year", yearly,
              [("year", "Year", "text"), ("listed", "Listed", "int"), ("delisted", "Delisted", "int"),
               ("former_members_delisted", "Former members delisted", "int"),
               ("cumulative_listed", "Cumulative listed", "int"), ("cumulative_delisted", "Cumulative delisted", "int"),
               ("cumulative_former_members_delisted", "Cumulative former members", "int")],
              path="universe.listings_by_year")
    doc.table("PAXG admission timeline",
              [dict(step=a, value=show(paxg[b], c)) for a, b, c in (
                  ("Binance perpetual listed", "listing_date", "text"), ("90th completed close", "ninetieth_close", "text"),
                  ("First eligible month", "first_eligible", "text"), ("Rank in that month", "first_eligible_rank", "int"),
                  ("30-day median daily volume ($)", "first_eligible_median_volume_usd", "usdm"),
                  ("Prior closes in that month", "first_eligible_prior_days", "int"),
                  ("Months eligible through December 2026", "months_eligible", "int"),
                  ("PAXG member-days through the cutoff", "member_days_to_cutoff", "int"),
                  ("Member-days other contracts lost", "member_days_displaced", "int"),
                  ("Member-days other contracts gained", "member_days_gained_by_others", "int"),
                  ("Net member-days added", "net_member_days_added", "int"))],
              [("step", "Step", "text"), ("value", "Value", "text")],
              "PAXG takes up a rank, so contracts near the entry and exit limits move as well.", "universe.paxg")
    doc.table("PAXG monthly eligibility audit", audit,
              [("month", "Month", "text"), ("rank", "Rank", "int"),
               ("median_daily_volume_usd", "Median daily volume ($)", "usdm"), ("prior_days", "Prior closes", "int"),
               ("rule", "Admitted by", "text")], path="universe.paxg.monthly_audit")
    doc.table("Excluded bases", excluded, [("base", "Base", "text"), ("reason", "Reason", "text")],
              "PAXG is the one gold contract kept. XAUT tracks the same ounce.", "universe.excluded_bases")
    return out


# ---------------------------------------------------------------- 2. research progression

VERSIONS = {"v2": ("multi_sleeve_v2", "gold-free universe, Carver's turnover table in the breakout cost filter"),
            "v2_paxg": ("multi_sleeve_v2_paxg", "PAXG admitted point in time"),
            "v3": (MULTI_DIR, "breakout cost filter uses turnover measured in these books")}


def progression(doc):
    summaries, dailies = {}, {}
    for tag, (folder, _) in VERSIONS.items():
        summaries[tag] = pd.read_csv(ROOT / folder / "combined_summary.csv")
        dailies[tag] = pd.read_parquet(ROOT / folder / "daily_state.parquet")
        replay(dailies[tag], summaries[tag], 9, folder)
    wide = pd.DataFrame({t: s.set_index("strategy").net_sharpe for t, s in summaries.items()})
    steps = [dict(strategy=k, **r, paxg_step=r["v2_paxg"] - r["v2"], cost_filter_step=r["v3"] - r["v2_paxg"],
                  total=r["v3"] - r["v2"]) for k, r in wide.to_dict("index").items()]

    impact, folds = {}, []
    for name, folder, file, placement in (
            ("paxg", "multi_sleeve_v2_paxg", "paxg_impact", "three_sleeve_gold_placement"),
            ("cost_filter", MULTI_DIR, "cost_filter_impact", "three_sleeve_filter_placement")):
        d = pd.read_csv(ROOT / folder / f"{file}.csv")
        meta = read_json(ROOT / folder / f"{file}_manifest.json")
        moved = d[~d.study.str.startswith(("multi", "three")) & d.delta_sharpe.abs().gt(1e-9)]
        breadth = [dict(study=s, window=w, books_moved=len(x), median_delta=x.delta_sharpe.median(),
                        min_delta=x.delta_sharpe.min(), max_delta=x.delta_sharpe.max(),
                        interval_above_zero=int(x.delta_ci_low.gt(0).sum()),
                        interval_below_zero=int(x.delta_ci_high.lt(0).sum()))
                   for (s, w), x in moved.groupby(["study", "window"], sort=False)]
        impact[name] = dict(windows=meta["windows"], bootstrap=meta["bootstrap"],
                            multi_sleeve=d[d.study.str.startswith("multi")], placement=d[d.study.eq(placement)],
                            sleeve_studies=d[~d.study.str.startswith(("multi", "three"))], breadth=breadth)
        folds += [dict(change=name, study=s, folds_with_different_picks=y)
                  for s, y in meta["walk_forward_folds_with_different_picks"].items()]
    # Repeat the headline bootstrap from the saved daily rows.
    for name, a, b in (("paxg", "v2", "v2_paxg"), ("cost_filter", "v2_paxg", "v3")):
        x, y = (full(daily_of(dailies[t], THREE)).net_return for t in (a, b))
        found, row = paired(x, y), impact[name]["multi_sleeve"].query("strategy == @THREE and window == 'full_2022_2026'")
        check(f"{name}: three-sleeve bootstrap interval repeated",
              [found["delta_sharpe"], found["ci_low"], found["ci_high"]],
              row[["delta_sharpe", "delta_ci_low", "delta_ci_high"]].to_numpy()[0], 1e-9)
    role = pd.read_csv(ROOT / "multi_sleeve_v2_paxg/paxg_position.csv")
    out = dict(versions={t: dict(folder=f, change=c) for t, (f, c) in VERSIONS.items()}, sharpe_steps=steps,
               summaries=summaries, paxg_impact=impact["paxg"], cost_filter_impact=impact["cost_filter"],
               changed_folds=folds, paxg_role=role, phase6=phase6(), v1=early_studies())

    doc.chapter("Research progression",
                "Three frozen builds share prices, costs, funding and dates. `v2` has no gold. `v2_paxg` admits PAXG point "
                "in time. `v3` also replaces Carver's published breakout turnover with turnover measured in these books. "
                "The nine strategy books and the BTC benchmark run from 2022-01-01 to 2026-12-20, 1,815 realized days.")
    doc.table("Net Sharpe by build", steps,
              [("strategy", "Book", "text"), ("v2", "v2", "x3"), ("v2_paxg", "v2_paxg", "x3"), ("v3", "v3", "x3"),
               ("paxg_step", "PAXG step", "d3"), ("cost_filter_step", "Cost-filter step", "d3"), ("total", "Total", "d3")],
              "Pairs books hold no PAXG and no breakout filter, so they do not move.", "progression.sharpe_steps")
    for tag, (folder, change) in VERSIONS.items():
        doc.table(f"Full-period metrics, {tag}", summaries[tag], with_(METRIC_COLUMNS, ("strategy", "Book", "text")),
                  f"`{folder}`: {change}. Funding, fees and slippage are cumulative sums of daily returns.",
                  f"progression.summaries.{tag}")
    for name, title, before, after in (("paxg", "PAXG", "no_gold", "paxg"),
                                       ("cost_filter", "Corrected cost filter", "old_filter", "new_filter")):
        columns = [("window", "Window", "text"), ("days", "Days", "int"), (f"net_sharpe_{before}", "Before", "x3"),
                   (f"net_sharpe_{after}", "After", "x3"), ("delta_sharpe", "Change", "d3"),
                   ("delta_ci_low", "95% low", "d3"), ("delta_ci_high", "95% high", "d3"),
                   ("daily_correlation", "Daily corr", "x4")]
        rows = impact[name]["multi_sleeve"]
        doc.table(f"{title}: paired Sharpe change, full period", rows[rows.window.eq("full_2022_2026")],
                  [("strategy", "Book", "text"), *columns[1:]],
                  "Paired stationary bootstrap, 4,000 draws, 20-day mean block.",
                  f"progression.{name}_impact.multi_sleeve")
        doc.table(f"{title}: three-sleeve book by window", rows[rows.strategy.eq(THREE)], columns,
                  path=f"progression.{name}_impact.multi_sleeve")
        doc.table(f"{title}: where the change is applied, three-sleeve book",
                  impact[name]["placement"][impact[name]["placement"].window.isin(
                      ["full_2022_2026", "since_paxg_2025_07"])], [("strategy", "Applied in", "text"), *columns],
                  "`everywhere` reproduces the saved book. The other rows change one sleeve and leave the rest.",
                  f"progression.{name}_impact.placement")
    below = [f"`{r.strategy}` ({r.delta_sharpe:+.4f})" for v in impact.values() for r in v["sleeve_studies"].query(
        "window == 'full_2022_2026' and delta_ci_high < 0").itertuples() if abs(r.delta_sharpe) > 1e-9]
    doc.table("Breadth of the change across single-sleeve studies, full period",
              [dict(change=n, **r) for n in impact for r in impact[n]["breadth"] if r["window"] == "full_2022_2026"],
              [("change", "Change", "text"), ("study", "Study", "text"), ("books_moved", "Books moved", "int"),
               ("median_delta", "Median change", "d3"), ("min_delta", "Min", "d3"), ("max_delta", "Max", "d3"),
               ("interval_above_zero", "95% interval above 0", "int"),
               ("interval_below_zero", "95% interval below 0", "int")],
              f"Counts include the three walk-forward books. Books with an interval below zero: {', '.join(below) or 'none'}.",
              ("progression.paxg_impact.breadth", "progression.cost_filter_impact.breadth"))
    doc.table("Walk-forward folds whose picks changed",
              [dict(r, folds=", ".join(map(str, r["folds_with_different_picks"]))) for r in folds],
              [("change", "Change", "text"), ("study", "Study", "text"), ("folds", "Folds", "text")],
              path="progression.changed_folds")
    doc.table("What PAXG did inside the v2_paxg books, 2025-07-01 to 2026-12-20", role,
              [("book", "Book", "text"), ("days", "Days", "int"), ("mean_abs_weight", "Mean abs weight", "pct"),
               ("max_abs_weight", "Max abs weight", "pct"), ("share_long", "Share of days long", "pct1"),
               ("share_of_gross", "Share of gross", "pct"), ("share_of_risk", "Share of risk", "pct"),
               ("net_contribution", "Net contribution", "dpct"), ("contribution_sharpe", "Contribution Sharpe", "x3"),
               ("book_net_return", "Book net return (sum)", "dpct")], path="progression.paxg_role")

    p6, v1 = out["phase6"], out["v1"]
    doc.table("Phase 6 remediation evidence (gold-free v2)",
              [dict(item=a, value=b) for a, b in (
                  ("Automated tests passed", p6["tests_passed"]),
                  ("Commands that ended with exit code 0", f"{p6['commands_passed']} of {p6['commands_run']}"),
                  ("Price and turnover replays passed", p6["price_and_turnover_replays"]),
                  ("Future member admissions removed from the IC20 fit", p6["ic20_future_admissions_removed"]),
                  ("Terminal labels, of which available by the last refit",
                   f"{p6['terminal_labels']}, {p6['terminal_labels_available']}"),
                  ("Pairs beta check, spec-days", f"{p6['pairs_beta_spec_days']:,}"),
                  ("Pairs beta check, largest residual", f"{p6['pairs_beta_largest_residual']:.1e}"),
                  ("Books whose headline metrics changed", p6["headline_books_changed"]),
                  ("Largest absolute Sharpe change among them", f"{p6['largest_sharpe_change']:.4f}"),
                  ("Metric values changed across all tables", f"{p6['metric_values_changed']:,}"),
                  ("Static symbols missing funding on 20 and 21 December", p6["funding_failures"]))],
              [("item", "Item", "text"), ("value", "Value", "text")],
              "Source: `outputs/phase6_remediation`. The changed books are the IC20 and beta-neutral pairs specs.",
              "progression.phase6")
    doc.table("Earlier v1 studies, all on the static snapshot", v1["studies"],
              [("study", "Study", "text"), ("configurations", "Configurations", "int"),
               ("portfolio_assets", "Assets held", "int"), ("fit_assets", "Assets fitted", "int"),
               ("data_cutoff", "Data cutoff", "text"), ("note", "Note", "text")],
              "None of these used a point-in-time universe. Treat their Sharpe ratios as exploratory.",
              "progression.v1.studies")
    doc.table("v1 selections: validation against the 2026 holdout", v1["selections"],
              [("study", "Study", "text"), ("model", "Selected model", "text"),
               ("validation_sharpe", "2024-25 Sharpe", "x3"), ("holdout_sharpe", "2026 Sharpe", "x3"),
               ("holdout_max_drawdown", "2026 max DD", "pct")],
              "Selected on 2024-25 at taker fees and 5 bps, then opened on 2026 through 18 September.",
              "progression.v1.selections")
    doc.table("v1 nested walk-forward results, stitched 2022 to September 2026", v1["stitched"],
              [("study", "Study", "text"), ("variant", "Training window", "text"), ("strategy", "Strategy", "text"),
               ("net_sharpe", "Net Sharpe", "x3"), ("annual_return", "Ann. return", "dpct"),
               ("max_drawdown", "Max DD", "pct"), ("annual_turnover", "Turnover/yr", "x1")],
              path="progression.v1.stitched")
    t = v1["turning_points"]
    doc.text(f"**Turning-point diagnostic** (`reports/xsec20_turning_points`). Retrospective study of the live "
             f"`{t['model']}` signal on {len(t['assets'])} assets with a snapshot cutoff of {t['snapshot_cutoff'][:10]}. "
             f"It scored {t['events']:,} signal events against {t['labels']:,} labelled turns. Its own stated limits: "
             f"{'; '.join(t['limitations'])}. JSON: `progression.v1.turning_points`")
    doc.paths.append("progression.v1.turning_points")
    return out, dailies["v3"]


def phase6():
    folder = REPO / "outputs/phase6_remediation"
    text = (folder / "verification.txt").read_text(encoding="utf-8", errors="replace")

    def grab(pattern, cast=int):
        return cast(re.search(pattern, text).group(1))

    exits = [int(x) for x in re.findall(r"\[exit (\d+)\]", text)]
    headline = pd.read_csv(folder / "headline_metrics.csv")
    shift = headline.net_sharpe_after - headline.net_sharpe_before
    return dict(
        tests_passed=grab(r"(\d+) passed"), commands_run=len(exits), commands_passed=exits.count(0),
        price_and_turnover_replays=text.count("Price and turnover replay PASS"),
        ic20_future_admissions_removed=grab(r"removed (\d+)"), terminal_labels=grab(r"terminal labels (\d+)"),
        terminal_labels_available=grab(r"available by last refit (\d+)"),
        pairs_beta_spec_days=grab(r"spec-days (\d+)"),
        pairs_beta_largest_residual=grab(r"spec-days \d+ max abs residual ([\d.e+-]+)", float),
        funding_failures=sum(int(n) for n in re.findall(r"^\d{4}-\d\d-\d\d: (\d+)/100 failures", text, re.M)),
        headline_books_changed=len(headline), largest_sharpe_change=shift.abs().max(),
        headline=headline[["study", "universe", "strategy", "net_sharpe_before", "net_sharpe_after"]],
        metric_values_changed=sum(1 for _ in open(folder / "changed_metrics.csv", encoding="utf-8")) - 1)


def early_studies():
    """Short record of the static-universe studies that came first. Personal account data is left out."""
    studies, selections, stitched = [], [], []
    for name, note in (("complete_results", "EWMAC, breakout and cross-section grid"),
                       ("complete_results_carver5_v2", "five Carver breakout horizons with a cost filter")):
        j = read_json(ROOT / name / "study_manifest.json")
        studies.append(dict(study=name, configurations=j["configuration_count"], portfolio_assets=j["portfolio_assets"],
                            fit_assets=j["fit_universe_assets"], data_cutoff=j["holdout_period"][1][:10], note=note))
        table = pd.read_parquet(ROOT / name / "tested_configurations.parquet", columns=[
            "config_id", "family", "validation_net_sharpe", "holdout_2026_net_sharpe", "holdout_2026_max_drawdown"])
        picked = {x["config_id"]: x["config"]["model"] for x in read_json(ROOT / name / "selected_configurations.json")}
        selections += [dict(study=name, family=r.family, model=picked[r.config_id],
                            validation_sharpe=r.validation_net_sharpe, holdout_sharpe=r.holdout_2026_net_sharpe,
                            holdout_max_drawdown=r.holdout_2026_max_drawdown)
                       for r in table[table.config_id.isin(picked)].itertuples()]
    j = read_json(ROOT / "cross_sectional_trend_v1/study_manifest.json")
    studies.append(dict(study="cross_sectional_trend_v1", configurations=j["standard_candidate_rows"],
                        portfolio_assets=j["portfolio_assets"], fit_assets=j["fit_assets"],
                        data_cutoff=j["data_cutoff"][:10],
                        note=f"{j['rolling_candidate_fold_rows']:,} rolling candidate-fold rows"))
    chosen = pd.read_parquet(ROOT / "cross_sectional_trend_v1/standard_selected_metrics.parquet")
    for (family, model), d in chosen.groupby(["family", "model"], sort=False):
        d = d.set_index("period")
        a, b = (d[d.index.str.contains(p)].iloc[0] for p in ("valid", "holdout"))
        selections.append(dict(study="cross_sectional_trend_v1", family=family, model=model,
                               validation_sharpe=a.net_sharpe, holdout_sharpe=b.net_sharpe,
                               holdout_max_drawdown=b.max_drawdown))
    j = read_json(REPO / "reports/production_like_walkforward_v1/study_manifest.json")
    studies.append(dict(study="production_like_walkforward_v1", configurations=j["tested_configuration_count"],
                        portfolio_assets=j["portfolio_assets"], fit_assets=j["fit_assets"],
                        data_cutoff=j["latest_shadow_data_cutoff"][:10],
                        note=f"{j['candidate_fold_scores']:,} candidate-fold scores, static snapshot fallback"))
    scenarios = pd.read_parquet(ROOT / "results/scenario_results.parquet", columns=["net_sharpe"])
    studies.append(dict(study="results", configurations=len(scenarios), portfolio_assets=None, fit_assets=None,
                        data_cutoff=None, note=f"first scenario sweep, best in-sample Sharpe {scenarios.net_sharpe.max():.2f}"))
    fields = ["strategy", "net_sharpe", "annual_return", "annual_volatility", "max_drawdown", "annual_turnover", "funding"]
    for name, file in (("production_like_walkforward_v1", "stitched_oos_metrics"),
                       ("cross_sectional_trend_v1", "rolling_stitched_metrics")):
        d = pd.read_parquet(ROOT / name / f"{file}.parquet")
        d = d[~d.strategy.str.contains("slot")]
        d["variant"] = d.get("variant", pd.Series("nested_rolling_730d", d.index))
        stitched += d[["variant", *fields]].assign(study=name).to_dict("records")
    folds = pd.read_parquet(ROOT / "production_like_walkforward_v1/outer_fold_metrics.parquet")
    folds = folds[folds.strategy.eq("combined_50_50")][["variant", "fold", "net_sharpe", "annual_return", "max_drawdown"]]
    folder = REPO / "reports/xsec20_turning_points"
    turning = read_json(folder / "manifest.json")
    seen = pd.read_csv(folder / "coverage.csv")
    return dict(studies=studies, selections=selections, stitched=stitched, combined_folds=folds,
                universe_fallback=j["current_universe_historical_fallback"],
                turning_points=dict({k: turning[k] for k in ("model", "snapshot_cutoff", "ohlc_common_cutoff", "assets",
                                                             "horizons", "round_trip_cost", "limitations")},
                                    events=int(seen.events.sum()), labels=int(seen.labels.sum())))


# ---------------------------------------------------------------- 3. cross-sectional sleeve

def settlement_table(m):
    """Every settlement in the engine's names, with the same mark, opening price and day rules as the engine."""
    e = pd.read_parquet(ROOT / GOLD / "pit_funding_events.parquet",
                        columns=["symbol", "funding_time", "funding_rate", "mark_price", "mark_price_source"])
    e = e[e.symbol.isin(m.names) & e.mark_price_source.ne("prelisting_first_mark_not_tradable")]
    stamp = e.funding_time.dt.round("min").dt.tz_localize(None)
    day = stamp.dt.normalize()
    midnight = stamp.eq(day).to_numpy()
    t = (day - m.index[0]).dt.days.to_numpy()
    s = m.c.columns.get_indexer(e.symbol)
    ref = t - midnight  # A midnight settlement belongs to the position held through the previous day.
    price = m.o.to_numpy()[ref.clip(min=0), s]
    keep = (ref >= 0) & (price > 0)
    return dict(t=t[keep], s=s[keep], ref=ref[keep], midnight=midnight[keep], rate=e.funding_rate.to_numpy()[keep],
                notional=(e.mark_price.to_numpy()[keep] / price[keep]))


def funding_legs(m, w, events):
    """Split a book's funding into long and short legs, settlement by settlement."""
    n = len(m.names)

    def dense(x):
        out = np.zeros((len(m.index), n + 1))
        out[m.rows, m.ids] = x
        return out[:, :-1]

    held, last_day = dense(w), dense(m.terminal) > 0
    t, s, ref = events["t"], events["s"], events["ref"]
    weight = held[ref, s] * ~(events["midnight"] & last_day[ref, s])
    size = weight * events["notional"]
    flow = -size * events["rate"]
    daily = np.bincount(t, flow, minlength=len(m.index))
    saved = m.account(w).funding_return.to_numpy()
    a, b = m.index.get_loc(START), m.index.get_loc(END)
    inside = (t >= a) & (t <= b) & (weight != 0)
    f = pd.DataFrame(dict(year=m.index.year.to_numpy()[t[inside]], day=t[inside], symbol=np.asarray(m.names)[s[inside]],
                          leg=np.where(weight[inside] > 0, "long", "short"), rate=events["rate"][inside],
                          size=np.abs(size[inside]), flow=flow[inside]))
    span = slice(a, b + 1)
    notional = pd.DataFrame(dict(long=np.clip(held, 0, None).sum(1)[span], short=-np.clip(held, None, 0).sum(1)[span]),
                            m.index[span])

    def summarize(d, leg, days):
        """effective_rate_annual is positive when longs pay and shorts receive."""
        x = notional[leg].loc[days]
        per_day = d.groupby(["day", "symbol"]).rate.sum() * 365
        return dict(leg=leg, net=d.flow.sum(), received=d.flow.clip(lower=0).sum(), paid=d.flow.clip(upper=0).sum(),
                    settlements=len(d), share_of_settlements_received=d.flow.gt(0).mean(),
                    mean_rate=d.rate.mean(), median_rate=d.rate.median(),
                    size_weighted_rate=np.average(d.rate, weights=d["size"]),
                    mean_contract_day_rate_annual=per_day.mean(), median_contract_day_rate_annual=per_day.median(),
                    mean_notional=x.mean(),
                    effective_rate_annual=(-1 if leg == "long" else 1) * d.flow.sum() / x.mean() / len(x) * 365)

    legs = [summarize(d, leg, slice(None)) for leg, d in f.groupby("leg")]
    by_year = [dict(year=year, **summarize(d, leg, str(year))) for (year, leg), d in f.groupby(["year", "leg"])]
    net_by_year = f.pivot_table(index="leg", columns="year", values="flow", aggfunc="sum").rename(columns=str)
    net_by_year.loc["both"] = net_by_year.sum()
    net_by_year["total"] = net_by_year.sum(axis=1)
    edges = [-np.inf, -.001, -.0001, 0, .0001, .0005, np.inf]
    names = ["-0.10% or lower", "-0.10% to -0.01%", "-0.01% to 0", "0 to 0.01%", "0.01% to 0.05%", "above 0.05%"]
    f["bucket"] = pd.cut(f.rate, edges, labels=names)
    buckets = [dict(bucket=b, settlements=len(d), share_of_settlements=len(d) / len(f), net=d.flow.sum(),
                    **{f"{leg}_{k}": x for leg in ("long", "short") for k, x in (
                        ("settlements", int(d.leg.eq(leg).sum())), ("net", d.flow[d.leg.eq(leg)].sum()))})
               for b, d in f.groupby("bucket", observed=False)]
    symbols = f.groupby(["leg", "symbol"]).flow.sum().rename("net").reset_index().sort_values("net", ascending=False)
    return dict(legs=legs, net_by_year=net_by_year.reset_index(), by_year=by_year, by_rate=buckets,
                top_receipts=symbols.head(12), top_payments=symbols.tail(12),
                total=f.flow.sum(), engine_total=float(saved[span].sum()),
                largest_daily_gap=float(np.abs(daily - saved)[:-1].max()))


def cross_sectional(doc, m):
    folder = ROOT / XS_DIR
    manifest = read_json(folder / "study_manifest.json")
    summary, stitched, folds, regimes, stress, ledger = (pd.read_csv(folder / f"{f}.csv") for f in (
        "summary", "rolling_stitched_metrics", "outer_fold_metrics", "regime_breakdown", "slippage_sensitivity",
        "rolling_selection_ledger"))
    daily = pd.read_parquet(folder / "daily_state.parquet")
    replay(daily, summary, 36, XS_DIR)
    replay(daily, stitched, 36, f"{XS_DIR} walk-forward")
    pit, static = (summary[summary.universe.eq(u)].reset_index(drop=True) for u in (PIT, STATIC))

    both = pit.merge(static, on="strategy", suffixes=("_pit", "_static"))
    gap = both.net_sharpe_static - both.net_sharpe_pit
    comparison = dict(books=len(both), mean_sharpe_pit=both.net_sharpe_pit.mean(),
                      mean_sharpe_static=both.net_sharpe_static.mean(), mean_gap=gap.mean(), median_gap=gap.median(),
                      min_gap=gap.min(), max_gap=gap.max(), books_static_higher=int((gap > 0).sum()),
                      rank_correlation=both.net_sharpe_pit.corr(both.net_sharpe_static, method="spearman"),
                      funding_min_pit=pit.funding_return.min(), funding_max_pit=pit.funding_return.max(),
                      best_pit=pit.loc[pit.net_sharpe.idxmax(), "strategy"],
                      worst_pit=pit.loc[pit.net_sharpe.idxmin(), "strategy"])
    production = []
    for name in XS:
        a, b = (full(daily_of(daily[daily.universe.eq(u)], name)).net_return for u in (PIT, STATIC))
        production.append(dict(strategy=name, pit_sharpe=annual_sharpe(a.to_numpy()),
                               static_sharpe=annual_sharpe(b.to_numpy()), **paired(a, b)))

    residual = daily[daily.neutrality.notna()].assign(gap=lambda d: d.neutrality_residual.abs())
    neutrality = []
    for (u, mode), d in residual.groupby(["universe", "neutrality"]):
        saved = manifest["universes"][u]["neutrality_checks"]
        neutrality.append(dict(universe=u, mode=mode, books=d.strategy.nunique(), max_abs_residual=d.gap.max(),
                               manifest_max=max(v for k, v in saved.items() if f"__{mode}__" in k),
                               max_abs_net_exposure=full(d.set_index("timestamp").sort_index()).net_exposure.abs().max()))
        check(f"Neutrality residual {u} {mode} at or below 1e-8", neutrality[-1]["max_abs_residual"] < 1e-8, True)

    controls = [dict(universe=u, family=f, neutrality=n, **{f"{c}_{k}": d.set_index("turnover_control")[k][c]
                                                            for c in CONTROLS for k in ("net_sharpe", "annual_turnover")})
                for (u, f, n), d in summary.groupby(["universe", "family", "neutrality"], sort=False)]
    control_means = [dict(universe=u, turnover_control=c, books=len(d), net_sharpe=d.net_sharpe.mean(), cagr=d.cagr.mean(),
                          annual_turnover=d.annual_turnover.mean(), fees_and_slippage=(d.fees_return + d.slippage_return).mean(),
                          max_drawdown=d.max_drawdown.mean())
                     for (u, c), d in summary.groupby(["universe", "turnover_control"], sort=False)]

    events = settlement_table(m)
    funding = {}
    for name in XS:
        funding[name] = funding_legs(m, m.load(WEIGHTS[XS_DIR], name), events)
        row = pit.set_index("strategy").loc[name]
        check(f"Funding legs of {name} add up to the saved total", funding[name]["total"], row.funding_return, 1e-9)
        check(f"Funding legs of {name} match the engine every day", funding[name]["largest_daily_gap"], 0, 1e-12)
    # What the whole eligible universe paid, for scale.
    paid = -(m.same_full + m.mid_full).where(m.members)
    market = [dict(year=y, equal_weight_rate_annual=paid.loc[f"{y}-01-01":min(f"{y}-12-31", END)].mean(axis=1).mean() * 365)
              for y in YEARS]

    picks = selected_triples(ledger)
    wide = stress.pivot(index=["universe", "strategy"], columns="slippage_bps", values="net_sharpe")
    wide = wide.rename(columns={b: f"sharpe_{b}bps" for b in BPS}).reset_index()
    out = dict(summary=summary, comparison=comparison, production_static_gap=production, neutrality=neutrality,
               turnover_controls=controls, turnover_control_means=control_means, funding_decomposition=funding,
               universe_funding_rate=market, stitched=stitched, outer_folds=folds, fold_dates=manifest["outer_folds"],
               selected_triples=picks, regimes=regimes, slippage=stress, slippage_sharpes=wide,
               cost_filter=manifest["cost_filter"], selection_rule=manifest["selection"])

    doc.chapter("Cross-sectional sleeve",
                "Six forecast families, two neutrality modes and three turnover controls make 36 books per universe. "
                "Names are ranked by forecast, sized by inverse volatility, projected to zero net dollars or zero net beta, "
                "and scaled to 15% expected volatility every day. "
                f"The multi-sleeve portfolio uses `{XS[0]}` and `{XS[1]}` in equal parts.")
    columns = with_(METRIC_COLUMNS, ("strategy", "Book", "text"), last=[NET_EXPOSURE])
    doc.table("All 36 books, point-in-time universe", pit, columns,
              f"PIT funding ranges from {show(comparison['funding_min_pit'], 'dpct')} to "
              f"{show(comparison['funding_max_pit'], 'dpct')} cumulative.", "cross_sectional.summary")
    doc.table("All 36 books, repaired static universe", static, columns,
              "The static universe is today's top 100 by fully diluted value, less XAUT, applied to all of history. It carries "
              "survivorship bias. PAXG enters from its point-in-time admission date here too.",
              "cross_sectional.summary")
    doc.table("Static against point-in-time, 36 matched books",
              [dict(item=a, value=show(comparison[b], c)) for a, b, c in (
                  ("Mean net Sharpe, PIT", "mean_sharpe_pit", "x3"), ("Mean net Sharpe, static", "mean_sharpe_static", "x3"),
                  ("Mean gap", "mean_gap", "d3"), ("Median gap", "median_gap", "d3"), ("Smallest gap", "min_gap", "d3"),
                  ("Largest gap", "max_gap", "d3"), ("Books where static is higher", "books_static_higher", "int"),
                  ("Rank correlation of the two Sharpe lists", "rank_correlation", "x3"),
                  ("Best PIT book", "best_pit", "text"), ("Worst PIT book", "worst_pit", "text"))],
              [("item", "Item", "text"), ("value", "Value", "text")], path="cross_sectional.comparison")
    doc.table("Static premium in the two books the portfolio uses", production,
              [("strategy", "Book", "text"), ("pit_sharpe", "PIT", "x3"), ("static_sharpe", "Static", "x3"),
               ("delta_sharpe", "Static minus PIT", "d3"), ("ci_low", "95% low", "d3"), ("ci_high", "95% high", "d3")],
              "Same paired bootstrap as the build comparisons.", "cross_sectional.production_static_gap")
    doc.table("Neutrality residuals", neutrality,
              [("universe", "Universe", "text"), ("mode", "Mode", "text"), ("books", "Books", "int"),
               ("max_abs_residual", "Largest residual", "sci"), ("max_abs_net_exposure", "Max abs net dollars", "x4")],
              "The residual is net dollars for dollar-neutral books and net beta for beta-neutral books. Beta-neutral "
              "books do carry net dollars.", "cross_sectional.neutrality")
    doc.table("Turnover control, averages over 12 books each", control_means,
              [("universe", "Universe", "text"), ("turnover_control", "Control", "text"),
               ("net_sharpe", "Mean net Sharpe", "x3"), ("cagr", "Mean CAGR", "pct"),
               ("annual_turnover", "Mean turnover/yr", "x1"), ("fees_and_slippage", "Mean fees + slippage", "pct"),
               ("max_drawdown", "Mean max DD", "pct")], path="cross_sectional.turnover_control_means")
    doc.table("Turnover control by family, point-in-time", [r for r in controls if r["universe"] == PIT],
              [("family", "Family", "text"), ("neutrality", "Neutrality", "text"),
               *((f"{c}_{k}", f"{h} {t}", kind) for c, h in zip(CONTROLS, ("Daily", "EMA5", "Buffer"))
                 for k, t, kind in (("net_sharpe", "Sharpe", "x3"), ("annual_turnover", "turnover", "x1")))],
              path="cross_sectional.turnover_controls")
    names = {XS[0]: "momentum", XS[1]: "breakout"}
    leg_columns = [("leg", "Leg", "text"), ("net", "Net funding", "dpct"), ("received", "Received", "dpct"),
                   ("paid", "Paid", "dpct"), ("effective_rate_annual", "Effective rate/yr", "dpct"),
                   ("mean_rate", "Mean rate per settlement", "rate"), ("median_rate", "Median rate", "rate"),
                   ("mean_notional", "Mean notional", "x3")]
    doc.table("Funding by leg, 2022-01-01 to 2026-12-20",
              [dict(book=names[k], **r) for k, v in funding.items() for r in v["legs"]],
              [("book", "Book", "text"), *leg_columns, ("settlements", "Settlements", "int")],
              "Net, received and paid are cumulative returns on equity and match the saved totals. The effective rate is what "
              "longs paid or shorts received per year of notional held, so a negative rate on longs is income.",
              "cross_sectional.funding_decomposition")
    doc.table("Net funding by leg in each year",
              [dict(book=names[k], **r) for k, v in funding.items() for r in v["net_by_year"].to_dict("records")],
              [("book", "Book", "text"), ("leg", "Leg", "text"), *((str(y), str(y), "dpct") for y in YEARS),
               ("total", "Total", "dpct")], path="cross_sectional.funding_decomposition")
    doc.table("Funding rates by leg and year",
              [dict(book=names[k], **r) for k, v in funding.items() for r in v["by_year"]],
              [("book", "Book", "text"), ("year", "Year", "text"), *leg_columns],
              "A dollar-neutral book earns its notional times the short-leg rate minus the long-leg rate.",
              "cross_sectional.funding_decomposition")
    doc.table("Funding by size of the settlement rate",
              [dict(book=names[k], **r) for k, v in funding.items() for r in v["by_rate"]],
              [("book", "Book", "text"), ("bucket", "Rate per settlement", "text"), ("settlements", "Settlements", "int"),
               ("share_of_settlements", "Share", "pct1"), ("long_net", "Longs, net", "dpct"),
               ("short_net", "Shorts, net", "dpct"), ("net", "Both, net", "dpct")],
              "Most contracts settle every 4 or 8 hours and some every hour since 2025, so rates per settlement are not on one "
              "time scale.", "cross_sectional.funding_decomposition")
    doc.table("Average funding rate across all eligible contracts", market,
              [("year", "Year", "text"), ("equal_weight_rate_annual", "Equal-weight rate/yr", "dpct")],
              "Positive means longs pay shorts.", "cross_sectional.universe_funding_rate")
    (a, b), tails = funding.values(), [v["by_rate"][0] for v in funding.values()]
    doc.text(
        f"**Reading.** XS earns funding because the contracts it holds long carry lower rates than those it holds short "
        f"({show(a['legs'][0]['effective_rate_annual'], 'dpct')} against {show(a['legs'][1]['effective_rate_annual'], 'dpct')} a "
        f"year in the momentum book). Most of that gap sits in the extreme negative tail. Settlements at -0.10% or lower are "
        f"{show(tails[0]['share_of_settlements'], 'pct1')} of the total. They supply {show(tails[0]['net'], 'dpct')} of momentum's "
        f"{show(a['total'], 'dpct')} and {show(tails[1]['net'], 'dpct')} of breakout's {show(b['total'], 'dpct')}, because both "
        "books were long those contracts more heavily than short. The typical long pays: the median rate is the same on both "
        "legs. The pattern fits short squeezes, where price rises while funding turns sharply negative, but nothing here tests "
        "the cause. By year, shorts collected in 2023 and 2024, when the average rate was positive. Longs collected in 2022, "
        "2025 and 2026, when it was negative. In 2022 and 2025 the two legs left less than one point between them.")
    walk_forward_tables(doc, "cross_sectional", stitched, folds, picks, *manifest_baseline(manifest, pit))
    doc.table("Net Sharpe by slippage per side", wide,
              [("universe", "Universe", "text"), ("strategy", "Book", "text"),
               *((f"sharpe_{b}bps", f"{b} bps", "x3") for b in BPS)],
              "The JSON holds every metric at each level.", "cross_sectional.slippage_sharpes")
    shown = regimes[regimes.universe.eq(PIT) & regimes.strategy.isin([*XS, "regularized_top3", "fixed_zero_opt"])]
    doc.table("Regimes, point-in-time", shown,
              with_(SHORT_COLUMNS, ("strategy", "Book", "text"), ("regime", "Regime", "text"), ("days", "Days", "int")),
              path="cross_sectional.regimes")
    return out


def selected_triples(ledger):
    """Three picks per fold in rank order, and the single best training Sharpe."""
    rows = []
    for (u, fold), d in ledger.groupby(["variant", "fold"], sort=False):
        picks = d[d.selected].sort_values("rank")
        best = d[d.argmax].iloc[0]
        rows.append(dict(universe=u, fold=fold, picks=picks.model.tolist(), scores=picks.score.tolist(),
                         train_sharpes=picks.train_sharpe.tolist(), raw_argmax=best.model,
                         raw_argmax_train_sharpe=best.train_sharpe,
                         max_pairwise_correlation=d.max_pairwise_slot_correlation.iloc[0]))
    return rows


def manifest_baseline(manifest, pit):
    """The book that is held in every fold, and its own standalone Sharpe."""
    name = manifest["universes"][PIT]["fixed_baseline"]
    return name, pit.reset_index().set_index("strategy").net_sharpe[name]


def walk_forward_tables(doc, key, stitched, folds, picks, baseline, standalone):
    doc.table("Walk-forward, stitched out of sample 2022 to 2026", stitched,
              with_(METRIC_COLUMNS, ("universe", "Universe", "text"), ("strategy", "Selection", "text")),
              "`regularized_top3` averages the best-scoring three books whose training correlations all stay below 0.90. "
              f"`raw_argmax` takes the best training Sharpe. `fixed_zero_opt` holds `{baseline}` in every fold. All three are "
              f"re-scaled to 15% expected volatility every day. Before that re-scaling the fixed book has a Sharpe of "
              f"{standalone:.3f}.", f"{key}.stitched")
    wide = folds.pivot(index=["universe", "strategy"], columns="fold", values="net_sharpe").add_prefix("y").reset_index()
    doc.table("Net Sharpe by walk-forward fold", wide,
              [("universe", "Universe", "text"), ("strategy", "Selection", "text"), *((f"y{y}", str(y), "x3") for y in YEARS)],
              "Each fold trains on the previous 730 days with a one-day gap. 2026 ends on 20 December.",
              f"{key}.outer_folds")
    doc.table("Books picked in each fold",
              [dict(r, picks="<br>".join(f"{n} ({s:.2f})" for n, s in zip(r["picks"], r["train_sharpes"])),
                    best=f"{r['raw_argmax']} ({r['raw_argmax_train_sharpe']:.2f})") for r in picks],
              [("universe", "Universe", "text"), ("fold", "Fold", "text"), ("picks", "Top 3 (training Sharpe)", "text"),
               ("best", "Raw argmax (training Sharpe)", "text"), ("max_pairwise_correlation", "Max pair corr", "x3")],
              "The three picks are in score order. The score is the training Sharpe, less 0.25 x the gap between the Sharpes of "
              "its two halves, less 0.002 x annual turnover.", f"{key}.selected_triples")


# ---------------------------------------------------------------- conviction-scaled against volatility-normalized

def normalization(m, raw, saved, label):
    """Explain what rescaling a book to 15% expected volatility every day does to it.

    raw is the conviction-scaled book. saved is the daily frame of the normalized book in the multi-sleeve study."""
    position_risk = abs(raw) * np.sqrt(np.einsum("tii->ti", m.covariance))
    k = m.scale(raw)[:, 0]
    scaled = raw * k[:, None]
    before, after = full(m.account(raw)), full(m.account(scaled))
    check(f"{label}: normalized book rebuilt from the standalone weights", after.net_return.to_numpy(),
          full(saved).net_return.to_numpy(), 1e-12)
    # The midnight settlement falls on the position held into the open, so it carries the previous day's multiplier.
    k = pd.Series(k, m.index)
    midnight = pd.Series((m.previous(raw * ~m.terminal) * m.mid).sum(1), m.index)
    lagged = ((k.shift() - k) * midnight).loc[before.index]
    k = k.loc[before.index]
    check(f"{label}: normalized price return is the multiplier times the raw price return",
          after.gross_return.to_numpy(), (k * before.gross_return).to_numpy(), 1e-12)
    check(f"{label}: normalized funding is the raw funding at the multiplier in force when it settled",
          after.funding_return.to_numpy(), (k * before.funding_return + lagged).to_numpy(), 1e-12)
    leverage = after.net_return.std() / before.net_return.std()
    constant = full(m.account(raw * leverage))

    pre, cost = before.gross_return + before.funding_return, before.fees + before.slippage
    pre_after, cost_after = after.gross_return + after.funding_return, after.fees + after.slippage
    sharpe = {name: annual_sharpe(x.to_numpy()) for name, x in dict(
        raw_before_costs=pre, raw=before.net_return, normalized_before_costs=pre_after,
        normalized_with_scaled_costs=pre_after - k * cost, normalized=after.net_return).items()}
    timing = sharpe["normalized_before_costs"] - sharpe["raw_before_costs"]
    extra = sharpe["normalized"] - sharpe["normalized_with_scaled_costs"]
    steps = dict(raw=sharpe["raw"], reweighting_days=timing,
                 same_trades_at_new_size=sharpe["normalized"] - sharpe["raw"] - timing - extra,
                 extra_rescaling_trades=extra, normalized=sharpe["normalized"])

    # What makes expected risk high or low: the size of the positions, or how far they lean one way?
    risk, own = before.ex_ante_vol, pd.Series(position_risk.sum(1), m.index).loc[before.index]
    lean = before.net_exposure.abs() / before.gross_exposure
    drivers = dict(sum_of_position_risk=risk.corr(own), net_to_gross=risk.corr(lean) if lean.max() > 1e-6 else None)
    third = pd.qcut(risk, 3, labels=["low", "middle", "high"])
    terciles = [dict(expected_risk=q, days=len(i), mean_ex_ante_vol=risk[i].mean(),
                     mean_gross_raw=before.gross_exposure[i].mean(), mean_net_to_gross=lean[i].mean(),
                     mean_sum_of_position_risk=own[i].mean(), mean_multiplier=k[i].mean(),
                     raw_net_sum=before.net_return[i].sum(), normalized_net_sum=after.net_return[i].sum(),
                     raw_sharpe=annual_sharpe(before.net_return[i].to_numpy()),
                     normalized_sharpe=annual_sharpe(after.net_return[i].to_numpy()))
                for q, i in third.groupby(third, observed=True).groups.items()]
    years = before.index.year
    by_year = [dict(year=y, mean_multiplier=k[years == y].mean(),
                    raw_sharpe=annual_sharpe(before.net_return[years == y].to_numpy()),
                    normalized_sharpe=annual_sharpe(after.net_return[years == y].to_numpy()),
                    raw_vol=before.net_return[years == y].std() * np.sqrt(365),
                    normalized_vol=after.net_return[years == y].std() * np.sqrt(365)) for y in YEARS]
    worst = before.net_return.idxmin()
    x, y = before.net_return, after.net_return
    without = dict(day=worst, raw_return=x[worst], normalized_return=y[worst],
                   raw_sharpe=annual_sharpe(x.drop(worst).to_numpy()), normalized_sharpe=annual_sharpe(y.drop(worst).to_numpy()))
    split = {name: 365 * value for name, value in dict(
        raw=pre.mean(), mean_multiplier_times_raw=k.mean() * pre.mean(),
        covariance_of_multiplier_and_return=(k * pre).mean() - k.mean() * pre.mean(),
        midnight_funding_at_previous_multiplier=lagged.mean(), normalized=pre_after.mean()).items()}
    check(f"{label}: the three parts of the return before costs add up", split["normalized"],
          sum(list(split.values())[1:4]), 1e-12)
    # Against the average multiplier held constant, re-weighting changes the return and the risk. The Sharpe is their product.
    constant_vol = k.mean() * pre.std()
    factors = dict(volatility_at_mean_multiplier=constant_vol * np.sqrt(365),
                   return_factor=split["normalized"] / split["mean_multiplier_times_raw"],
                   risk_factor=constant_vol / pre_after.std())
    factors |= dict(sharpe_with_return_effect_alone=sharpe["raw_before_costs"] * factors["return_factor"],
                    sharpe_with_risk_effect_alone=sharpe["raw_before_costs"] * factors["risk_factor"])
    check(f"{label}: return effect times risk effect gives the Sharpe before costs", sharpe["normalized_before_costs"],
          factors["sharpe_with_return_effect_alone"] * factors["risk_factor"], 1e-12)
    spread = k.quantile([0, .05, .25, .5, .75, .95, 1])
    return dict(
        raw=detail(before), constant_leverage=dict(detail(constant), leverage=leverage), normalized=detail(after),
        multiplier=dict(zip(("min", "p05", "p25", "median", "p75", "p95", "max"), spread), mean=k.mean(),
                        share_of_days_above_one=(k > 1).mean()),
        sharpe_stages=sharpe, sharpe_steps=steps,
        annual_return_before_costs=split, reweighting_factors=factors,
        annual_costs=dict(raw=cost.mean() * 365, raw_times_multiplier=(k * cost).mean() * 365,
                          normalized=cost_after.mean() * 365),
        correlation_multiplier_next_return=np.corrcoef(k, pre)[0, 1], correlation_with_expected_risk=drivers,
        terciles=terciles, by_year=by_year, without_worst_day=without,
        paired_bootstrap=paired(before.net_return, after.net_return))


BOOK_COLUMNS = [("book", "Book", "text"), ("annual_volatility", "Realized vol", "pct"),
                ("mean_ex_ante_vol", "Mean expected vol", "pct"), ("mean_gross_exposure", "Mean gross", "x3"),
                ("idle_capital", "Idle capital", "pct1"), ("sharpe_before_costs", "Sharpe before costs", "x3"),
                ("net_sharpe", "Net Sharpe", "x3"), ("cagr", "CAGR", "pct"), ("max_drawdown", "Max DD", "pct"),
                ("annual_turnover", "Turnover/yr", "x2"), ("annual_costs", "Costs/yr", "pct")]


def normalization_tables(doc, name, rows, study, path, driver):
    doc.table(f"{name}: conviction-scaled against daily volatility-normalized", rows, BOOK_COLUMNS,
              "Idle capital is the average share of equity not backing any notional. Constant leverage multiplies the raw "
              "book by one number chosen to match the normalized book's realized volatility.", path.removesuffix(".pairs_only"))
    s = study["sharpe_steps"]
    doc.table(f"{name}: where the Sharpe change comes from",
              [dict(step=a, value=s[b]) for a, b in (
                  ("Raw book, net", "raw"), ("Re-weighting of days, before costs", "reweighting_days"),
                  ("Same trades at the new size", "same_trades_at_new_size"),
                  ("Extra trades from rescaling every day", "extra_rescaling_trades"), ("Normalized book, net", "normalized"))],
              [("step", "Step", "text"), ("value", "Sharpe", "d3")], path=f"{path}.sharpe_steps")
    doc.table(f"{name}: days sorted by the raw book's expected volatility", study["terciles"],
              [("expected_risk", "Expected risk", "text"), ("days", "Days", "int"),
               ("mean_ex_ante_vol", "Mean expected vol", "pct"), ("mean_gross_raw", "Mean raw gross", "x3"),
               ("mean_net_to_gross", "Net / gross", "x2"), ("mean_sum_of_position_risk", "Sum of position risk", "pct"),
               ("mean_multiplier", "Mean multiplier", "x2"), ("raw_net_sum", "Raw net, sum", "dpct"),
               ("normalized_net_sum", "Normalized net, sum", "dpct"), ("raw_sharpe", "Raw Sharpe", "x3"),
               ("normalized_sharpe", "Normalized Sharpe", "x3")],
              f"{driver} The multiplier is the leverage applied that day. The sum of position risk is what expected volatility "
              "would be if every position moved together.", f"{path}.terciles")
    doc.table(f"{name}: by year", study["by_year"],
              [("year", "Year", "text"), ("mean_multiplier", "Mean multiplier", "x2"), ("raw_sharpe", "Raw Sharpe", "x3"),
               ("normalized_sharpe", "Normalized Sharpe", "x3"), ("raw_vol", "Raw vol", "pct"),
               ("normalized_vol", "Normalized vol", "pct")], path=f"{path}.by_year")


# ---------------------------------------------------------------- 4. time-series and breakout sleeve

def time_series(doc, m, multi_daily):
    folder = ROOT / TS_DIR
    manifest = read_json(folder / "study_manifest.json")
    summary, stitched, folds, regimes, stress, ledger, ablation = (pd.read_csv(folder / f"{f}.csv") for f in (
        "summary", "stitched_oos_metrics", "outer_fold_metrics", "regime_breakdown", "slippage_sensitivity",
        "rolling_selection_ledger", "asymmetric_and_carry_ablation"))
    fields = ["timestamp", "strategy", "universe", "gross_return", "fees", "slippage", "funding_return", "net_return",
              "turnover", "net_exposure", "gross_exposure", "btc_return"]
    daily = pd.read_parquet(folder / "daily_portfolio_state.parquet", columns=fields)
    replay(daily, summary, 82, TS_DIR)
    replay(daily, stitched, 82, f"{TS_DIR} walk-forward")
    summary["scheme"] = np.where(summary.strategy.str.contains("shrink80"), "shrink80_fixed", "equal")
    summary["speed"] = summary.strategy.str.extract("_(fast|mid|slow)_")[0].fillna("all5")
    summary["short_scale"] = summary.short_scale.astype(str)
    pit, static = (summary[summary.universe.eq(u)].set_index("strategy") for u in (PIT, STATIC))

    def matched(names):
        for n in names:
            a, b = pit.loc[n], static.loc[n]
            yield dict(strategy=n, family=a.family, scheme=a.scheme, vol_window=a.vol_window, speed=a.speed,
                       turnover_control=a.turnover_control, **{f"{k}_pit": a[k] for k, *_ in SHORT_COLUMNS},
                       **{f"{k}_static": b[k] for k, *_ in SHORT_COLUMNS})

    symmetric = pit[pit.short_scale.eq("1.0") & ~pit.carry_filter]
    grid = list(matched(symmetric[symmetric.speed.eq("all5")].index))
    speeds = list(matched(["ts_fast_buffered", "ts_mid_4_8_buffered", "ts_slow_buffered", TS[0],
                           "bo_fast_buffered", "bo_mid_10_20_40_buffered", "bo_slow_buffered", TS[1]]))
    averages = []
    for key in ("scheme", "vol_window", "turnover_control"):
        d = pd.DataFrame(grid)
        averages += [dict(family=f, factor=key, level=str(level), books=len(x), pit_sharpe=x.net_sharpe_pit.mean(),
                          static_sharpe=x.net_sharpe_static.mean(), pit_turnover=x.annual_turnover_pit.mean())
                     for (f, level), x in d.groupby(["family", key], sort=False)]
    gap = static.net_sharpe - pit.net_sharpe
    comparison = dict(books=len(pit), mean_sharpe_pit=pit.net_sharpe.mean(), mean_sharpe_static=static.net_sharpe.mean(),
                      mean_gap=gap.mean(), median_gap=gap.median(), books_static_higher=int((gap > 0).sum()),
                      best_pit=pit.net_sharpe.idxmax(), best_pit_sharpe=pit.net_sharpe.max(),
                      worst_pit=pit.net_sharpe.idxmin(), worst_pit_sharpe=pit.net_sharpe.min())
    production = []
    for name in TS:
        a, b = (full(daily_of(daily[daily.universe.eq(u)], name)).net_return for u in (PIT, STATIC))
        production.append(dict(strategy=name, pit_sharpe=annual_sharpe(a.to_numpy()),
                               static_sharpe=annual_sharpe(b.to_numpy()), **paired(a, b)))

    ablation["short_scale"] = ablation.short_scale.astype(str)
    grid20 = ablation[ablation.universe.eq(PIT)]
    whole = grid20[grid20.regime.eq("full_2022_2026")]
    check("Ablation: 20 PIT rows in the full window", len(whole), 20)
    by_regime = grid20.pivot(index=["family", "short_scale", "carry_filter"], columns="regime", values="net_sharpe")
    order = [(f, s, c) for f in ("ts", "bo") for s in ("1.0", "0.5", "0.25", "0.0", "gated") for c in (False, True)]
    by_regime = by_regime.loc[order, list(REGIMES)].reset_index()

    # Reconcile the conviction-scaled standalone books with ts_sym_only.
    w = [m.load(WEIGHTS[TS_DIR], name) for name in TS]
    blend = sum(w) / 2
    study = normalization(m, blend, daily_of(multi_daily, "ts_sym_only"), "TS/BO")
    parts = {name: dict(raw=detail(full(m.account(x))), normalized=detail(full(m.account(m.normalize(x)))))
             for name, x in zip(TS, w)}
    for name in TS:
        check(f"{name}: engine replay matches the saved Sharpe", parts[name]["raw"]["net_sharpe"], pit.net_sharpe[name], 1e-10)
    a, b = (full(m.account(x)).net_return for x in w)
    study["components"] = parts
    study["component_correlation"] = np.corrcoef(a, b)[0, 1]
    rows = [dict(book=f"{TS[0]}, raw", **parts[TS[0]]["raw"]), dict(book=f"{TS[1]}, raw", **parts[TS[1]]["raw"]),
            dict(book="50/50 blend, raw", **study["raw"]),
            dict(book=f"50/50 blend, constant leverage {study['constant_leverage']['leverage']:.3f}x",
                 **study["constant_leverage"]),
            dict(book="50/50 blend, normalized daily (`ts_sym_only`)", **study["normalized"]),
            dict(book=f"{TS[0]}, normalized daily", **parts[TS[0]]["normalized"]),
            dict(book=f"{TS[1]}, normalized daily", **parts[TS[1]]["normalized"])]
    picks = selected_triples(ledger)
    wide = stress.pivot(index=["universe", "strategy"], columns="slippage_bps", values="net_sharpe")
    wide = wide.rename(columns={x: f"sharpe_{x}bps" for x in BPS}).reset_index()
    out = dict(summary=summary, comparison=comparison, production_static_gap=production, symmetric_grid=grid, speeds=speeds,
               factor_averages=averages, ablation=ablation, ablation_regimes_pit=by_regime, stitched=stitched,
               outer_folds=folds, selected_triples=picks, regimes=regimes, slippage=stress, slippage_sharpes=wide,
               normalization=study, cost_filter=manifest["cost_filter"], conviction=manifest["conviction"],
               carry_rule=manifest["carry"])

    doc.chapter("Time-series and breakout sleeve",
                "Each name gets a tenth of the 15% risk target, 1.5% volatility, at a full forecast of 20 and proportionally "
                "less below it. The book is scaled down when its expected volatility would pass 15% and never scaled up, so "
                f"unused risk stays in cash. The multi-sleeve portfolio uses `{TS[0]}` and `{TS[1]}` in equal parts. There are "
                f"{len(pit)} reported books per universe, of which 82 enter the walk-forward.")
    pair = [(f"{k}_{u}", f"{h} {t}", kind) for k, h, kind in (("net_sharpe", "Sharpe", "x3"), ("cagr", "CAGR", "pct"),
                                                             ("max_drawdown", "Max DD", "pct"))
            for u, t in (("pit", "PIT"), ("static", "static"))]
    tail = [("annual_volatility_pit", "Vol PIT", "pct"), ("annual_turnover_pit", "Turnover PIT", "x1"),
            ("funding_return_pit", "Funding PIT", "dpct")]
    doc.table("Symmetric books: weights, volatility window and turnover control", grid,
              [("strategy", "Book", "text"), ("scheme", "Weights", "text"), ("vol_window", "Vol window", "int"),
               ("turnover_control", "Control", "text"), *pair, *tail],
              "`time_series.summary` adds the half-short and carry variants of every row and all other metrics.",
              "time_series.symmetric_grid")
    doc.table("Averages by design choice, symmetric books", averages,
              [("family", "Family", "text"), ("factor", "Choice", "text"), ("level", "Level", "text"),
               ("books", "Books", "int"), ("pit_sharpe", "PIT Sharpe", "x3"), ("static_sharpe", "Static Sharpe", "x3"),
               ("pit_turnover", "PIT turnover/yr", "x1")], path="time_series.factor_averages")
    doc.table("Rule speed, buffered books", speeds,
              [("strategy", "Book", "text"), ("speed", "Speed", "text"), *pair, *tail],
              "EWMAC fast is 2/8 and 4/16, mid is 4/16 and 8/32, slow is 16/64 and 32/128. Breakout fast is 10 and 20 days, "
              "mid is 10, 20 and 40, slow is 80 and 160. The mid books were not chosen in advance.", "time_series.speeds")
    doc.table("Static premium in the two books the portfolio uses", production,
              [("strategy", "Book", "text"), ("pit_sharpe", "PIT", "x3"), ("static_sharpe", "Static", "x3"),
               ("delta_sharpe", "Static minus PIT", "d3"), ("ci_low", "95% low", "d3"), ("ci_high", "95% high", "d3")],
              path="time_series.production_static_gap")
    doc.table("Short-side and carry ablation, point-in-time, full window", whole,
              with_(METRIC_COLUMNS, ("family", "Family", "text"), ("short_scale", "Short scale", "text"),
                    ("carry_filter", "Carry filter", "text")),
              "`gated` allows shorts only while BTC's 8-day average is below its 32-day or its 16-day is below its 64-day. The "
              "carry filter halves a position while the last seven days of funding cost it more than 35% a year.",
              "time_series.ablation")
    doc.table("Ablation net Sharpe by regime, point-in-time", by_regime,
              [("family", "Family", "text"), ("short_scale", "Short scale", "text"), ("carry_filter", "Carry filter", "text"),
               *((r, r, "x3") for r in REGIMES)], path="time_series.ablation_regimes_pit")
    walk_forward_tables(doc, "time_series", stitched, folds, picks, *manifest_baseline(manifest, pit))
    chosen = [*symmetric.index, "regularized_top3", "raw_argmax", "fixed_zero_opt"]
    doc.table("Net Sharpe by slippage per side, symmetric books", wide[wide.strategy.isin(chosen) & wide.universe.eq(PIT)],
              [("strategy", "Book", "text"), *((f"sharpe_{b}bps", f"{b} bps", "x3") for b in BPS)],
              "Point-in-time. The JSON holds both universes and every metric.", "time_series.slippage_sharpes")
    doc.table("Regimes, point-in-time", regimes[regimes.universe.eq(PIT) & regimes.strategy.isin(
        [*TS, "regularized_top3", "fixed_zero_opt"])],
              with_(SHORT_COLUMNS, ("strategy", "Book", "text"), ("regime", "Regime", "text"), ("days", "Days", "int")),
              path="time_series.regimes")
    normalization_tables(doc, "TS/BO", rows, study, "time_series.normalization",
                         "Gross exposure is about the same in all three groups. Expected risk is low when longs and shorts "
                         "offset each other and high when the book leans one way.")
    s, n = study["sharpe_steps"], study
    doc.text(
        f"**Reading.** Rescaling every day lifts realized volatility from {show(n['raw']['annual_volatility'], 'pct')} to "
        f"{show(n['normalized']['annual_volatility'], 'pct')} and mean gross from {n['raw']['mean_gross_exposure']:.3f} to "
        f"{n['normalized']['mean_gross_exposure']:.3f}. Constant leverage would leave the Sharpe at "
        f"{n['constant_leverage']['net_sharpe']:.3f}. Daily rescaling levers up the days when longs and shorts offset "
        f"({n['terciles'][0]['mean_multiplier']:.1f}x) and leaves one-sided days almost alone "
        f"({n['terciles'][2]['mean_multiplier']:.2f}x). The levered days were calmer but earned less. Against the average "
        f"multiplier held constant, volatility is {1 - 1 / n['reweighting_factors']['risk_factor']:.0%} lower and the return "
        f"before costs {1 - n['reweighting_factors']['return_factor']:.0%} lower. Together that helps slightly before costs "
        f"({s['reweighting_days']:+.3f}), but turnover rises from {n['raw']['annual_turnover']:.1f} to "
        f"{n['normalized']['annual_turnover']:.1f} times equity a year. The added cost takes "
        f"{s['same_trades_at_new_size'] + s['extra_rescaling_trades']:+.3f}. Net Sharpe falls from {s['raw']:.3f} to "
        f"{s['normalized']:.3f}. The paired 95% interval for that change is "
        f"[{n['paired_bootstrap']['ci_low']:+.3f}, {n['paired_bootstrap']['ci_high']:+.3f}].")
    return out


# ---------------------------------------------------------------- 5. BTC-cross pairs sleeve

def pairs(doc, m, multi_daily):
    folder = ROOT / PAIRS_DIR
    manifest = read_json(folder / "study_manifest.json")
    summary, per_pair, regimes, stress = (pd.read_csv(folder / f"{f}.csv") for f in (
        "portfolio_summary", "pair_summary", "regime_breakdown", "slippage_sensitivity"))
    daily = pd.read_parquet(folder / "daily_portfolio_state.parquet")
    replay(daily, summary, 72, PAIRS_DIR, keys=("spec",))
    fields = {"net_sharpe": "Net Sharpe", "cagr": "CAGR", "max_drawdown": "Max DD", "annual_turnover": "Turnover/yr",
              "funding_return": "Funding", "btc_beta": "BTC beta"}
    kinds = dict(net_sharpe="x4", cagr="pct", max_drawdown="pct", annual_turnover="x2", funding_return="dpct", btc_beta="d3")
    by_mode, long = {}, []
    for mode, d in summary.groupby("hedge_mode", sort=False):
        stats = {k: dict(mean=d[k].mean(), median=d[k].median(), min=d[k].min(), max=d[k].max()) for k in fields}
        by_mode[mode] = dict(specs=len(d), negative_sharpe=int(d.net_sharpe.lt(0).sum()), **stats)
        long += [dict(mode=mode, metric=h, **{s: show(stats[k][s], kinds[k]) for s in ("mean", "median", "min", "max")})
                 for k, h in fields.items()]
    ranked = summary.sort_values("net_sharpe", ascending=False)
    buffered = summary[summary.hedge_mode.eq("dollar_neutral") & summary.turnover_control.eq("buffer_25pct")]
    full_pair = per_pair[per_pair.regime.eq("full_2022_2026")] if per_pair.regime.nunique() > 1 else per_pair
    components = full_pair[full_pair.spec.isin(PAIRS)]
    dates = []
    for spec, d in manifest["active_pair_dates"].items():
        dates += [dict(spec=spec, pair=p, first_eligible_close=v["first_eligible_close"][:10],
                       first_held_open=v["first_held_open"][:10]) for p, v in d.items()]
    hype = pd.DataFrame(dates).query("pair == 'HYPEBTC'")
    hype = hype.assign(hedge_mode=hype.spec.str.split("__").str[1])
    hype_range = [dict(hedge_mode=k, specs=len(d), first_eligible_close=d.first_eligible_close.iloc[0],
                       eligible_dates=d.first_eligible_close.nunique(), first_held_open_earliest=d.first_held_open.min(),
                       first_held_open_latest=d.first_held_open.max()) for k, d in hype.groupby("hedge_mode", sort=False)]
    netting = []
    for label, d in [("all 72 specs", summary), *(tuple(x) for x in summary.groupby("hedge_mode", sort=False)),
                     (PAIRS[0], summary[summary.spec.eq(PAIRS[0])])]:
        saved, alone = d.btc_netting_turnover_savings, d.standalone_sum_turnover
        netting.append(dict(scope=label, specs=len(d), mean_turnover_saved=saved.mean(), min_turnover_saved=saved.min(),
                            max_turnover_saved=saved.max(), mean_share_of_turnover=(saved / alone).mean(),
                            mean_fees_saved=d.btc_netting_fee_savings.mean(), min_fees_saved=d.btc_netting_fee_savings.min(),
                            max_fees_saved=d.btc_netting_fee_savings.max()))

    legs = pd.read_parquet(folder / "daily_leg_weights.parquet", filters=[("spec", "in", PAIRS)])
    study = {}
    for spec, book in zip(PAIRS, ("pairs_only", "pairs_ewmac_no28_reference")):
        held = legs[legs.spec.eq(spec)].pivot(index="timestamp", columns="symbol", values="weight")
        w = m.pack(held.reindex(columns=m.names, fill_value=0))
        study[book] = dict(spec=spec, **normalization(m, w, daily_of(multi_daily, book), f"Pairs {book}"))
        worst = study[book]["without_worst_day"]
        i = m.index.get_loc(worst["day"])
        by_name = held.iloc[i] * m.forward.iloc[i][held.columns]
        worst["largest_loss"] = dict(symbol=by_name.idxmin(), weight=held.iloc[i][by_name.idxmin()],
                                     price_change=m.forward.iloc[i][by_name.idxmin()], contribution=by_name.min())
        check(f"{book} is built from {spec}", BOOKS[book], ["Pairs" if spec == PAIRS[0] else "Pairs_ref"])
        check(f"{spec}: engine replay matches the pairs study", study[book]["raw"]["net_sharpe"],
              summary.set_index("spec").net_sharpe[spec], 1e-9)
    main = study["pairs_only"]
    rows = []
    for book, s in study.items():
        family = s["spec"].split("__")[0]
        rows += [dict(book=f"{family}, raw", **s["raw"]),
                 dict(book=f"{family}, constant leverage {s['constant_leverage']['leverage']:.3f}x", **s["constant_leverage"]),
                 dict(book=f"{family}, normalized daily (`{book}`)", **s["normalized"])]
    out = dict(summary=summary, by_hedge_mode=by_mode, dollar_neutral_buffered=buffered,
               best=ranked.head(5), worst=ranked.tail(5), per_pair=full_pair, active_pair_dates=dates,
               hype_first_dates=hype_range, netting=netting, regimes=regimes[regimes.pair.eq("portfolio")]
               if regimes.pair.eq("portfolio").any() else regimes, slippage=stress, normalization=study,
               risk=manifest["risk"], controls=manifest["controls"], carry_rule=manifest["carry"])

    doc.chapter("BTC-cross pairs sleeve",
                "Trend signals on five BTC crosses: ETH, SOL, XRP, HYPE and ZEC against BTC. Six forecast families, two "
                "hedge modes, three turnover controls and a carry filter on or off make 72 specs. Pairs share the risk budget "
                "equally, each scaled by its forecast, and the book is only ever scaled down to 15%. The multi-sleeve portfolio "
                f"uses `{PAIRS[0]}`.")
    doc.table("Distribution across specs by hedge mode", long,
              [("mode", "Hedge mode", "text"), ("metric", "Metric", "text"), ("mean", "Mean", "text"),
               ("median", "Median", "text"), ("min", "Min", "text"), ("max", "Max", "text")],
              f"Beta-neutral: {by_mode['beta_neutral']['negative_sharpe']} of {by_mode['beta_neutral']['specs']} specs have a "
              f"negative net Sharpe. Dollar-neutral: {by_mode['dollar_neutral']['negative_sharpe']} of "
              f"{by_mode['dollar_neutral']['specs']}.", "pairs.by_hedge_mode")
    columns = with_(SHORT_COLUMNS, last=[("btc_alpha_tstat", "Alpha t", "x2"), ("mean_gross_exposure", "Mean gross", "x3"),
                                         ("dsr", "DSR", "x3")])
    doc.table("Dollar-neutral books with the 25% buffer", buffered,
              [("family", "Family", "text"), ("carry", "Carry filter", "text"), *columns],
              "The carry filter halves a pair while the last seven days of funding cost it more than 35% a year and drops it "
              "above 70%.", "pairs.dollar_neutral_buffered")
    doc.table("Five best and five worst specs", pd.concat([ranked.head(5), ranked.tail(5)]),
              [("spec", "Spec", "text"), *columns], path=("pairs.best", "pairs.worst"))
    doc.table("All 72 specs", summary, [("spec", "Spec", "text"), *columns], path="pairs.summary")
    doc.table("Pair by pair, full window", components,
              [("family", "Family", "text"), ("pair", "Pair", "text"), ("days", "Days", "int"), *SHORT_COLUMNS,
               ("mean_gross_exposure", "Mean gross", "x3")],
              "Each pair's profit and cost at its actual allocated weight, before BTC legs are netted.", "pairs.per_pair")
    doc.table("First dates for HYPEBTC", hype_range,
              [("hedge_mode", "Hedge mode", "text"), ("specs", "Specs", "int"),
               ("first_eligible_close", "First eligible close", "text"),
               ("first_held_open_earliest", "First held open, earliest", "text"),
               ("first_held_open_latest", "First held open, latest", "text")],
              f"`divergent_blend` buffered first holds it on "
              f"{hype.set_index('spec').first_held_open[PAIRS[0]]} and `ewmac_no28` buffered on "
              f"{hype.set_index('spec').first_held_open[PAIRS[1]]}. HYPE listed on {m.c.HYPEUSDT.first_valid_index():%Y-%m-%d}. "
              "Dollar-neutral books need 60 daily returns for spread volatility. Beta-neutral books need 90 for beta and then "
              "the same 60.", "pairs.hype_first_dates")
    doc.table("Savings from netting BTC legs", netting,
              [("scope", "Scope", "text"), ("specs", "Specs", "int"), ("mean_turnover_saved", "Turnover saved/yr, mean", "x2"),
               ("min_turnover_saved", "Min", "x2"), ("max_turnover_saved", "Max", "x2"),
               ("mean_share_of_turnover", "Share of un-netted turnover", "pct1"),
               ("mean_fees_saved", "Fees saved, mean", "pct"), ("min_fees_saved", "Min", "pct"),
               ("max_fees_saved", "Max", "pct")],
              "Fees saved are cumulative over 1,815 days at 0.05%. Slippage saved at 5 bps is the same amount again.",
              "pairs.netting")
    normalization_tables(doc, "Pairs", rows, main, "pairs.normalization.pairs_only",
                         "Pairs are dollar-neutral, so net / gross is zero and expected risk follows the size of the positions, "
                         "that is the strength of the forecasts.")
    s, r, day = main["sharpe_steps"], main["annual_return_before_costs"], main["without_worst_day"]
    doc.text(
        f"**Reading.** `pairs_only` does hold `{PAIRS[0]}`. Leverage does not explain the jump from {s['raw']:.3f} to "
        f"{s['normalized']:.3f}: the same book at a constant {main['constant_leverage']['leverage']:.2f}x has a Sharpe of "
        f"{main['constant_leverage']['net_sharpe']:.3f}. Re-weighting of days explains it ({s['reweighting_days']:+.3f}). "
        f"The daily target multiplies quiet, low-conviction days by {main['terciles'][0]['mean_multiplier']:.1f} on average and "
        f"high-conviction days by {main['terciles'][2]['mean_multiplier']:.1f}. Over this sample the high-conviction third "
        f"lost money (raw Sharpe {main['terciles'][2]['raw_sharpe']:.2f}) and the other two thirds made it "
        f"({main['terciles'][0]['raw_sharpe']:.2f} and {main['terciles'][1]['raw_sharpe']:.2f}). Before costs the raw book "
        f"makes {show(r['raw'], 'pct')} a year. The average multiplier alone lifts that to "
        f"{show(r['mean_multiplier_times_raw'], 'pct')}, and larger multipliers on better days add "
        f"{show(r['covariance_of_multiplier_and_return'], 'pct')}. Midnight funding, which settles on the previous day's "
        f"position, changes it by {show(r['midnight_funding_at_previous_multiplier'], 'dpct')}, for "
        f"{show(r['normalized'], 'pct')} in all. The levered days were also calmer, but that alone would lift the Sharpe before "
        f"costs only from {main['sharpe_stages']['raw_before_costs']:.3f} to "
        f"{main['reweighting_factors']['sharpe_with_risk_effect_alone']:.3f}. The rest hangs on a weak link: the correlation "
        f"between the multiplier and the return that follows is {main['correlation_multiplier_next_return']:+.3f}. The paired "
        f"95% interval for the change in net Sharpe is "
        f"[{main['paired_bootstrap']['ci_low']:+.3f}, {main['paired_bootstrap']['ci_high']:+.3f}].\n\n"
        f"One day weighs on both books. On {day['day']:%Y-%m-%d} the raw book held {show(day['largest_loss']['weight'], 'dpct')} "
        f"of {day['largest_loss']['symbol']}, which moved {show(day['largest_loss']['price_change'], 'dpct')} from open to open. "
        f"The day cost the raw book {show(-day['raw_return'], 'pct')} and the normalized book {show(-day['normalized_return'], 'pct')}. "
        f"Without that day the Sharpes are {day['raw_sharpe']:.3f} and {day['normalized_sharpe']:.3f}, so the gap remains.")
    return out


# ---------------------------------------------------------------- 6. multi-sleeve integration

def multi_sleeve(doc, m, daily):
    folder = ROOT / MULTI_DIR
    summary, regimes, stress = (pd.read_csv(folder / f"{f}.csv") for f in (
        "combined_summary", "regime_breakdown", "slippage_sensitivity"))
    corr = pd.read_csv(folder / "sleeve_correlations.csv", index_col=0)
    books = {k: daily_of(daily, k) for k in summary.strategy}
    alias = dict(XS="xs_only", TS_sym="ts_sym_only", TS_asym_carry="ts_asym_carry_only", Pairs="pairs_only",
                 BTC="btc_buy_hold")
    found = pd.DataFrame({k: full(books[v]).net_return for k, v in alias.items()}).corr()
    check("Sleeve correlations recomputed", found.to_numpy(), corr.to_numpy(), 1e-10)

    years, extra = [], []
    for name, d in books.items():
        f = full(d)
        x = detail(f, 9)
        extra.append(dict(strategy=name, **{k: x[k] for k in (
            "sortino", "calmar", "sharpe_before_costs", "annual_price_return", "annual_funding", "annual_costs",
            "mean_gross_exposure", "median_gross_exposure", "max_gross_exposure", "idle_capital")},
            cost_per_side_that_ends_profit_bps=None if not f.turnover.sum() else
            1e4 * (f.gross_return + f.funding_return).sum() / f.turnover.sum()))
        for y, g in f.groupby(f.index.year):
            r = metrics(g, 9)
            years.append(dict(strategy=name, year=y, days=r["days"], net_sharpe=r["net_sharpe"],
                              net_return=r["cumulative_return"], annual_volatility=r["annual_volatility"],
                              max_drawdown=r["max_drawdown"], annual_turnover=r["annual_turnover"],
                              btc_return=(1 + g.btc_return).prod() - 1))

    # The risk model against what happened. Undo its 25% correlation shrinkage to see what that does.
    volatility, own_variance = [], np.einsum("tii->ti", m.covariance)
    for name in BOOKS:
        w, f = m.load(WEIGHTS[MULTI_DIR], name), full(books[name])
        model = pd.Series(m.risk(w), m.index).loc[f.index]
        check(f"{name}: expected volatility rebuilt from the saved weights", model.to_numpy(), f.ex_ante_vol.to_numpy(), 1e-12)
        diagonal = pd.Series((w ** 2 * own_variance).sum(1), m.index).loc[f.index]
        plain = np.sqrt((model ** 2 - .25 * diagonal).clip(lower=0) / .75)
        realized, worst = f.net_return.std() * np.sqrt(365), f.net_return.idxmin()
        volatility.append(dict(strategy=name, expected=model.mean(), expected_without_shrinkage=plain.mean(), realized=realized,
                               realized_over_expected=realized / model.mean(), excess_kurtosis=f.net_return.kurt(),
                               days_at_gross_cap=f.gross_exposure.gt(1.999).mean(), worst_day=worst,
                               worst_day_return=f.net_return[worst],
                               sharpe_without_worst_day=annual_sharpe(f.net_return.drop(worst).to_numpy())))

    # Two sleeves against three.
    a, b = full(books[TWO]), full(books[THREE])
    standalone = {k: annual_sharpe(full(books[v]).net_return.to_numpy()) for k, v in alias.items()}
    versus = {TWO: detail(a, 9), THREE: detail(b, 9)}

    def implied(keys):
        """Sharpe of equal-risk sleeves from standalone Sharpes and correlations alone."""
        rho = corr.loc[keys, keys].to_numpy()
        average_sharpe = np.mean([standalone[k] for k in keys])
        benefit = len(keys) / np.sqrt(rho.sum())
        return dict(sleeves=keys, mean_standalone_sharpe=average_sharpe,
                    mean_pairwise_correlation=(rho.sum() - len(keys)) / len(keys) / (len(keys) - 1),
                    diversification_multiplier=benefit, implied_sharpe=average_sharpe * benefit)

    arithmetic = [dict(book=k, **implied(keys), sharpe_without_netting=summary.set_index("strategy").naive_net_sharpe[k],
                       actual_sharpe=versus[k]["net_sharpe"])
                  for k, keys in ((TWO, ["XS", "TS_sym"]), (THREE, ["XS", "TS_sym", "Pairs"]))]
    change = paired(a.net_return, b.net_return)
    split = regimes[regimes.strategy.isin([TWO, THREE])]
    fees = fee_audit(b)
    out = dict(summary=summary, risk_and_cost=extra, volatility=volatility,
               correlations=corr.rename_axis("sleeve").reset_index(),
               regimes=regimes, calendar_years=years, slippage=stress, fees=fees,
               two_versus_three=dict(metrics=versus, diversification=arithmetic, bootstrap_three_minus_two=change,
                                     daily_correlation=np.corrcoef(a.net_return, b.net_return)[0, 1]))
    check("Slippage table at 5 bps equals the summary", stress[stress.slippage_bps.eq(5)].net_sharpe.to_numpy(),
          summary.net_sharpe.to_numpy(), 1e-12)

    doc.chapter("Multi-sleeve integration",
                "Every sleeve is scaled to equal expected volatility, summed, and the sum is scaled to 15% expected "
                "volatility each day with gross exposure capped at twice equity. Shared contracts are netted before costs. "
                "There are nine strategy books and one benchmark, unlevered BTC.")
    doc.table("Full-period metrics, v3", summary, with_(METRIC_COLUMNS, ("strategy", "Book", "text")),
              path="multi_sleeve.summary")
    doc.table("Downside, cost and exposure figures, v3", extra,
              [("strategy", "Book", "text"), ("sortino", "Sortino", "x3"), ("calmar", "Calmar", "x3"),
               ("sharpe_before_costs", "Sharpe before costs", "x3"), ("annual_price_return", "Price return/yr", "dpct"),
               ("annual_funding", "Funding/yr", "dpct"), ("annual_costs", "Costs/yr", "pct"),
               ("mean_gross_exposure", "Mean gross", "x3"), ("max_gross_exposure", "Max gross", "x3"),
               ("cost_per_side_that_ends_profit_bps", "Break-even cost per side (bps)", "x1")],
              "Break-even cost is fees plus slippage per side at which the average daily return is zero. The study charges 10 bps.",
              "multi_sleeve.risk_and_cost")
    v = {r["strategy"]: r for r in volatility}
    hot = [r["realized"] for k, r in v.items() if not k.startswith("pairs")]
    doc.table("Expected against realized volatility", volatility,
              [("strategy", "Book", "text"), ("expected", "Expected vol", "pct"),
               ("expected_without_shrinkage", "Expected, plain correlations", "pct"), ("realized", "Realized vol", "pct"),
               ("realized_over_expected", "Realized / expected", "x2"), ("days_at_gross_cap", "Days at gross cap", "pct1"),
               ("excess_kurtosis", "Excess kurtosis", "x1"), ("worst_day", "Worst day", "text"),
               ("worst_day_return", "Return that day", "dpct"), ("sharpe_without_worst_day", "Sharpe without it", "x3")],
              "The risk model is a 30-day exponentially weighted covariance with correlations shrunk by a quarter. It runs low: "
              f"every book with XS or TS in it realized {show(min(hot), 'pct1')} to {show(max(hot), 'pct1')} against a 15% target. "
              f"The pairs books land on 15% only because shrinking correlations overstates the risk of hedged legs. With plain "
              f"correlations the expected volatility of `pairs_only` is {show(v['pairs_only']['expected_without_shrinkage'], 'pct1')}.",
              "multi_sleeve.volatility")
    doc.table("Daily return correlations between sleeves", out["correlations"],
              [("sleeve", "Sleeve", "text"), *((c, c, "d3") for c in corr.columns)], path="multi_sleeve.correlations")
    doc.table("Savings from netting shared contracts across sleeves", summary[summary.strategy.isin(
        [k for k, v in BOOKS.items() if len(v) > 1])],
              [("strategy", "Book", "text"), ("naive_net_sharpe", "Sharpe without netting", "x3"),
               ("net_sharpe", "Sharpe with netting", "x3"), ("annual_turnover_saved", "Turnover saved/yr", "x2"),
               ("fees_saved", "Fees saved", "pct"), ("slippage_saved", "Slippage saved", "pct")],
              "Fees and slippage saved are cumulative over 1,815 days.", "multi_sleeve.summary")
    doc.table("Regime breakdown", regimes,
              with_(SHORT_COLUMNS, ("strategy", "Book", "text"), ("regime", "Regime", "text"), ("days", "Days", "int")),
              "`prosp_oos_sep_dec` holds 91 days, so its Sharpe ratios carry a standard error near 2.", "multi_sleeve.regimes")
    doc.table("Calendar years", years,
              [("strategy", "Book", "text"), ("year", "Year", "text"), ("net_sharpe", "Net Sharpe", "x3"),
               ("net_return", "Net return", "dpct"), ("annual_volatility", "Ann. vol", "pct"),
               ("max_drawdown", "Max DD", "pct"), ("annual_turnover", "Turnover/yr", "x1"), ("btc_return", "BTC return", "dpct")],
              "Returns compound within the year. 2026 ends on 20 December (354 days).", "multi_sleeve.calendar_years")
    doc.table("Slippage sensitivity", stress,
              [("strategy", "Book", "text"), ("slippage_bps", "Slippage (bps)", "int"), ("net_sharpe", "Net Sharpe", "x3"),
               ("cagr", "CAGR", "pct"), ("max_drawdown", "Max DD", "pct"), ("slippage_return", "Slippage paid", "pct"),
               ("naive_net_sharpe", "Sharpe without netting", "x3")], path="multi_sleeve.slippage")
    fee_tables(doc, fees)
    labels = [("net_sharpe", "Net Sharpe", "x3"), ("cagr", "CAGR", "pct"), ("annual_volatility", "Ann. volatility", "pct"),
              ("max_drawdown", "Max drawdown", "pct"), ("sortino", "Sortino", "x3"), ("calmar", "Calmar", "x3"),
              ("annual_turnover", "Turnover a year", "x2"), ("annual_costs", "Costs a year", "pct"),
              ("funding_return", "Funding, cumulative", "dpct"), ("mean_gross_exposure", "Mean gross exposure", "x3"),
              ("btc_beta", "BTC beta", "d3"), ("btc_alpha_tstat", "Alpha t-stat", "x2"), ("dsr", "Deflated Sharpe", "x3")]
    doc.table("Two sleeves against three",
              [dict(metric=h, two=show(versus[TWO][k], f), three=show(versus[THREE][k], f)) for k, h, f in labels],
              [("metric", "Metric", "text"), ("two", "XS + TS", "text"), ("three", "XS + TS + Pairs", "text")],
              f"Three minus two: Sharpe {change['delta_sharpe']:+.3f}, 95% interval [{change['ci_low']:+.3f}, "
              f"{change['ci_high']:+.3f}]. Pairs lower volatility and drawdown but do not raise the Sharpe ratio.",
              "multi_sleeve.two_versus_three.metrics")
    doc.table("Two against three by regime",
              [dict(regime=r, **{f"{k}_{t}": d.set_index("strategy")[k][n] for n, t in ((TWO, "two"), (THREE, "three"))
                                 for k in ("net_sharpe", "cagr", "max_drawdown")})
               for r, d in split.groupby("regime", sort=False)],
              [("regime", "Regime", "text"), *((f"{k}_{t}", f"{h} {w}", f) for k, h, f in (
                  ("net_sharpe", "Sharpe", "x3"), ("cagr", "CAGR", "pct"), ("max_drawdown", "Max DD", "pct"))
                  for t, w in (("two", "two"), ("three", "three")))], path="multi_sleeve.regimes")
    doc.table("What diversification should add", arithmetic,
              [("book", "Book", "text"), ("mean_standalone_sharpe", "Mean sleeve Sharpe", "x3"),
               ("mean_pairwise_correlation", "Mean correlation", "x3"),
               ("diversification_multiplier", "Diversification multiplier", "x3"),
               ("implied_sharpe", "Implied Sharpe", "x3"), ("sharpe_without_netting", "Without netting", "x3"),
               ("actual_sharpe", "Actual Sharpe", "x3")],
              "Implied Sharpe is the mean sleeve Sharpe times the multiplier for sleeves held at equal risk. Pairs diversify, but "
              "their lower Sharpe offsets that almost exactly. Netting shared contracts explains the last step. The step before it "
              "comes from scaling the combined book every day instead of holding a fixed mix.",
              "multi_sleeve.two_versus_three.diversification")
    return out


def fee_audit(b):
    """Where the fee rates come from, and what other rates would have done to the three-sleeve book."""
    rates = pd.read_csv(ROOT / GOLD / "pit_commission_rates.csv")
    snapshot = pd.read_csv(ROOT / "inputs/commission_rates.csv")
    levels = rates.groupby(["source", "maker", "taker"]).size().rename("symbols").reset_index()
    pnl = pd.read_parquet(TICKERS_NEW / "daily_ticker_pnl.parquet", filters=[("book", "==", "three_sleeve")],
                          columns=["trade_date", "symbol", "turnover", "fees"])
    pnl = pnl[pnl.trade_date.le(END)].merge(rates[["symbol", "source"]], on="symbol")
    check("Three-sleeve traded notional in the ticker file matches the book", pnl.turnover.sum(), b.turnover.sum(), 1e-9)
    check("Fees equal 0.05% of traded notional", pnl.fees.sum(), 5e-4 * b.turnover.sum(), 1e-9)
    table = pnl.pivot_table(index=pnl.trade_date.dt.year, columns="source", values="turnover", aggfunc="sum")
    shares = [dict(year=str(y), traded_notional=r.sum(), verified=r.binance_api, share=r.binance_api / r.sum())
              for y, r in table.iterrows()]
    shares.append(dict(year="2022-2026", traded_notional=table.to_numpy().sum(), verified=table.binance_api.sum(),
                       share=table.binance_api.sum() / table.to_numpy().sum()))

    def case(label, fee, slip):
        d = b.assign(fees=b.turnover * fee)
        x = metrics(d, 9, slip)
        return dict(case=label, fee_rate=fee, slippage_bps=slip, **{k: x[k] for k in (
            "net_sharpe", "cagr", "annual_volatility", "max_drawdown", "fees_return", "slippage_return")})

    cases = [case("study: 0.05% taker, 5 bps", 5e-4, 5), case("(a) 0.04% taker", 4e-4, 5),
             case("(b) 0.045% taker, 10% BNB discount", 4.5e-4, 5), case("(c) 0.02% maker, hypothetical", 2e-4, 5),
             *(case(f"(d) 0.05% taker, {s} bps", 5e-4, s) for s in (0, 2, 5, 10, 15, 25)),
             case("no fees and no slippage", 0, 0)]
    check("Counterfactual base case equals the saved book", cases[0]["net_sharpe"], metrics(b, 9)["net_sharpe"], 1e-10)
    return dict(symbols=len(rates), rate_levels=levels,
                verified_symbols=sorted(rates.symbol[rates.source.eq("binance_api")]),
                static_snapshot_sources=snapshot.source.value_counts().to_dict(),
                static_default_symbols=sorted(snapshot.symbol[snapshot.source.eq("public_default")]),
                verified_share_of_notional=shares, counterfactuals=cases)


def fee_tables(doc, fees):
    doc.table("Fee rates in the point-in-time study", fees["rate_levels"],
              [("source", "Source", "text"), ("symbols", "Contracts", "int"), ("maker", "Maker", "fee"), ("taker", "Taker", "fee")],
              "`binance_api` rates were read from the exchange for contracts on the static snapshot list. `public_default` fills "
              "the rest with the published standard rate. Both groups use the same numbers, so every fill pays 0.05%. No "
              "historical fee schedule is in the data.", "multi_sleeve.fees.rate_levels")
    names = [x.removesuffix("USDT") for x in fees["verified_symbols"]]
    doc.text(f"The {len(names)} contracts with an API rate, without the USDT suffix: {', '.join(names)}. "
             "JSON: `multi_sleeve.fees.verified_symbols`")
    doc.paths.append("multi_sleeve.fees.verified_symbols")
    doc.table("Share of three-sleeve traded notional on API-verified contracts", fees["verified_share_of_notional"],
              [("year", "Year", "text"), ("traded_notional", "Traded notional (x equity)", "x2"),
               ("verified", "On verified contracts", "x2"), ("share", "Share", "pct1")],
              "Traded notional is the sum of absolute trades as a multiple of equity at the time.",
              "multi_sleeve.fees.verified_share_of_notional")
    doc.table("Three-sleeve book under other cost assumptions", fees["counterfactuals"],
              [("case", "Case", "text"), ("fee_rate", "Fee", "fee"), ("slippage_bps", "Slippage (bps)", "int"),
               ("net_sharpe", "Net Sharpe", "x3"), ("cagr", "CAGR", "pct"), ("max_drawdown", "Max DD", "pct"),
               ("fees_return", "Fees paid", "pct"), ("slippage_return", "Slippage paid", "pct")],
              "Exact arithmetic on saved daily rows with trades held fixed. Cheaper fees would also have let more breakout "
              "rules through the cost filter, which is not modelled. The other fee rates are hypothetical inputs, not records.",
              "multi_sleeve.fees.counterfactuals")


# ---------------------------------------------------------------- 7. breakout cost filter

def eligible(m, turnover):
    """Same rule as eligibility_path, vectorized: a horizon trades while its yearly cost stays inside 0.15 of Sharpe."""
    vol = (m.returns.rolling(60, min_periods=60).std() * np.sqrt(365)).to_numpy()
    limit = .15 * vol / (2 * (m.commission.taker.to_numpy() + 5e-4))
    out = np.zeros((*m.c.shape, len(HORIZONS)), bool)
    for t in refit_indices(m.index, "quarterly"):
        out[t + 1:] = np.asarray(turnover) <= np.nan_to_num(limit[t - 1])[:, None]
    return out


def shorter(m, end):
    """The same market cut after a date, for quick runs on the early sample."""
    n, cut = m.index.get_loc(end) + 1, copy.copy(m)
    for name in ("index", "ids", "rows", "prev", "live", "fees", "r", "terminal", "btc", "same", "mid", "covariance"):
        setattr(cut, name, getattr(m, name)[:n])
    return cut


def cost_filter(doc, m, multi_daily):
    raw = breakouts(m)
    sigma = m.returns.rolling(60, min_periods=60).std() * np.sqrt(365)
    vol_ts, vol_xs = m.pack(sigma.shift()), m.pack(sigma.clip(lower=.40).shift())

    def book(rule, study, market=m):
        """One breakout book from forecasts [day, name], built as the TS or XS study builds it."""
        vol = (vol_ts if study == "ts" else vol_xs)[:len(market.index)]
        f = market.pack(pd.DataFrame(rule).shift())
        valid = market.live & np.isfinite(f) & (vol > 0)
        unit = np.divide(1, vol, out=np.zeros_like(vol), where=valid)
        if study == "ts":
            return lambda control: market.control(.1 * unit * f / 20, valid, control, normal=.05 * unit)
        rank = pd.DataFrame(np.where(valid, f, np.nan)).rank(axis=1, pct=True)
        centered = rank.sub(rank.mean(axis=1), axis=0).to_numpy()
        return lambda control: market.control(np.where(valid, centered * unit, 0), valid, control, valid.astype(float))

    carver_year = tuple(EXPECTED_TURNOVER[h] * 365 / 256 for h in HORIZONS)
    new = {s: BREAKOUT_TURNOVER[s][BUFFER] for s in ("ts", "xs")}
    check("Carver table in config equals the one the filter code uses", dict(CARVER_BREAKOUT_TURNOVER), EXPECTED_TURNOVER)
    for label, turnover in (("old", None), ("new TS", new["ts"]), ("new XS", new["xs"])):
        path, _ = eligibility_path(m.c, m.commission.maker, m.commission.taker, taker_share=1, slippage_bps=5,
                                   risk_window=60, schedule="quarterly", turnover=turnover)
        check(f"Vectorized cost filter equals eligibility_path, {label} table",
              bool(np.array_equal(path, eligible(m, carver_year if turnover is None else turnover))), True)

    # Repeat the 2020-21 turnover measurement behind the new table.
    early, measured = shorter(m, "2022-01-03"), []
    for study in ("ts", "xs"):
        alone = [book(raw[:len(early.index), :, j], study, early) for j in range(len(HORIZONS))]
        for control in CONTROLS:
            found = []
            for make in alone:
                d = early.account(make(control)).loc["2020-01-01":"2021-12-30"]
                found.append(d.turnover.mean() * 365 / (2 * d.gross_exposure.mean()))
            measured.append(dict(study=study, control=control, **{f"h{h}": x for h, x in zip(HORIZONS, found)}))
            check(f"Measured 2020-21 round trips, {study} {control}", found, BREAKOUT_TURNOVER[study][control], .051)
    log("breakout turnover measured again")
    tables = [dict(table="Carver, per 256-day year (config.py)", **{f"h{h}": EXPECTED_TURNOVER[h] for h in HORIZONS}),
              dict(table="Carver, per 365-day year (old filter)", **{f"h{h}": x for h, x in zip(HORIZONS, carver_year)}),
              *(dict(table=f"Measured, {s.upper()} study, {c}", **{f"h{h}": x for h, x in zip(HORIZONS, v)})
                for s in ("ts", "xs") for c, v in BREAKOUT_TURNOVER[s].items())]

    # How often each horizon passes, on days a ticker is eligible to trade.
    window = (m.index >= START) & (m.index <= END)
    trade = (m.members & m.o.notna() & sigma.shift().gt(0)).to_numpy() & window[:, None]
    ready = np.vstack([np.zeros((1, *raw.shape[1:]), bool), np.isfinite(raw)[:-1]])
    shares = []
    masks = {("old", "TS and XS"): eligible(m, carver_year), ("new", "TS"): eligible(m, new["ts"]),
             ("new", "XS"): eligible(m, new["xs"])}
    for (version, study), passes in masks.items():
        at_open = np.vstack([np.zeros((1, *raw.shape[1:]), bool), passes[:-1]])
        for symbol in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "PAXGUSDT", "all members"):
            days = trade if symbol == "all members" else trade & (np.asarray(m.names) == symbol)
            on, has = at_open[days], ready[days]
            shares.append(dict(filter=version, study=study, symbol=symbol, eligible_days=int(days.sum()),
                               **{f"pass_h{h}": x for h, x in zip(HORIZONS, on.mean(0))},
                               **{f"active_h{h}": x for h, x in zip(HORIZONS, (on & has).mean(0))}))
    for folder, version, study in ((TICKERS_OLD, "old", "TS and XS"), (TICKERS_NEW, "new", "TS")):
        columns = [f"breakout_{h}" for h in HORIZONS]
        s = pd.read_parquet(folder / "daily_ticker_signals.parquet", columns=["trade_date", "symbol", *columns])
        s = s[s.trade_date.le(END)]
        for symbol in ("BTCUSDT", "PAXGUSDT", "all members"):
            x = s if symbol == "all members" else s[s.symbol.eq(symbol)]
            row = next(r for r in shares if (r["filter"], r["study"], r["symbol"]) == (version, study, symbol))
            check(f"Active breakout share, {version} filter, {symbol}, matches the saved signals",
                  [row[f"active_h{h}"] for h in HORIZONS], x[columns].notna().mean().to_numpy(), 1e-12)

    # Rebuild only the breakout half of the XS and TS sleeves under other tables.
    legs = pd.read_parquet(ROOT / PAIRS_DIR / "daily_leg_weights.parquet", filters=[("spec", "==", PAIRS[0])])
    fixed = {"XS": m.load(WEIGHTS[XS_DIR], XS[0]), "TS": m.load(WEIGHTS[TS_DIR], TS[0]),
             "Pairs": m.pack(legs.pivot(index="timestamp", columns="symbol", values="weight").reindex(
                 columns=m.names, fill_value=0))}
    base, runs = full(daily_of(multi_daily, THREE)).net_return, []
    for label, scale in (("new table (v3)", 1.), ("new table x 0.75", .75), ("new table x 1.25", 1.25),
                         ("new table x 0.50", .5), ("new table x 2.00", 2.), ("no filter", 0.), ("Carver table (v2_paxg)", None)):
        w = {}
        for s in ("ts", "xs"):
            passes = eligible(m, carver_year if scale is None else np.asarray(new[s]) * scale) if scale != 0 else True
            w[s] = book(average(np.where(passes, raw, np.nan)), s)(BUFFER)
        sleeves = {"XS": (fixed["XS"] + w["xs"]) / 2, "TS": (fixed["TS"] + w["ts"]) / 2, "Pairs": fixed["Pairs"]}
        three = full(combine(m, sleeves, ("XS", "TS", "Pairs"))[1])
        two = full(combine(m, sleeves, ("XS", "TS"))[1])
        x = metrics(three, 9)
        runs.append(dict(case=label, net_sharpe=x["net_sharpe"], cagr=x["cagr"], annual_volatility=x["annual_volatility"],
                         max_drawdown=x["max_drawdown"], annual_turnover=x["annual_turnover"],
                         two_sleeve_sharpe=metrics(two, 9)["net_sharpe"],
                         ts_breakout_sharpe=metrics(full(m.account(w["ts"])), 82)["net_sharpe"],
                         xs_breakout_sharpe=metrics(full(m.account(w["xs"])), 36)["net_sharpe"],
                         **{f"against_v3_{k}": v for k, v in paired(base, three.net_return).items()}))
        log(f"cost filter run: {label}, three-sleeve Sharpe {x['net_sharpe']:.4f}")
    saved = {t: pd.read_csv(ROOT / f / "combined_summary.csv").set_index("strategy").net_sharpe[THREE]
             for t, (f, _) in VERSIONS.items()}
    check("Rebuilt three-sleeve Sharpe, new table, equals v3", runs[0]["net_sharpe"], saved["v3"], 1e-10)
    check("Rebuilt three-sleeve Sharpe, Carver table, equals v2_paxg", runs[-1]["net_sharpe"], saved["v2_paxg"], 1e-10)
    out = dict(rule="A horizon trades while round trips a year x twice the one-way cost / annual volatility is at most 0.15. "
                    "Checked each quarter on the last completed close.",
               turnover_tables=tables, measured_again=measured, pass_shares=shares, sensitivity=runs)

    doc.chapter("Breakout cost filter", out["rule"] + " One-way cost is the 0.05% taker fee plus 5 bps.")
    horizon = [(f"h{h}", f"{h} days", "x1") for h in HORIZONS]
    doc.table("Round trips a year assumed for each breakout horizon", tables, [("table", "Table", "text"), *horizon],
              "`momo_bot/research/config.py` stores Carver's numbers per 256 business days. `eligibility_path` multiplies them "
              "by 365/256, which gives the familiar 107, 50, 25, 12 and 6. The measured rows come from 2020-21, before the "
              "first test day, and were reproduced here to within 0.05.", "cost_filter.turnover_tables")
    order = {"old": "Old filter", "new": "New filter"}
    doc.table("Share of eligible days on which each horizon passes the filter",
              [dict(r, version=order[r["filter"]]) for r in sorted(shares, key=lambda r: r["symbol"] == "all members")],
              [("symbol", "Contract", "text"), ("version", "Filter", "text"), ("study", "Study", "text"),
               ("eligible_days", "Eligible days", "int"), *((f"pass_h{h}", f"{h} days", "pct1") for h in HORIZONS)],
              "Eligible days are member-days with an open price and 60 days of volatility, 2022-01-01 to 2026-12-20. A pass "
              "does not require enough price history for the rule itself. The JSON also gives `active` shares, which do.",
              "cost_filter.pass_shares")
    doc.table("Three-sleeve book under other turnover tables", runs,
              [("case", "Turnover table", "text"), ("net_sharpe", "Net Sharpe", "x3"), ("cagr", "CAGR", "pct"),
               ("max_drawdown", "Max DD", "pct"), ("annual_turnover", "Turnover/yr", "x1"),
               ("two_sleeve_sharpe", "Two-sleeve Sharpe", "x3"), ("ts_breakout_sharpe", "TS breakout alone", "x3"),
               ("xs_breakout_sharpe", "XS breakout alone", "x3"), ("against_v3_delta_sharpe", "Change from v3", "d3"),
               ("against_v3_ci_low", "95% low", "d3"), ("against_v3_ci_high", "95% high", "d3")],
              "Only the breakout books are rebuilt. EWMAC and pairs stay as saved. The first and last rows reproduce the saved "
              "v3 and v2_paxg books. Looser tables, down to no filter at all, do as well or slightly better, and stricter ones "
              "do worse. Only the gap to the Carver table is clear of zero.", "cost_filter.sensitivity")
    return out


# ---------------------------------------------------------------- 8. individual tickers

def ticker_books(m):
    """Each ticker's own 15% volatility EWMAC book, split into price, funding and cost. Mirrors standalone()."""
    def dense(x):
        out = np.zeros((len(m.index), len(m.names) + 1))
        out[m.rows, m.ids] = x
        return out[:, :-1]

    vol = (m.returns.rolling(60, min_periods=60).std() * np.sqrt(365)).shift().to_numpy()
    forecast = pd.DataFrame(average(signals(m, 60, "ts", "ts")[BUFFER])).shift().to_numpy()
    valid = (m.members & m.o.notna()).to_numpy() & (vol > 0) & np.isfinite(forecast)
    size = np.divide(.15, vol, out=np.zeros_like(vol), where=valid)
    target = np.where(valid, np.clip(np.nan_to_num(forecast) / 10 * size, -2, 2), 0)
    ret, last, fee, same, mid = map(dense, (m.r, m.terminal, m.fees, m.same, m.mid))
    held, prior = np.zeros_like(target), np.zeros_like(target)
    for t in range(1, len(target)):
        prior[t] = held[t-1] * (1 + ret[t-1]) * (1 - last[t-1]) / (1 + held[t-1] * ret[t-1])
        held[t] = np.where(valid[t], np.clip(prior[t], target[t] - .25 * size[t], target[t] + .25 * size[t]), 0)
    trades = abs(held - prior) + abs(held) * (1 + ret) * last
    carried = np.vstack([np.zeros_like(held[:1]), held[:-1] * (1 - last[:-1])])
    parts = dict(price=held * ret, funding=held * same + carried * mid, cost=trades * (fee + 5e-4), turnover=trades)
    valid[-1] = False
    return {k: pd.DataFrame(np.where(valid, v, np.nan), m.index, m.names) for k, v in parts.items()}


def tickers(doc, m, multi_daily):
    new, old = (pd.read_csv(f / "ticker_standalone_sharpes.csv") for f in (TICKERS_NEW, TICKERS_OLD))
    signal_names = ["ts_ewmac", "ts_ewmac_mid", "ts_breakout", "ts_breakout_mid"]

    def spread(d, build):
        for scope, x in (("all tickers", d), ("365 days or more", d[d.days >= 365])):
            for name in signal_names:
                y = x[x.signal.eq(name) & x.net_sharpe.notna()]
                q = y.net_sharpe.quantile([.05, .25, .5, .75, .95]).to_numpy()
                yield dict(build=build, scope=scope, signal=name, tickers=len(y), mean=y.net_sharpe.mean(), median=q[2],
                           p05=q[0], p25=q[1], p75=q[3], p95=q[4], min=y.net_sharpe.min(), max=y.net_sharpe.max(),
                           share_positive=y.net_sharpe.gt(0).mean(),
                           share_above_two_se=y.net_sharpe.gt(2 * y.sharpe_se).mean(),
                           share_below_minus_two_se=y.net_sharpe.lt(-2 * y.sharpe_se).mean())

    stats = [*spread(new, "v3"), *spread(old, "v2_paxg")]
    reliability = {t: read_json(f / "manifest.json")["ticker_sharpe_reliability"]
                   for t, f in (("v3", TICKERS_NEW), ("v2_paxg", TICKERS_OLD))}
    for r in stats:
        if r["scope"] == "365 days or more":
            saved = reliability[r["build"]][r["signal"]]
            check(f"Ticker summary {r['build']} {r['signal']} matches the manifest",
                  [r["tickers"], r["median"], r["share_above_two_se"]],
                  [saved["tickers_with_a_year"], saved["median_sharpe"], saved["share_above_two_standard_errors"]], 1e-10)

    parts = ticker_books(m)
    before = parts["price"] + parts["funding"]
    net = before - parts["cost"]
    table = {t: d.pivot(index="symbol", columns="signal", values="net_sharpe") for t, d in (("new", new), ("old", old))}
    errors = new.pivot(index="symbol", columns="signal", values="sharpe_se")
    window = full(net)
    found = window.mean() / window.std() * np.sqrt(365)
    saved = table["new"].ts_ewmac.dropna()
    check("Ticker EWMAC Sharpe rebuilt for every ticker", found[saved.index].to_numpy(), saved.to_numpy(), 1e-9)

    majors, context = [], []
    for s in MAJORS:
        days = window[s].dropna().index
        hold = m.forward[s].loc[days]
        perp = hold + m.same_full[s].loc[days] + m.mid_full[s].loc[days]
        row = dict(symbol=s, days=len(days), first_day=days[0], ewmac_net=table["new"].ts_ewmac[s], ewmac_se=errors.ts_ewmac[s],
                   ewmac_before_costs=annual_sharpe(before[s].loc[days].to_numpy()),
                   ewmac_price_only=annual_sharpe(parts["price"][s].loc[days].to_numpy()),
                   ewmac_turnover=parts["turnover"][s].loc[days].mean() * 365,
                   buy_hold=annual_sharpe(hold.to_numpy()), buy_hold_after_funding=annual_sharpe(perp.to_numpy()))
        for name, key in (("ts_breakout", "breakout"), ("ts_breakout_mid", "breakout_mid"), ("ts_ewmac_mid", "ewmac_mid")):
            row[f"{key}_old"], row[f"{key}_new"] = table["old"][name][s], table["new"][name][s]
        row["breakout_se"] = errors.ts_breakout[s]
        majors.append(row)
        x = net[s].loc["2020-01-01":"2021-12-31"].dropna()
        context.append(dict(symbol=s, days=len(x), first_day=x.index[0] if len(x) else None,
                            ewmac_net=annual_sharpe(x.to_numpy()) if len(x) >= 180 else None,
                            buy_hold=annual_sharpe(m.forward[s].loc[x.index].to_numpy()) if len(x) >= 180 else None))

    # How many separate bets are these?
    count = window.notna().sum()
    year_plus = count.index[count >= 365]
    corr = window[year_plus].corr(min_periods=365)
    upper = corr.to_numpy()[np.triu_indices(len(corr), 1)]
    rho = np.nanmean(upper)
    crypto = corr.PAXGUSDT.drop("PAXGUSDT").dropna()
    whole = count.index[count == len(window)]

    def bets(frame):
        c = np.corrcoef(frame.to_numpy().T)
        n, r = len(c), c[np.triu_indices(len(c), 1)].mean()
        lam = np.linalg.eigvalsh(c)
        return dict(tickers=n, mean_correlation=r, effective_bets=n / (1 + (n - 1) * r),
                    participation_ratio=lam.sum() ** 2 / (lam ** 2).sum(), largest_eigenvalue_share=lam[-1] / n)

    independence = dict(
        pairwise=dict(tickers=len(year_plus), pairs=len(upper), pairs_with_365_common_days=int(np.isfinite(upper).sum()),
                      mean_correlation=rho, median_correlation=np.nanmedian(upper), p05=np.nanpercentile(upper, 5),
                      p95=np.nanpercentile(upper, 95),
                      effective_bets={str(n): n / (1 + (n - 1) * rho) for n in (90, 100, len(year_plus))},
                      limit_for_many_tickers=1 / rho),
        paxg=dict(crypto_tickers=len(crypto), mean_correlation=crypto.mean(), min=crypto.min(), max=crypto.max()),
        balanced_ewmac=bets(window[whole]), balanced_buy_and_hold=bets(full(m.forward)[whole]),
        balanced_tickers=list(whole))

    contributions = pd.read_csv(TICKERS_NEW / "ticker_contributions.csv").query("book == 'three_sleeve'").drop(columns="book")
    contributions = contributions.sort_values("net_contribution", ascending=False)
    b = full(daily_of(multi_daily, THREE))
    check("Ticker contributions add up to the three-sleeve book", contributions.net_contribution.sum(), b.net_return.sum(), 1e-9)
    top = contributions.net_contribution
    concentration = dict(tickers=len(top), positive=int((top > 0).sum()), total=top.sum(), top10=top.head(10).sum(),
                         bottom10=top.tail(10).sum(), gross=contributions.gross_contribution.sum(),
                         funding=contributions.funding.sum(), costs=contributions.costs.sum())

    latest = pd.read_csv(TICKERS_NEW / "latest_ticker_signals.csv")
    keep = ["symbol", "three_sleeve_weight", "ts_ewmac", "ts_ewmac_mid", "ts_breakout", "ts_breakout_mid",
            "xs_ewmac_percentile", "xs_breakout_percentile", "volatility_60d", "ts_ewmac_sharpe", "sharpe_days"]
    state = daily_of(multi_daily, THREE).iloc[-1]
    w = latest.three_sleeve_weight
    check("Latest weights add up to the saved gross exposure", w.abs().sum(), state.gross_exposure, 1e-9)
    posture = dict(position_open=str(m.index[-1].date()), signal_open=latest.trade_date.iloc[0], eligible=len(latest),
                   gross_exposure=state.gross_exposure, net_exposure=state.net_exposure, ex_ante_vol=state.ex_ante_vol,
                   longs=int((w > 0).sum()), shorts=int((w < 0).sum()), long_exposure=w.clip(lower=0).sum(),
                   short_exposure=w.clip(upper=0).sum())
    snapshot_stats = [dict(signal=k, tickers=int(latest[k].notna().sum()), mean=latest[k].mean(), median=latest[k].median(),
                           min=latest[k].min(), max=latest[k].max(), positive=int(latest[k].gt(0).sum()),
                           negative=int(latest[k].lt(0).sum())) for k in signal_names]
    wide = table["new"].join(table["old"], rsuffix="_old_filter").join(
        new[new.signal.eq("ts_ewmac")].set_index("symbol")[["days", "sharpe_se"]].add_prefix("ts_ewmac_")).reset_index()
    out = dict(sharpe_distribution=stats, reliability=reliability, majors=majors, context_2020_2021=context,
               independence=independence, contributions=contributions, concentration=concentration, posture=posture,
               snapshot_stats=snapshot_stats, snapshot=latest[keep], standalone_sharpes=wide)

    doc.chapter("Individual tickers",
                "Each ticker is traded alone at 15% target volatility with the study's buffer, fees, slippage and funding, on the "
                "days it is a member. The standard error of one Sharpe ratio is about 0.45 with five years of data and about 1 "
                "with one year.")
    doc.table("Spread of single-ticker net Sharpe ratios", stats,
              [("build", "Build", "text"), ("scope", "Scope", "text"), ("signal", "Signal", "text"), ("tickers", "Tickers", "int"),
               ("median", "Median", "x3"), ("mean", "Mean", "x3"), ("p05", "p05", "x3"), ("p25", "p25", "x3"),
               ("p75", "p75", "x3"), ("p95", "p95", "x3"), ("min", "Min", "x3"), ("max", "Max", "x3"),
               ("share_positive", "Share > 0", "pct1"), ("share_above_two_se", "Share > 2 SE", "pct1")],
              "By chance alone about 2.3% of tickers would sit more than two standard errors above zero.",
              "tickers.sharpe_distribution")
    doc.table("Major contracts, 2022-01-01 to 2026-12-20", majors,
              [("symbol", "Contract", "text"), ("days", "Days", "int"), ("first_day", "From", "text"),
               ("ewmac_net", "EWMAC net", "x3"), ("ewmac_se", "SE", "x3"), ("ewmac_before_costs", "EWMAC before costs", "x3"),
               ("breakout_old", "Breakout, old filter", "x3"), ("breakout_new", "Breakout, new filter", "x3"),
               ("ewmac_mid_new", "EWMAC mid", "x3"), ("breakout_mid_new", "Breakout mid, new", "x3"),
               ("buy_hold", "Buy and hold", "x3"), ("buy_hold_after_funding", "Buy and hold after funding", "x3")],
              "Buy and hold covers the same eligible days. Before costs means after funding but before fees and slippage.",
              "tickers.majors")
    doc.table("Context: the same EWMAC book in 2020-21", context,
              [("symbol", "Contract", "text"), ("days", "Days", "int"), ("first_day", "From", "text"),
               ("ewmac_net", "EWMAC net", "x3"), ("buy_hold", "Buy and hold", "x3")],
              "Before the study window. Shown only with 180 or more eligible days.", "tickers.context_2020_2021")
    p, e, h = independence["pairwise"], independence["balanced_ewmac"], independence["balanced_buy_and_hold"]
    doc.table("How many independent bets",
              [dict(item=a, value=v) for a, v in (
                  ("Tickers with 365 or more days", f"{p['tickers']}"),
                  ("Pairs with 365 or more common days", f"{p['pairs_with_365_common_days']:,} of {p['pairs']:,}"),
                  ("Mean pairwise correlation of EWMAC returns", f"{p['mean_correlation']:.3f}"),
                  ("5th to 95th percentile", f"{p['p05']:.3f} to {p['p95']:.3f}"),
                  ("Effective bets among 90 tickers", f"{p['effective_bets']['90']:.2f}"),
                  ("Limit for many tickers, 1 / mean correlation", f"{p['limit_for_many_tickers']:.2f}"),
                  (f"{e['tickers']} tickers present every day: mean correlation", f"{e['mean_correlation']:.3f}"),
                  (f"{e['tickers']} tickers: effective bets", f"{e['effective_bets']:.2f}"),
                  (f"{e['tickers']} tickers: eigenvalue participation ratio", f"{e['participation_ratio']:.2f}"),
                  (f"{e['tickers']} tickers: share of the largest eigenvalue", f"{100 * e['largest_eigenvalue_share']:.1f}%"),
                  ("Same tickers, buy and hold: mean correlation", f"{h['mean_correlation']:.3f}"),
                  ("Same tickers, buy and hold: effective bets", f"{h['effective_bets']:.2f}"),
                  (f"PAXG against {independence['paxg']['crypto_tickers']} crypto tickers: mean correlation",
                   f"{independence['paxg']['mean_correlation']:+.3f}"))],
              [("item", "Item", "text"), ("value", "Value", "text")],
              "Effective bets are N / (1 + (N - 1) x mean correlation).", "tickers.independence")
    doc.table("Does a ticker's Sharpe ratio persist?",
              [dict(build=t, signal=k, **v) for t, d in reliability.items() for k, v in d.items()],
              [("build", "Build", "text"), ("signal", "Signal", "text"), ("tickers", "Tickers", "int"),
               ("rank_correlation", "Rank correlation", "d3"), ("p_value", "p-value", "x3"),
               ("tickers_with_a_year", "Tickers, 365+ days", "int"), ("median_sharpe", "Median Sharpe", "x3")],
              "Spearman correlation between Sharpe ratios before and after 2024-07-01, for tickers with 180 or more days in both.",
              "tickers.reliability")
    columns = [("symbol", "Contract", "text"), ("days", "Days", "int"), ("net_contribution", "Net", "dpct"),
               ("gross_contribution", "Price", "dpct"), ("funding", "Funding", "dpct"), ("costs", "Costs", "pct"),
               ("net_sharpe", "Sharpe", "x3"), ("mean_abs_weight", "Mean abs weight", "pct"),
               ("max_abs_weight", "Max abs weight", "pct")]
    note = "Contributions are sums of daily returns on the book's equity and add up to the saved book."
    doc.table("Ten largest contributors to the three-sleeve book", contributions.head(10), columns, note, "tickers.contributions")
    doc.table("Ten largest detractors from the three-sleeve book", contributions.tail(10)[::-1], columns,
              f"{concentration['tickers']} contracts traded. The top ten add {show(concentration['top10'], 'dpct')} and the bottom "
              f"ten {show(concentration['bottom10'], 'dpct')} of a total {show(concentration['total'], 'dpct')}.",
              "tickers.contributions")
    doc.table("Signals for the 2026-12-22 open", snapshot_stats,
              [("signal", "Signal", "text"), ("tickers", "Tickers", "int"), ("mean", "Mean", "x2"), ("median", "Median", "x2"),
               ("min", "Min", "x2"), ("max", "Max", "x2"), ("positive", "Positive", "int"), ("negative", "Negative", "int")],
              f"Forecasts run from -20 to +20. {posture['eligible']} contracts are eligible.", "tickers.snapshot_stats")
    view = [("symbol", "Contract", "text"), ("ts_ewmac", "EWMAC", "d2"), ("ts_breakout", "Breakout", "d2"),
            ("xs_ewmac_percentile", "XS EWMAC pct", "x2"), ("xs_breakout_percentile", "XS breakout pct", "x2"),
            ("volatility_60d", "60-day vol", "pct1"), ("three_sleeve_weight", "Three-sleeve weight", "dpct")]
    ranked = latest.sort_values("ts_ewmac", ascending=False)
    doc.table("Ten strongest EWMAC signals", ranked.head(10), view,
              "Signals use closes through 2026-12-21. Weights are the positions held from the 2026-12-21 open.", "tickers.snapshot")
    doc.table("Ten weakest EWMAC signals", ranked.tail(10)[::-1], view, path="tickers.snapshot")
    doc.table("Major contracts in the snapshot", latest.set_index("symbol").reindex(
        [s for s in MAJORS if s in set(latest.symbol)]).reset_index(), view, path="tickers.snapshot")
    doc.table("Three-sleeve posture from the 2026-12-21 open",
              [dict(item=a, value=v) for a, v in (
                  ("Gross exposure", f"{posture['gross_exposure']:.3f}"), ("Net exposure", f"{posture['net_exposure']:+.3f}"),
                  ("Long exposure", f"{posture['long_exposure']:+.3f}"), ("Short exposure", f"{posture['short_exposure']:+.3f}"),
                  ("Contracts long, short", f"{posture['longs']}, {posture['shorts']}"),
                  ("Expected volatility", f"{100 * posture['ex_ante_vol']:.1f}%"))],
              [("item", "Item", "text"), ("value", "Value", "text")], path="tickers.posture")
    return out


# ---------------------------------------------------------------- 9. live status, lineage and front matter

def operations(doc):
    """What the live files say. Paths, addresses and settings in the error text stay out of the output."""
    out = {}
    path = REPO / "data_store/xsec20_runtime/manifest.json"
    if path.exists():
        j = read_json(path)
        out["runtime"] = {k: j.get(k) for k in ("model", "config_id", "data_cutoff", "generated_at", "universe_as_of",
                                                "universe_assets", "validation_net_sharpe", "holdout_net_sharpe",
                                                "final_weights_strictly_neutral", "holdout_max_absolute_net_exposure")}
    path = ROOT / "inputs/refresh_coverage.json"
    if path.exists():
        j = read_json(path)
        out["refresh"] = dict(required_candle=j["required_candle"], status=j["status"],
                              missing={k: len(j[k]) for k in ("missing_close", "missing_open", "missing_funding")},
                              failures=len(j["failures"]))
    path = REPO / "data_store/dashboard_publish_state.json"
    if path.exists():
        j = read_json(path)
        code = re.search(r"exit status (\d+)", j.get("error") or "")
        out["publish"] = dict(stage=j["stage"], updated_at=j["updated_at"], version=j["version"], data_cutoff=j["data_cutoff"],
                              exit_status=int(code.group(1)) if code else None,
                              exit_status_hex=f"0x{int(code.group(1)):08X}" if code else None)
    path = REPO / "data_store/dashboard_exports"
    if path.exists():
        names = sorted(p.name for p in path.iterdir() if p.is_dir())
        out["export_bundles"] = names
        have = {n[:8] for n in names}
        out["december_days_without_bundle"] = [f"{d:%Y-%m-%d}" for d in pd.date_range("2026-12-01", max(have))
                                               if f"{d:%Y%m%d}" not in have]
    a, b, c = (out.get(k, {}) for k in ("runtime", "refresh", "publish"))
    rows = [("Live model", a.get("model")), ("Live data cutoff", (a.get("data_cutoff") or "")[:10]),
            ("Runtime files generated", a.get("generated_at")), ("Live universe pinned as of", (a.get("universe_as_of") or "")[:10]),
            ("Refresh for candle", (b.get("required_candle") or "")[:10]), ("Refresh status", b.get("status")),
            ("Last publish stage", c.get("stage")), ("Last publish time", c.get("updated_at")),
            ("Publish exit status", f"{c.get('exit_status')} ({c.get('exit_status_hex')})"),
            ("Latest export bundles", ", ".join(out.get("export_bundles", [])[-3:]) or "none"),
            ("December days without an export bundle",
             ", ".join(str(int(d[-2:])) for d in out.get("december_days_without_bundle", [])) or "none"),
            ("Live weights strictly dollar-neutral", a.get("final_weights_strictly_neutral")),
            ("Sharpe ratios the live manifest advertises, validation and holdout",
             f"{a.get('validation_net_sharpe', 0):.2f}, {a.get('holdout_net_sharpe', 0):.2f}")]
    doc.chapter("Live system status",
                "Read from the live folders at run time. Everything above uses the frozen research cutoff of 2026-12-21.")
    doc.table("Refresh and publish state", [dict(item=k, value=v) for k, v in rows],
              [("item", "Item", "text"), ("value", "Value", "text")],
              f"The data refresh through the {(b.get('required_candle') or 'latest')[:10]} candle is marked {b.get('status')}. The "
              f"dashboard publish that followed is marked {c.get('stage')}. The advertised Sharpe ratios come from the static "
              "universe.", "operations")
    return out


def lineage():
    """Do the files on disk still match the hashes each study recorded?"""
    seen, rows = {}, []

    def digest(path):
        if path not in seen:
            with open(path, "rb") as f:
                seen[path] = hashlib.file_digest(f, "sha256").hexdigest()
        return seen[path]

    def add(study, name, expected):
        name = name.replace("\\", "/")
        name = name[name.index("data_store/") + 11:] if "data_store/" in name else name
        path = next((p for p in (ROOT.parent / name, ROOT / name) if p.exists()), None)
        status = "missing" if path is None else "match" if digest(path) == expected else "changed since the run"
        rows.append(dict(study=study, file=path.relative_to(ROOT.parent).as_posix() if path else name, status=status))

    for study in (XS_DIR, TS_DIR):
        for u, meta in read_json(ROOT / study / "study_manifest.json")["universes"].items():
            for name, expected in meta["input_hashes"].items():
                add(f"{study}, {u}", name, expected)
    for v in read_json(ROOT / PAIRS_DIR / "study_manifest.json")["inputs"].values():
        add(PAIRS_DIR, v["path"], v["sha256"])
    for study, file, key in ((MULTI_DIR, "study_manifest", "input_hashes"), (TICKERS_NEW.name, "manifest", "input_hashes"),
                             ("multi_sleeve_v2_paxg", "study_manifest", "input_hashes"),
                             (TICKERS_OLD.name, "manifest", "input_hashes"),
                             (MULTI_DIR, "cost_filter_impact_manifest", "inputs"),
                             ("multi_sleeve_v2_paxg", "paxg_impact_manifest", "inputs")):
        for name, expected in read_json(ROOT / study / f"{file}.json")[key].items():
            add(study, name, expected)
    old = read_json(ROOT / "multi_sleeve_v2/study_manifest.json")["input_hashes"]
    expected = next(v for k, v in old.items() if k.endswith("pit_universe_10m.parquet"))
    add("multi_sleeve_v2", f"{ROOT.name}/{NO_GOLD}/pit_universe_10m.parquet", expected)
    changed = sorted({r["file"] for r in rows if r["status"] != "match"})
    live = {"crypto_research_prices_1d.pkl", f"{ROOT.name}/inputs/portfolio_open_prices.parquet",
            f"{ROOT.name}/inputs/funding_events.parquet"}
    check("Only files the live refresh appends to differ from their recorded hashes", set(changed) <= live, True)

    # Those files keep growing. Test that the archived span did not move.
    pit = ROOT / GOLD
    names = pd.read_parquet(ROOT / "inputs/portfolio_open_prices.parquet").columns
    for label, now, frozen in (
            ("closes", pd.read_pickle(ROOT.parent / "crypto_research_prices_1d.pkl"), "pit_close_prices.parquet"),
            ("opens", pd.read_parquet(ROOT / "inputs/portfolio_open_prices.parquet"), "pit_open_prices.parquet")):
        archive = pd.read_parquet(pit / frozen, columns=list(names))
        now = now[names].reindex(archive.index)
        a, b = now.to_numpy(), archive.to_numpy()
        both = np.isfinite(a)
        check(f"Static {label} through the cutoff still equal the frozen archive", a[both], b[both], 0)
    return dict(files=rows, changed=changed)


def front_matter(out):
    """Headline figures and the points where the evidence differs from the brief. Both quote computed values."""
    u, prog, xs, ts, pr, mu, cf, tk, ops = (out[k] for k in (
        "universe", "progression", "cross_sectional", "time_series", "pairs", "multi_sleeve", "cost_filter", "tickers",
        "operations"))
    books = mu["summary"].set_index("strategy")
    three, two, btc = books.loc[THREE], books.loc[TWO], books.loc["btc_buy_hold"]
    step = {r["strategy"]: r for r in prog["sharpe_steps"]}
    gain = {n: prog[f"{n}_impact"]["multi_sleeve"].query("strategy == @THREE and window == 'full_2022_2026'").iloc[0]
            for n in ("paxg", "cost_filter")}
    pn, tn = pr["normalization"]["pairs_only"], ts["normalization"]
    legs = {k: {r["leg"]: r for r in v["legs"]} for k, v in xs["funding_decomposition"].items()}
    runs = {r["case"]: r for r in cf["sensitivity"]}
    share = mu["fees"]["verified_share_of_notional"][-1]["share"]
    versus = mu["two_versus_three"]["bootstrap_three_minus_two"]
    old = {r["symbol"]: r for r in cf["pass_shares"] if r["filter"] == "old"}
    fresh = {r["symbol"]: r for r in cf["pass_shares"] if r["filter"] == "new" and r["study"] == "TS"}

    headline = [
        ("Three-sleeve book, v3, net Sharpe", f"{three.net_sharpe:.3f}", "multi_sleeve.summary"),
        ("Three-sleeve CAGR, volatility, max drawdown",
         f"{show(three.cagr, 'pct')}, {show(three.annual_volatility, 'pct')}, {show(three.max_drawdown, 'pct')}",
         "multi_sleeve.summary"),
        ("Three-sleeve deflated Sharpe (9 trials), Sharpe standard error", f"{three.dsr:.3f}, {three.sharpe_se:.3f}",
         "multi_sleeve.summary"),
        ("Two-sleeve book, v3, net Sharpe", f"{two.net_sharpe:.3f}", "multi_sleeve.summary"),
        ("BTC buy and hold Sharpe, max drawdown", f"{btc.net_sharpe:.3f}, {show(btc.max_drawdown, 'pct')}", "multi_sleeve.summary"),
        ("Three-sleeve Sharpe by build: v2, v2_paxg, v3",
         f"{step[THREE]['v2']:.3f}, {step[THREE]['v2_paxg']:.3f}, {step[THREE]['v3']:.3f}", "progression.sharpe_steps"),
        ("PAXG effect, 95% interval",
         f"{gain['paxg'].delta_sharpe:+.3f} [{gain['paxg'].delta_ci_low:+.3f}, {gain['paxg'].delta_ci_high:+.3f}]",
         "progression.paxg_impact.multi_sleeve"),
        ("Cost-filter effect, 95% interval",
         f"{gain['cost_filter'].delta_sharpe:+.3f} [{gain['cost_filter'].delta_ci_low:+.3f}, "
         f"{gain['cost_filter'].delta_ci_high:+.3f}]", "progression.cost_filter_impact.multi_sleeve"),
        ("Mean XS Sharpe over 36 books: PIT, static",
         f"{xs['comparison']['mean_sharpe_pit']:.3f}, {xs['comparison']['mean_sharpe_static']:.3f}", "cross_sectional.comparison"),
        ("Walk-forward XS, PIT: top 3, argmax, fixed", ", ".join(
            f"{xs['stitched'].set_index(['universe', 'strategy']).net_sharpe[PIT, k]:.3f}"
            for k in ("regularized_top3", "raw_argmax", "fixed_zero_opt")), "cross_sectional.stitched"),
        ("Walk-forward TS/BO, PIT: top 3, argmax, fixed", ", ".join(
            f"{ts['stitched'].set_index(['universe', 'strategy']).net_sharpe[PIT, k]:.3f}"
            for k in ("regularized_top3", "raw_argmax", "fixed_zero_opt")), "time_series.stitched"),
        ("TS/BO blend Sharpe: raw, normalized daily",
         f"{tn['sharpe_steps']['raw']:.3f}, {tn['sharpe_steps']['normalized']:.3f}", "time_series.normalization"),
        ("Pairs Sharpe: raw, constant leverage, normalized daily",
         f"{pn['sharpe_steps']['raw']:.3f}, {pn['constant_leverage']['net_sharpe']:.3f}, {pn['sharpe_steps']['normalized']:.3f}",
         "pairs.normalization.pairs_only"),
        ("Beta-neutral pairs specs with a negative Sharpe",
         f"{pr['by_hedge_mode']['beta_neutral']['negative_sharpe']} of {pr['by_hedge_mode']['beta_neutral']['specs']}",
         "pairs.by_hedge_mode"),
        ("Three-sleeve notional on API-verified fee rates", show(share, "pct1"), "multi_sleeve.fees"),
        ("Realized volatility against a 15% target: XS, TS/BO, pairs, three-sleeve",
         ", ".join(show(books.annual_volatility[k], "pct1") for k in ("xs_only", "ts_sym_only", "pairs_only", THREE)),
         "multi_sleeve.volatility"),
        ("Median single-ticker EWMAC Sharpe, 365+ days",
         f"{next(r['median'] for r in tk['sharpe_distribution'] if r['build'] == 'v3' and r['scope'].startswith('365') and r['signal'] == 'ts_ewmac'):.3f}",
         "tickers.sharpe_distribution")]
    a, b = legs[XS[0]], legs[XS[1]]
    tails = [xs["funding_decomposition"][k]["by_rate"][0] for k in XS]
    risk = {r["strategy"]: r for r in mu["volatility"]}
    hot = [r["realized"] for k, r in risk.items() if not k.startswith("pairs")]
    day = pn["without_worst_day"]
    absent = ops.get("december_days_without_bundle", [])
    corrections = [
        dict(topic="Pairs normalization",
             brief="Gross exposure scaling accounts for the jump from about 0.053 to about 0.389.",
             finding=f"It does not. At constant leverage the Sharpe stays at {pn['constant_leverage']['net_sharpe']:.3f}. The jump "
                     f"comes from re-weighting days: strong-forecast days lost money and get the least extra leverage. The paired "
                     f"95% interval for the change is [{pn['paired_bootstrap']['ci_low']:+.3f}, {pn['paired_bootstrap']['ci_high']:+.3f}]."),
        dict(topic="One day in the pairs book", brief="Not mentioned.",
             finding=f"{day['day']:%Y-%m-%d} cost the raw book {show(-day['raw_return'], 'pct1')} and the normalized book "
                     f"{show(-day['normalized_return'], 'pct1')}, mostly from a short {day['largest_loss']['symbol']} leg. Without it "
                     f"the Sharpes are {day['raw_sharpe']:.3f} and {day['normalized_sharpe']:.3f}."),
        dict(topic="TS/BO normalization", brief="Explain how daily normalization changes the Sharpe.",
             finding=f"It lowers it, from {tn['sharpe_steps']['raw']:.3f} to {tn['sharpe_steps']['normalized']:.3f}. Turnover rises "
                     f"from {tn['raw']['annual_turnover']:.1f} to {tn['normalized']['annual_turnover']:.1f} times equity a year and "
                     f"the cost outweighs a small gain before costs ({tn['sharpe_steps']['reweighting_days']:+.3f}). CAGR still rises "
                     f"because volatility does."),
        dict(topic="Volatility target", brief="`pairs_only` is scaled to 15% and realizes about 15.0%.",
             finding=f"It does, but it is the exception. Every book with XS or TS in it realized {show(min(hot), 'pct1')} to "
                     f"{show(max(hot), 'pct1')} against the same target, because the risk model runs low. Pairs land on 15% only "
                     f"because the model overstates the risk of hedged legs."),
        dict(topic="Walk-forward baseline", brief="`fixed_zero_opt` on the TS/BO grid.",
             finding=f"It is `{TS[0]}` re-scaled to 15% every day, so its "
                     f"{ts['stitched'].set_index(['universe', 'strategy']).net_sharpe[PIT, 'fixed_zero_opt']:.3f} is not comparable "
                     f"with that book's standalone {ts['summary'].set_index(['universe', 'strategy']).net_sharpe[PIT, TS[0]]:.3f}."),
        dict(topic="Value of the pairs sleeve", brief="Compare two sleeves with three.",
             finding=f"In v3 pairs no longer raise the Sharpe ({two.net_sharpe:.3f} without, {three.net_sharpe:.3f} with, change "
                     f"{versus['delta_sharpe']:+.3f}, interval [{versus['ci_low']:+.3f}, {versus['ci_high']:+.3f}]). In v2 and v2_paxg "
                     f"they did. They still cut volatility and drawdown."),
        dict(topic="Old Carver table", brief="107, 50, 25, 12, 6 round trips a year.",
             finding="Those are the 365-day values. The config stores " + ", ".join(str(v) for _, v in CARVER_BREAKOUT_TURNOVER) +
                     " per 256 business days and the filter multiplies by 365/256, giving " +
                     ", ".join(f"{v * 365 / 256:.1f}" for _, v in CARVER_BREAKOUT_TURNOVER) + "."),
        dict(topic="Cost filter", brief="Check the filter's sensitivity.",
             finding=f"No filter at all gives a three-sleeve Sharpe of {runs['no filter']['net_sharpe']:.3f}, above v3's "
                     f"{three.net_sharpe:.3f}. The v3 gain comes from letting fast horizons trade again, not from fine tuning. On BTC "
                     f"the 20-day rule passed {100 * old['BTCUSDT']['pass_h20']:.1f}% of days before and "
                     f"{100 * fresh['BTCUSDT']['pass_h20']:.1f}% after."),
        dict(topic="XS funding", brief="XS earns +10% to +15% cumulative funding.",
             finding=f"The two books in the portfolio earned {show(xs['funding_decomposition'][XS[0]]['total'], 'dpct')} and "
                     f"{show(xs['funding_decomposition'][XS[1]]['total'], 'dpct')}. The 36 books range from "
                     f"{show(xs['comparison']['funding_min_pit'], 'dpct')} to {show(xs['comparison']['funding_max_pit'], 'dpct')}. "
                     f"Both legs earn: longs {show(a['long']['net'], 'dpct')} and {show(b['long']['net'], 'dpct')}, shorts "
                     f"{show(a['short']['net'], 'dpct')} and {show(b['short']['net'], 'dpct')}. Settlements at -0.10% or lower, "
                     f"{show(tails[0]['share_of_settlements'], 'pct1')} of the total, supply {show(tails[0]['net'], 'dpct')} and "
                     f"{show(tails[1]['net'], 'dpct')} of it."),
        dict(topic="Fee audit", brief="Check `binance_api` against `public_default` rates.",
             finding=f"{sum(mu['fees']['rate_levels'].symbols[mu['fees']['rate_levels'].source.eq('binance_api')])} of "
                     f"{mu['fees']['symbols']} contracts carry an API rate and the rest a default. Both are 0.05% taker, so results do "
                     f"not depend on the split. API contracts carry {show(share, 'pct1')} of traded notional. The rates are current, "
                     f"not historical."),
        dict(topic="Failed refresh", brief="A failed 24 December refresh.",
             finding=f"The refresh through the {str(ops.get('refresh', {}).get('required_candle'))[:10]} candle is marked "
                     f"{ops.get('refresh', {}).get('status')}. The dashboard publish at "
                     f"{str(ops.get('publish', {}).get('updated_at'))[:16]} UTC is marked {ops.get('publish', {}).get('stage')}. "
                     f"{len(absent)} December days have no export bundle, 23 and 24 December among them."
                     if {"2026-12-23", "2026-12-24"} <= set(absent) else "See the live status table."),
        dict(topic="Book count", brief="Ten multi-sleeve books plus BTC.",
             finding="The files hold nine strategy books and the BTC benchmark, ten rows in all."),
        dict(topic="Static inputs", brief="Frozen studies.",
             finding=f"The live refresh has since appended to {len(out['lineage']['changed'])} static input files, so their hashes no "
                     "longer match the manifests. Prices through the cutoff are unchanged. Every point-in-time input still matches."),
        dict(topic="Live model's Sharpe ratios", brief="Not mentioned.",
             finding=f"The live manifest shows {ops.get('runtime', {}).get('validation_net_sharpe') or 0:.2f} and "
                     f"{ops.get('runtime', {}).get('holdout_net_sharpe') or 0:.2f}. Both come from the static universe. The closest "
                     f"point-in-time books (`xsm_ic20_all5`, dollar-neutral) reach " + " to ".join(
                         f"{f(xs['summary'][xs['summary'].universe.eq(PIT) & xs['summary'].strategy.str.startswith('xsm_ic20_all5__dollar')].net_sharpe):.2f}"
                         for f in (min, max)) + ".")]
    return [dict(item=i, value=v, json=p) for i, v, p in headline], corrections


def dump(x, depth=0):
    """Indented JSON that keeps a flat record on one line, so a text search returns the whole row."""
    if not any(isinstance(v, (dict, list)) and v for v in (x.values() if isinstance(x, dict) else x if isinstance(x, list) else ())):
        return json.dumps(x, ensure_ascii=False, allow_nan=False)
    inner, outer = "\n" + " " * (depth + 1), "\n" + " " * depth
    if isinstance(x, dict):
        rows, (left, right) = [f"{json.dumps(k, ensure_ascii=False)}: {dump(v, depth + 1)}" for k, v in x.items()], "{}"
    else:
        rows, (left, right) = [dump(v, depth + 1) for v in x], "[]"
    return left + inner + ("," + inner).join(rows) + outer + right


def write(out, doc):
    headline, corrections = front_matter(out)
    out = dict(meta=dict(
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        script=HERE.relative_to(REPO).as_posix(), window=[START, END], realized_days=1815,
        python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
        conventions=dict(
            window="2022-01-01 to 2026-12-20, 1,815 realized days, unless a table says otherwise.",
            universes="PIT is the point-in-time universe with a $10M volume floor. Static is today's top 100 by fully diluted "
                      "value, less XAUT, applied to all of history.",
            timing="A signal at one close trades at the next open. Returns run open to open.",
            costs="Taker fee of 0.05% plus 5 bps slippage per side unless stated.",
            sharpe="365 x mean daily net return / (sqrt(365) x sample standard deviation), no risk-free rate.",
            funding="Actual settlements. Positive means the book received funding. Totals are sums of daily returns.",
            turnover="Sum of absolute trades a year as a multiple of equity.",
            deflated_sharpe="DSR, the probability that the true Sharpe is above what the best of that many worthless trials would "
                            "show. Trials: 9 multi-sleeve, 36 XS, 82 TS/BO, 72 pairs.",
            bootstrap=f"Paired stationary bootstrap, {DRAWS:,} draws, {BLOCK}-day mean block, 95% interval.",
            undefined="n/a in the tables and null in the JSON, such as the alpha of BTC against itself."),
        regimes=REGIMES), headline=headline, discrepancies_vs_brief=corrections, **out)
    for path in dict.fromkeys(doc.paths):
        node = out
        for part in path.split("."):
            node = node[part]
    out["verification_checks"] = CHECKS

    out = clean(out)
    text = dump(out)

    def refuse(token):
        raise ValueError(f"non-finite token {token}")

    assert json.loads(text, parse_constant=refuse) == out, "the JSON file does not read back as written"

    front = Doc()
    front.lines = ["# Crypto momentum research: verified reference tables", "",
                   f"Generated by `{out['meta']['script']}` from the frozen studies in `data_store/crypto_momentum_research`. "
                   f"Every table has a matching entry in `verified_metrics.json`. {len(CHECKS)} cross-checks ran and "
                   f"{sum(c['passed'] for c in CHECKS)} passed.", "", "## How to read these tables", ""]
    front.bullets([f"**{k.replace('_', ' ').capitalize().replace('sharpe', 'Sharpe')}.** {v}" for k, v in out["meta"]["conventions"].items()])
    front.lines += ["## Headline figures", "", "| Item | Value | JSON |", "|---|---|---|",
                    *(f"| {r['item']} | {r['value']} | `{r['json']}` |" for r in headline), "",
                    "## Where the evidence differs from the brief", "", "| Topic | Brief | Finding |", "|---|---|---|",
                    *(f"| {r['topic']} | {r['brief']} | {r['finding']} |" for r in corrections), "", "## Contents", ""]
    body = "\n".join([*front.lines, *doc.contents, "", *doc.lines]).rstrip() + "\n"
    for name, content in (("JSON", text), ("Markdown", body)):
        assert not re.search(r"\b(?:NaN|nan|Infinity|inf)\b", content), f"{name} holds a non-finite token"
        assert not re.search(r"[A-Za-z]:[\\/]{1,2}Users", content), f"{name} holds a local path"
    DATA.mkdir(parents=True, exist_ok=True)
    for name, content in (("verified_metrics.json", text + "\n"), ("report_tables.md", body)):
        part = DATA / f"{name}.part"
        part.write_text(content, encoding="utf-8", newline="\n")
        part.replace(DATA / name)
    return out


def main():
    doc, out = Doc(), {}
    log("loading the point-in-time market")
    m = Market(PIT, pairs=True)
    log("1 universe")
    out["universe"] = universe(doc)
    log("2 research progression")
    out["progression"], daily = progression(doc)
    log("3 cross-sectional sleeve")
    out["cross_sectional"] = cross_sectional(doc, m)
    log("4 time-series and breakout sleeve")
    out["time_series"] = time_series(doc, m, daily)
    log("5 pairs sleeve")
    out["pairs"] = pairs(doc, m, daily)
    log("6 multi-sleeve integration")
    out["multi_sleeve"] = multi_sleeve(doc, m, daily)
    log("7 breakout cost filter")
    out["cost_filter"] = cost_filter(doc, m, daily)
    log("8 individual tickers")
    out["tickers"] = tickers(doc, m, daily)
    log("9 live status and file lineage")
    out["operations"] = operations(doc)
    out["lineage"] = lineage()
    changed = out["lineage"]["changed"]
    doc.chapter("Verification log", f"{len(out['lineage']['files'])} recorded file hashes were compared with the files on disk. "
                "Files that differ, all appended to by the live refresh: " + (", ".join(f"`{x}`" for x in changed) or "none") + ".")
    doc.table("Cross-checks", CHECKS, [("check", "Check", "text"), ("largest_gap", "Largest gap", "sci"),
                                      ("tolerance", "Tolerance", "sci"), ("passed", "Passed", "text")])
    saved = write(out, doc)

    failed = [c["check"] for c in CHECKS if not c["passed"]]
    print("\nVERIFICATION")
    print(f"  {'Checks passed':<76}{len(CHECKS) - len(failed)} of {len(CHECKS)}")
    print(f"  {'JSON':<76}valid, reads back as written, no NaN or Infinity")
    for r in saved["headline"]:
        print(f"  {r['item']:<76}{r['value']}")
    for name in ("verified_metrics.json", "report_tables.md"):
        path = DATA / name
        print(f"  wrote {path.relative_to(REPO).as_posix()} ({path.stat().st_size / 1e6:.2f} MB)")
    log("done")
    if failed:
        sys.exit("FAILED CHECKS: " + "; ".join(failed))


if __name__ == "__main__":
    main()
