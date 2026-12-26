"""Per-ticker signals, positions, P&L and Sharpe ratios for the point-in-time runs.

Run without arguments to rebuild. Pass tickers (PAXG BTC) to print their saved results.

trade_date is the UTC open where a row trades. Its signal uses closes through the prior day.
Rows exist only while a ticker is in the point-in-time universe, so PAXG starts 2025-07-01.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from momo_bot.research.config import CARVER_BREAKOUT_HORIZONS, EWMAC_RULES
from momo_bot.research.study_metrics import deflated_sharpe
from scripts.execute_multi_sleeve_v2 import TS, XS
from scripts.execute_walkforward_v2 import MID
from scripts.phase5 import (BUFFER, MULTI_DIR, PIT, ROOT, TS_DIR, XS_DIR, Market, average, digest, full, signals)

OUT = ROOT / "ticker_analytics_v3"
START = "2022-01-01"
RULES = [f"ewmac_{a}_{b}" for a, b in EWMAC_RULES], [f"breakout_{h}" for h in CARVER_BREAKOUT_HORIZONS]
WEIGHTS = {folder: ROOT / folder / (PIT + "_weights.npz") for folder in (XS_DIR, TS_DIR)}
WEIGHTS[MULTI_DIR] = ROOT / MULTI_DIR / "weights.npz"
BOOKS = {
    "xs_ewmac": (XS_DIR, XS[0]), "xs_breakout": (XS_DIR, XS[1]),
    "ts_ewmac": (TS_DIR, TS[0]), "ts_breakout": (TS_DIR, TS[1]),
    "ts_ewmac_mid": (TS_DIR, MID["ts"]), "ts_breakout_mid": (TS_DIR, MID["bo"]),
    "three_sleeve": (MULTI_DIR, "three_sleeve_xs_ts_sym_pairs"),
}
STANDALONE = ("ts_ewmac", "ts_ewmac_mid", "ts_breakout", "ts_breakout_mid")
PNL = ["gross_return", "funding_return", "fees", "slippage", "net_return", "turnover"]


def signal_panels(m):
    """Signals dated by the open where they trade, including the open after the last close."""
    days = m.index.append(m.index[-1:] + pd.Timedelta(days=1))
    assert days[-1].month == days[-2].month, "The next open needs a new monthly membership"
    eligible = (m.members & m.o.notna()).reindex(days, fill_value=False)
    eligible.iloc[-1] = m.members.iloc[-1] & m.c.iloc[-1].notna()

    def at_open(x):
        return pd.DataFrame(x, m.index, m.names).reindex(days).shift()

    vol = at_open(m.returns.rolling(60, min_periods=60).std() * np.sqrt(365))
    eligible &= vol.gt(0)
    ewmac, breakout = (signals(m, 60, family, "ts")[BUFFER] for family in ("ts", "bo"))
    x = {
        "ts_ewmac": average(ewmac), "ts_ewmac_mid": average(ewmac[:, :, 1:3]),
        "ts_breakout": average(breakout), "ts_breakout_mid": average(breakout[:, :, :3]),
        "xs_ewmac": average(ewmac[:, :, 1:]), "xs_breakout": average(signals(m, 60, "bo", "xs")[BUFFER]),
        **{name: ewmac[:, :, j] for j, name in enumerate(RULES[0])},
        **{name: breakout[:, :, j] for j, name in enumerate(RULES[1])},
    }
    x = {name: at_open(value).where(eligible) for name, value in x.items()}
    for name in ("xs_ewmac", "xs_breakout"):
        x[name + "_percentile"] = x.pop(name).rank(axis=1, pct=True)
    return {**x, "volatility_60d": vol.where(eligible)}


def standalone(m, forecast, vol):
    """Net return of each ticker as its own 15% volatility book, with the study's buffer, fills and costs."""
    def dense(x):
        out = np.zeros((len(m.index), len(m.names)+1))
        out[m.rows, m.ids] = x
        return out[:, :-1]

    size = .15 / vol.to_numpy()[:-1]
    target = (forecast.to_numpy()[:-1] / 10 * size).clip(-2, 2)
    valid = np.isfinite(target)
    ret, terminal, fee, same, mid = map(dense, (m.r, m.terminal, m.fees, m.same, m.mid))
    held, prior = np.zeros_like(target), np.zeros_like(target)
    for t in range(1, len(target)):
        growth = 1 + held[t-1] * ret[t-1]
        assert growth.min() > 0
        prior[t] = held[t-1] * (1 + ret[t-1]) * (1 - terminal[t-1]) / growth
        held[t] = np.where(valid[t], np.clip(prior[t], target[t] - .25*size[t], target[t] + .25*size[t]), 0)
    trades = abs(held - prior) + abs(held) * (1 + ret) * terminal
    carried = np.vstack([np.zeros_like(held[:1]), held[:-1] * (1 - terminal[:-1])])
    net = held * ret - trades * (fee + .0005) + held * same + carried * mid
    net[~valid] = np.nan
    net[-1] = np.nan
    return pd.DataFrame(net, m.index, m.names)


def book_rows(m, book, w):
    """One row per ticker and day. The rows add up to the book's saved daily result."""
    parts, daily = m.attribute(w), m.account(w)
    for field in PNL:
        np.testing.assert_allclose(parts[field].sum(1), daily[field], atol=1e-12, err_msg=field)
    t, slot = np.nonzero((w != 0) | (parts["turnover"] != 0) | (parts["funding_return"] != 0))
    rows = pd.DataFrame(dict(book=book, trade_date=m.index[t], symbol=np.asarray(m.names)[m.ids[t, slot]],
                             weight=w[t, slot], **{field: parts[field][t, slot] for field in PNL}))
    return rows[rows.trade_date >= START]


def sharpe(net):
    """Annualized Sharpe with its standard error. A few hundred days leaves an error near 1."""
    net = net.dropna()
    if len(net) < 30 or not net.std():
        return dict(days=len(net), net_sharpe=np.nan, sharpe_se=np.nan)
    return dict(days=len(net), net_sharpe=net.mean() / net.std() * np.sqrt(365),
                sharpe_se=deflated_sharpe(net, 1)["sharpe_se"])


def contributions(rows):
    out = []
    for (book, symbol), d in rows[rows.trade_date <= "2026-12-20"].groupby(["book", "symbol"], sort=False):
        out.append(dict(book=book, symbol=symbol, first_day=d.trade_date.min(), last_day=d.trade_date.max(),
                        **sharpe(d.net_return), net_contribution=d.net_return.sum(),
                        gross_contribution=d.gross_return.sum(), funding=d.funding_return.sum(),
                        costs=d.fees.sum() + d.slippage.sum(), mean_abs_weight=d.weight.abs().mean(),
                        max_abs_weight=d.weight.abs().max()))
    return pd.DataFrame(out)


def persistence(net, split="2024-07-01", days=180):
    """Does a ticker's Sharpe in the first half of the study rank its Sharpe in the second half?"""
    halves = net.loc[:split].iloc[:-1], net.loc[split:]
    keep = np.logical_and(*(half.count() >= days for half in halves))
    a, b = (half.loc[:, keep].mean() / half.loc[:, keep].std() for half in halves)
    rho, p = spearmanr(a, b)
    return dict(split=split, min_days_each_half=days, tickers=int(keep.sum()), rank_correlation=float(rho),
                p_value=float(p))


def build():
    OUT.mkdir(exist_ok=True)
    m = Market(PIT, pairs=True)
    panels = signal_panels(m)
    long = pd.concat({name: x.stack() for name, x in panels.items()}, axis=1).rename_axis(["trade_date", "symbol"])
    long = long.loc[START:].reset_index()
    long.to_parquet(OUT / "daily_ticker_signals.parquet", index=False, compression="zstd")

    solo, checks = [], {}
    for name in STANDALONE:
        net = full(standalone(m, panels[name], panels["volatility_60d"]))
        table = pd.DataFrame({s: sharpe(net[s]) for s in net if net[s].notna().any()}).T
        solo.append(table.assign(signal=name).rename_axis("symbol").reset_index())
        long_enough = table[table.days >= 365]
        checks[name] = dict(persistence(net), tickers_with_a_year=len(long_enough),
                            share_above_two_standard_errors=float(
                                long_enough.net_sharpe.gt(2 * long_enough.sharpe_se).mean()),
                            median_sharpe=float(long_enough.net_sharpe.median()))
    solo = pd.concat(solo).astype(dict(days=int))
    solo.to_csv(OUT / "ticker_standalone_sharpes.csv", index=False)

    rows = pd.concat([book_rows(m, book, m.load(WEIGHTS[folder], key)) for book, (folder, key) in BOOKS.items()])
    rows.to_parquet(OUT / "daily_ticker_pnl.parquet", index=False, compression="zstd")
    contributions(rows).to_csv(OUT / "ticker_contributions.csv", index=False)

    latest = long[long.trade_date == long.trade_date.max()].set_index("symbol")
    held = rows[rows.trade_date.eq(m.index[-1]) & rows.book.eq("three_sleeve")].set_index("symbol").weight
    latest.insert(1, "three_sleeve_weight", held.reindex(latest.index).fillna(0))
    wide = solo.pivot(index="symbol", columns="signal", values="net_sharpe").add_suffix("_sharpe")
    latest = latest.join(wide).join(solo[solo.signal == "ts_ewmac"].set_index("symbol").days.rename("sharpe_days"))
    latest.sort_values("ts_ewmac", ascending=False).to_csv(OUT / "latest_ticker_signals.csv")
    (OUT / "manifest.json").write_text(json.dumps(dict(
        signal_close=str(m.index[-1].date()), trades_at_open=str(latest.trade_date.iloc[0].date()),
        books={k: v[1] for k, v in BOOKS.items()}, sharpe_window=[START, "2026-12-20"],
        input_hashes={**m.hashes, **{str(p.relative_to(ROOT)): digest(p) for p in WEIGHTS.values()}},
        standalone="15% volatility target per ticker, 2x cap, 25% buffer, taker fees, 5 bps slippage and funding",
        contribution="Ticker P&L inside the book on the book's equity. Rows add up to the saved daily result",
        ticker_sharpe_reliability=checks), indent=2), encoding="utf8")
    print(json.dumps(checks, indent=2))


def show(tickers):
    names = [t.upper().removesuffix("USDT") + "USDT" for t in tickers]
    for file, keys in (("latest_ticker_signals.csv", ["symbol"]), ("ticker_standalone_sharpes.csv", ["symbol", "signal"]),
                       ("ticker_contributions.csv", ["symbol", "book"])):
        d = pd.read_csv(OUT / file)
        d = d[d.symbol.isin(names)].set_index(keys).sort_index()
        print("\n" + file)
        print((d.T if keys == ["symbol"] else d).round(3).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tickers", nargs="*", help="Print saved results for these tickers")
    args = parser.parse_args()
    show(args.tickers) if args.tickers else build()
