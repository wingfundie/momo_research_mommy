"""Checks made for the report that the saved studies do not contain.

    python reports/crypto_momentum_comprehensive_report/scripts/extra_checks.py      (from the project root)

1. Late fills. The saved v3 targets shift one day, skipping missing opens and retaining exits, with the same
   fees, slippage and funding. The studies fill at the open that follows the signal's close, which on a 24-hour
   market is the same moment.
2. The path of the saved v3 daily returns: drawdown lengths, months, rolling Sharpe.
3. One pair left out. The pairs study is rebuilt from its own inputs without each pair in turn, then rescaled and
   blended exactly as the saved book was. All five pairs together must reproduce the saved weights first. Beside
   that, each pair's trades are deleted from the saved sleeve with nothing else resized, and the days on which the
   rebuild enlarged the other pairs most are compared at both sizes.
4. Where the profit came from: by pair under both sizing rules and in each rebuild, and by sleeve for the main coins.
5. Small orders. How many of the book's daily orders fall below Binance's minimum order value at a given account
   size, and what the book earns if those orders wait until the gap is large enough.
6. The static list. What it added to the average Sharpe of the 36 ranking books, with an interval.
7. The typical coin. Median Sharpe of each coin's own trend and breakout book, by year and before costs and funding.

Reads the frozen studies, writes data/extra_checks.json and changes nothing else.
"""
import json
import sys
from copy import copy
from pathlib import Path

import numpy as np
import pandas as pd

REPORT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPORT.parents[1]))
from momo_bot.research.pairs import DEFAULT_BTC_PAIRS, simulate_pairs_portfolio
from scripts.build_ticker_analytics_v2 import signal_panels, standalone
from scripts.compare_runs import BLOCK, DRAWS, annual_sharpe, bootstrap_index
from scripts.execute_multi_sleeve_v2 import BOOKS as SLEEVES, PAIRS, XS, combine, load
from scripts.execute_pairs_momentum_study import RISK, _inputs
from scripts.phase5 import CUTOFF, MULTI_DIR, PAIRS_DIR, PIT, ROOT, STATIC, TS_DIR, XS_DIR, Market, dot, full, lag, metrics

THREE, TWO = "three_sleeve_xs_ts_sym_pairs", "two_sleeve_xs_ts_sym"
BOOKS = [THREE, TWO, "xs_only", "ts_sym_only", "pairs_only"]
SHOWN = ("net_sharpe", "sharpe_se", "cagr", "max_drawdown", "annual_volatility", "annual_turnover")
COINS = ["ZECUSDT", "BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "HYPEUSDT", "PAXGUSDT"]
ACCOUNTS = [1_000, 2_500, 5_000, 10_000, 25_000, 50_000, 100_000]
RULES = ROOT / "inputs_pit_v2/_cache/info_2026-12-21.json"  # Binance's contract rules on the last day of the study


def shown(daily):
    result = metrics(daily, 9)
    return {k: result[k] for k in SHOWN}


def sharpe(m, book):
    return annual_sharpe(full(m.account(book)).net_return.to_numpy())


def change(new, old, draws):
    """Difference in Sharpe and its paired 95% interval."""
    a, b = old.net_return.to_numpy(), new.net_return.to_numpy()
    low, high = np.percentile(annual_sharpe(b[draws]) - annual_sharpe(a[draws]), [2.5, 97.5])
    return dict(sharpe_change=annual_sharpe(b) - annual_sharpe(a), ci_low=low, ci_high=high)


def late_fills(m, books, saved, draws):
    """Keep each symbol through its delayed exit, beyond the compact membership window."""
    available = m.o.notna().to_numpy()
    terminal = available & m.o.shift(-1).isna().to_numpy() & m.c.notna().to_numpy()
    terminal[-1] = False
    ret = m.forward.fillna(0).to_numpy()
    fees = m.commission.taker.to_numpy()
    same, midnight = (panel[m.names].to_numpy() for panel in (m.same_full, m.mid_full))

    def account(target):
        # No new fill at a missing open. A terminal bar liquidates at its close.
        w = np.where(available, target, 0.)
        for t in range(1, len(w)):
            # A gap without a terminal close must carry the prior position until an open.
            gap = ~available[t] & ~terminal[t-1] & (w[t-1] != 0)
            if gap.any():
                w[t, gap] = w[t-1, gap] * (1 + ret[t-1, gap]) / (1 + w[t-1] @ ret[t-1])
        gross = dot(w, ret)
        carried = w * ~terminal
        drift = lag(carried * (1 + ret)) / (1 + lag(gross))[:, None]
        np.testing.assert_allclose(w[~available], drift[~available], rtol=0, atol=1e-12)
        exits = abs(w) * (1 + ret) * terminal
        trades = abs(w - drift) + exits
        turnover = trades.sum(1)
        paid = trades @ fees
        funding = dot(w, same) + dot(lag(carried), midnight)
        gross[-1] = np.nan
        return full(pd.DataFrame(dict(gross_return=gross, funding_return=funding, fees=paid,
                                      turnover=turnover, terminal_turnover=exits.sum(1),
                                      net_return=gross - paid - turnover * .0005 + funding,
                                      net_exposure=w.sum(1), btc_return=m.btc), index=m.index))

    baseline, out = {}, {}
    assert set(books) == set(BOOKS)
    for name, w in books.items():
        baseline[name] = account(by_coin(m, w).to_numpy())
        np.testing.assert_allclose(baseline[name].net_return, saved[name], rtol=0, atol=1e-12, err_msg=name)
    print("Dense accounting matched all five saved books at atol=1e-12.")
    window = m.index.isin(saved.index)
    for name, w in books.items():
        delayed = lag(by_coin(m, w).to_numpy())
        on_time, late = baseline[name], account(delayed)
        a, b = metrics(on_time, 9), metrics(late, 9)
        row = {k: dict(on_time=a[k], one_day_late=b[k]) for k in ("net_sharpe", "cagr", "max_drawdown", "annual_turnover")}
        out[name] = dict(**row, **change(late, on_time, draws),
                         missing_open_targets=int(np.count_nonzero(delayed[~available & window[:, None]])))
    return out


def path(net):
    start = pd.Series([1.0], [net.index[0] - pd.Timedelta(days=1)])
    equity = pd.concat([start, (1 + net).cumprod()])
    drawdown = equity / equity.cummax() - 1
    spells = [g for _, g in drawdown.groupby((drawdown == 0).cumsum()) if g.min() < 0]
    deepest, longest = min(spells, key=lambda g: g.min()), max(spells, key=len)

    def spell(g):
        recovered = g.index[-1] + pd.Timedelta(days=1)
        closed = recovered <= net.index[-1]
        return dict(peak=str(g.index[0].date()), trough=str(g.idxmin().date()), depth=g.min(),
                    recovered=str(recovered.date()) if closed else None,
                    days_from_peak=(recovered - g.index[0]).days if closed else (net.index[-1] - g.index[0]).days)

    months = (1 + net).resample("ME").prod() - 1
    rolling = (net.rolling(365).mean() / net.rolling(365).std() * np.sqrt(365)).dropna()
    below = equity[equity < 1]
    return dict(deepest=spell(deepest), longest=spell(longest), final_value=equity.iloc[-1],
                last_day_below_start=str(below.index[-1].date()) if len(below) else None,
                months=len(months), months_positive=int((months > 0).sum()), median_month=months.median(),
                best_month=[str(months.idxmax().date())[:7], months.max()],
                worst_month=[str(months.idxmin().date())[:7], months.min()],
                rolling_365d_sharpe=[rolling.min(), rolling.max()])


def pair_study(m):
    """The saved pairs study as a function of its pairs. The live refresh keeps extending the price file, so it is cut here."""
    manifest = json.loads((ROOT / PAIRS_DIR / "study_manifest.json").read_text(encoding="utf-8"))
    close, opens, events, commissions = _inputs({k: Path(v["path"]) for k, v in manifest["inputs"].items()})
    close, opens = close.loc[:CUTOFF], opens.loc[:CUTOFF]
    events = events[events.funding_time.dt.normalize().isin(close.index)]

    def build(pairs):
        legs = simulate_pairs_portfolio(close, opens, events, pairs=pairs, family="divergent_blend", buffer_width=.25,
                                        commissions=commissions, **RISK).leg_weights
        assert legs.index.tz_localize(None).equals(m.index)
        return m.pack(legs.reindex(columns=m.names, fill_value=0))
    return build


def pairs_detail(m, book):
    """Profit and average size by pair, and the worst day, for one version of the pairs book."""
    def size(pair):
        return full(pd.Series(abs(book * (m.ids == m.names.index(pair.base))).sum(1), m.index)).mean()

    net = full(m.account(book)).net_return
    return dict(profit=pair_profit(m, book), average_size={p.name: size(p) for p in DEFAULT_BTC_PAIRS},
                worst_day=[str(net.idxmin().date()), net.min()])


def one_pair(m, book, pair):
    """The two legs of one pair inside a pairs book. Each pair is dollar-neutral, so its Bitcoin leg offsets the coin."""
    coin = np.where(m.ids == m.names.index(pair.base), book, 0.)
    return coin - (m.ids == m.names.index("BTCUSDT")) * coin.sum(1, keepdims=True)


def most_enlarged(m, before, after, normalized):
    """The third of days on which the second book holds the most relative to the first, and the profit of both on them."""
    def size(book):
        return full(pd.Series(abs(np.where(m.ids == m.names.index("BTCUSDT"), 0., book)).sum(1), m.index))

    times = (size(after) / size(before).where(size(before) > 1e-6)).dropna()
    days = times.nlargest(len(times) // 3).index
    return dict(days=len(days), average_enlargement=times[days].mean(),
                profit_rescaled_only=full(m.account(normalized)).net_return[days].sum(),
                profit_before=full(m.account(before)).net_return[days].sum(), profit_after=full(m.account(after)).net_return[days].sum())


def without_each_pair(m, sleeves, books, draws):
    build = pair_study(m)
    np.testing.assert_allclose(build(DEFAULT_BTC_PAIRS), sleeves["Pairs"], rtol=0, atol=1e-14)
    three, two = full(m.account(books[THREE])), full(m.account(books[TWO]))
    out = {}
    for pair in DEFAULT_BTC_PAIRS:
        rest = build([p for p in DEFAULT_BTC_PAIRS if p != pair])
        rescaled, deleted = m.normalize(rest), books["pairs_only"] - one_pair(m, books["pairs_only"], pair)
        normalized = m.normalize(deleted)
        alone = full(m.account(rescaled))
        book = full(combine(m, dict(sleeves, Pairs=rest), SLEEVES[THREE])[1])
        out[pair.name] = dict(pairs_sleeve=shown(alone), three_sleeve=shown(book),
                              three_sleeve_change=change(book, three, draws), against_two_sleeve=change(book, two, draws),
                              original_sharpe=sharpe(m, rest),
                              trades_deleted_sharpe=sharpe(m, deleted), rescaled_only_sharpe=sharpe(m, normalized),
                              most_enlarged=most_enlarged(m, deleted, rescaled, normalized),
                              **pairs_detail(m, rescaled))
    return out


def pair_profit(m, book):
    """Summed net return of each pair, costed alone, on the whole book's equity."""
    gross, out = dot(book, m.r), {}
    for pair in DEFAULT_BTC_PAIRS:
        w = one_pair(m, book, pair)
        trades, _ = m.trades(w, gross)
        net = (dot(w, m.r) + dot(w, m.same) + dot(m.previous(w * ~m.terminal), m.mid)
               - dot(trades, m.fees) - trades.sum(1) * .0005)
        out[pair.name] = full(pd.Series(net, m.index)).sum()
    return out


def by_coin(m, x):
    dense = np.zeros((len(m.index), len(m.names) + 1))
    dense[m.rows, m.ids] = x
    return pd.DataFrame(dense[:, :-1], index=m.index, columns=m.names)


def sleeve_parts(m, sleeves, book):
    """Price and funding by sleeve before trading costs, which netting shares between sleeves, and the last positions."""
    keys = SLEEVES[THREE]
    units = {k: sleeves[k] / np.maximum(m.risk(sleeves[k]), 1e-12)[:, None] for k in keys}
    factor = m.scale(sum(units.values()))
    parts = {k: u * factor for k, u in units.items()}
    np.testing.assert_allclose(sum(parts.values()), book, rtol=0, atol=1e-14)
    earned = {k: full(by_coin(m, w * m.r + w * m.same + m.previous(w * ~m.terminal) * m.mid)).sum() for k, w in parts.items()}
    last = {k: by_coin(m, w).iloc[-1] for k, w in parts.items()}
    return dict(profit_before_costs={c: {k: earned[k][c] for k in keys} for c in COINS},
                profit_before_costs_total={k: earned[k].sum() for k in keys},
                last_positions_date=str(m.index[-1].date()),
                last_positions={c: {k: last[k][c] for k in keys} for c in COINS})


def capped_orders(now, target, minimum, equity):
    """Keep reductions and exempt closes. Scale only the increase in absolute exposure."""
    place = (abs(target - now) * equity >= minimum) | (target == 0)
    row = np.where(place, target, now)
    if abs(row).sum() > 2:
        base = np.copysign(np.minimum(abs(row), abs(now)), row)
        increase = row - base
        room = 2 - abs(base).sum()
        assert room >= -1e-10, "Gross cap infeasible without additional reductions"
        row = base + increase * (room / abs(increase).sum()) if room > 0 else base
        # A scaled increase can fall below the floor. Leave its allocation unused.
        row = np.where((increase != 0) & (abs(row - now) * equity < minimum), now, row)
    return row


def small_orders(m, book, draws):
    rules = json.loads(RULES.read_text(encoding="utf-8"))["symbols"]
    floor = {s["symbol"]: float(f["notional"]) for s in rules for f in s["filters"] if f["filterType"] == "MIN_NOTIONAL"}
    minimum = np.r_[[floor.get(name, 5.) for name in m.names], 0.][m.ids]
    trading = [floor[s["symbol"]] for s in rules if s["quoteAsset"] == "USDT" and s["contractType"] == "PERPETUAL" and s["status"] == "TRADING"]
    window = np.zeros(len(m.index), bool)
    window[m.index.get_indexer(full(m.account(book)).index)] = True
    drift = m.previous(book * (1 + m.r) * ~m.terminal) / (1 + lag(dot(book, m.r)))[:, None]
    order, held = abs(book - drift), abs(book)
    real = (order > 1e-9) & window[:, None]
    closing = real & (held == 0)
    missing = sorted(set(m.names) - set(floor))
    fallback = real & np.isin(m.ids, [m.names.index(s) for s in missing])
    kept = real & (held > 1e-9) & (abs(drift) > 1e-9)
    sizes = held[window][held[window] > 1e-9]
    base, accounts = full(m.account(book)), {}
    for equity in ACCOUNTS:
        small = real & ~closing & (order * equity < minimum)
        invalid = 0
        w, previous = np.zeros_like(book), np.zeros(book.shape[1] + 1)
        for t in range(1, len(book)):
            growth = 1 + w[t-1] @ m.r[t-1]
            previous[:-1] = w[t-1] * (1 + m.r[t-1]) * ~m.terminal[t-1] / growth
            now = previous[m.prev[t]]
            w[t] = capped_orders(now, book[t], minimum[t], equity)
            value = abs(w[t] - now) * equity
            invalid += np.count_nonzero((value > 0) & (value < minimum[t]) & (w[t] != 0))
        assert invalid == 0, (equity, invalid)
        print(f"${equity:,}: {invalid} subminimum non-closing trades after gross cap")
        daily = full(m.account(w))
        accounts[str(equity)] = dict(share_of_orders=small.sum() / real.sum(), share_of_value=order[small].sum() / order[real].sum(),
                                     subminimum_nonclosing_orders=int(invalid), orders_too_small=int(small.sum()),
                                     exempt_closes_below_minimum=int((closing & (order * equity < minimum)).sum()),
                                     **shown(daily), **change(daily, base, draws))
    return dict(rule="account size held constant, orders under the minimum wait until the gap reaches it, closing orders exempt, "
                     "only increases trimmed at gross cap, lot steps ignored", minimum_order_usd={k: v for k, v in floor.items() if k in COINS},
                original_orders=int(real.sum()), exempt_closes=int(closing.sum()),
                fallback_symbols=missing, fallback_orders=int(fallback.sum()), fallback_minimum_usd=5,
                contracts_with_a_5_dollar_minimum=[sum(v == 5 for v in trading), len(trading)],
                positions_a_day=(held[window] > 1e-9).sum(1).mean(), median_position=np.median(sizes),
                share_of_positions_under_half_percent=(sizes < .005).mean(),
                share_of_held_positions_traded_daily=kept[window].sum() / ((held > 1e-9) & (abs(drift) > 1e-9))[window].sum(),
                share_of_value_from_changes_under_a_quarter=order[kept & (order < .25 * held)].sum() / order[real].sum(),
                accounts=accounts)


def static_gap(draws):
    """Average Sharpe the static list added, over all 36 ranking books and over the two the portfolio holds."""
    daily = pd.read_parquet(ROOT / XS_DIR / "daily_state.parquet", columns=["timestamp", "universe", "strategy", "net_return"])
    daily["timestamp"] = pd.to_datetime(daily.timestamp).dt.tz_localize(None)
    daily = full(daily[daily.strategy.str.startswith("xs")].pivot(index="timestamp", columns=["universe", "strategy"], values="net_return"))
    out = {}
    for name, keep in (("all_ranking_books", list(daily[PIT])), ("in_the_portfolio", list(XS))):
        a, b = (daily[universe][keep].to_numpy().T for universe in (PIT, STATIC))
        gaps = [(annual_sharpe(b[:, d]) - annual_sharpe(a[:, d])).mean() for d in draws]
        out[name] = dict(books=len(keep), point_in_time=annual_sharpe(a).mean(), static=annual_sharpe(b).mean(),
                         gap=(annual_sharpe(b) - annual_sharpe(a)).mean(), ci_low=np.percentile(gaps, 2.5), ci_high=np.percentile(gaps, 97.5))
    return out


def typical_coin(m):
    """Medians over coins with a year of data. A calendar year counts the coins with 180 days in it."""
    panels = signal_panels(m)
    free, bare = copy(m), copy(m)
    free.fees = bare.fees = np.full_like(m.fees, -.0005)  # cancels the slippage that standalone() adds
    bare.same, bare.mid = np.zeros_like(m.same), np.zeros_like(m.mid)

    def medians(net, days):
        net = net.loc[:, net.count() >= days]
        return dict(coins=net.shape[1], median=(net.mean() / net.std() * np.sqrt(365)).median())

    out = {}
    for signal in ("ts_ewmac", "ts_breakout"):
        net, before_costs, before_both = (full(standalone(x, panels[signal], panels["volatility_60d"])) for x in (m, free, bare))
        # A zero forecast with zero risk size makes the buffer width zero. This exposes
        # standalone's exit trade and midnight settlement before it masks invalid days.
        forecast = panels[signal]
        exit_day = forecast.isna() & forecast.shift().notna()
        exits = full(standalone(m, forecast.mask(exit_day, 0.), panels["volatility_60d"].mask(exit_day, np.inf)))
        np.testing.assert_allclose(exits.where(net.notna()), net, rtol=0, atol=1e-12)

        def with_exits(group, days):
            # Preserve the eligible-day inclusion threshold, even at year boundaries.
            sample = exits.loc[group.index, group.count() >= days]
            return medians(sample.where(group.notna() | sample.ne(0)), days)

        out[signal] = dict(**medians(net, 365), before_costs=medians(before_costs, 365)["median"],
                           before_costs_and_funding=medians(before_both, 365)["median"],
                           including_exit_days=dict(**with_exits(net, 365),
                                                    by_year={str(y): with_exits(g, 180) for y, g in net.groupby(net.index.year)}),
                           by_year={str(y): medians(g, 180) for y, g in net.groupby(net.index.year)})
    return out


def main():
    daily = pd.read_parquet(ROOT / MULTI_DIR / "daily_state.parquet", columns=["strategy", "timestamp", "net_return"])
    daily["timestamp"] = pd.to_datetime(daily.timestamp).dt.tz_localize(None)
    saved = daily.pivot(index="timestamp", columns="strategy", values="net_return").loc["2022-01-01":"2026-12-20"]
    m = Market(PIT, pairs=True)
    with np.load(ROOT / MULTI_DIR / "weights.npz") as z:
        assert list(z["symbols"]) == m.names and np.array_equal(z["ids"], m.ids)
        books = {name: z[name] for name in BOOKS}
    sleeves = load(m, [ROOT / folder / (PIT + "_weights.npz") for folder in (XS_DIR, TS_DIR)]
                   + [ROOT / PAIRS_DIR / name for name in ("daily_leg_weights.parquet", "daily_portfolio_state.parquet")])
    draws = bootstrap_index(len(saved))

    original = pd.read_csv(ROOT / PAIRS_DIR / "pair_summary.csv").query("spec == @PAIRS[0]").set_index("pair")
    detail = dict(original=pairs_detail(m, sleeves["Pairs"]), rescaled=pairs_detail(m, books["pairs_only"]))
    profit = {version: d["profit"] for version, d in detail.items()}
    np.testing.assert_allclose(list(profit["original"].values()),
                               (original.annual_return * original.days / 365).loc[list(profit["original"])], rtol=0, atol=1e-12)

    result = dict(window=["2022-01-01", "2026-12-20"], days=len(saved),
                  bootstrap=dict(kind="stationary, paired", mean_block_days=BLOCK, draws=DRAWS),
                  late_fills=dict(rule="saved v3 targets delayed one day, missing opens skipped, terminal closes and midnight funding retained",
                                  books=late_fills(m, books, saved, draws)),
                  path={name: path(saved[name]) for name in BOOKS + ["btc_buy_hold"]},
                  pairs=dict(rule="study rebuilt without one pair, then rescaled and blended as before",
                             all_five=dict(pairs_sleeve=shown(full(m.account(books["pairs_only"]))),
                                           three_sleeve=shown(full(m.account(books[THREE]))),
                                           two_sleeve=shown(full(m.account(books[TWO]))),
                                           original_sharpe=sharpe(m, sleeves["Pairs"]),
                                           two_sleeve_change=change(full(m.account(books[TWO])), full(m.account(books[THREE])), draws)),
                             without=without_each_pair(m, sleeves, books, draws), profit=profit,
                             **{key: {version: d[key] for version, d in detail.items()} for key in ("average_size", "worst_day")}),
                  sleeves=sleeve_parts(m, sleeves, books[THREE]),
                  small_orders=small_orders(m, books[THREE], draws), static_gap=static_gap(draws), typical_coin=typical_coin(m))
    target = REPORT / "data/extra_checks.json"
    target.write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")

    for name, r in result["late_fills"]["books"].items():
        s = r["net_sharpe"]
        print(f"{name:32} {s['on_time']:.3f} -> {s['one_day_late']:.3f}  change {r['sharpe_change']:+.3f} "
              f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]  CAGR {r['cagr']['on_time']:.2%} -> {r['cagr']['one_day_late']:.2%}  "
              f"DD {r['max_drawdown']['on_time']:.2%} -> {r['max_drawdown']['one_day_late']:.2%}")
    for name, p in result["path"].items():
        print(name, p["deepest"], "| longest", p["longest"]["days_from_peak"], "days | below $1 until", p["last_day_below_start"],
              "| months", p["months_positive"], "of", p["months"])
    for name, r in result["pairs"]["without"].items():
        a, b, c = r["pairs_sleeve"], r["three_sleeve"], r["three_sleeve_change"]
        print(f"without {name}: pairs {a['net_sharpe']:+.3f}, three-sleeve {b['net_sharpe']:.3f} [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}] "
              f"CAGR {b['cagr']:.2%} DD {b['max_drawdown']:.2%} | profit original {profit['original'][name]:+.2%} rescaled {profit['rescaled'][name]:+.2%}")
    print(json.dumps(result["sleeves"], indent=1, default=float))
    print(json.dumps({k: v for k, v in result["small_orders"].items() if k != "accounts"}, indent=1, default=float))
    print(json.dumps(dict(static_gap=result["static_gap"], typical_coin=result["typical_coin"]), indent=1, default=float))
    for size, r in result["small_orders"]["accounts"].items():
        print(f"${int(size):,}: {r['share_of_orders']:.1%} of orders and {r['share_of_value']:.1%} of value under the minimum, Sharpe {r['net_sharpe']:.3f} "
              f"({r['sharpe_change']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]) CAGR {r['cagr']:.2%} DD {r['max_drawdown']:.2%} turnover {r['annual_turnover']:.1f}")


if __name__ == "__main__":
    main()
