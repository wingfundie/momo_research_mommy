"""Gold membership and per-ticker results, run through the study's own file loader."""
import json

import numpy as np
import pandas as pd
import pytest

from momo_bot.research.universe import build_pit_liquidity_universe
from scripts import build_ticker_analytics_v2 as analytics, phase5
from scripts.execute_cross_sectional_v2 import families

LISTED, LAST_DAY = pd.Timestamp("2020-07-10"), pd.Timestamp("2021-06-15")


@pytest.fixture
def load(tmp_path, monkeypatch, market):
    """Build a Market on synthetic files. PAXG lists late, SOL delists and funding settles twice a day."""
    monkeypatch.setattr(phase5, "ROOT", tmp_path / "research")
    close, opens, volume, events = market
    days = pd.date_range("2019-09-08", periods=len(close))
    monkeypatch.setattr(phase5, "CUTOFF", str(days[-1].date()))
    events["funding_time"] -= close.index[0] - days[0]
    midnight = events.assign(funding_time=events.funding_time - pd.Timedelta(hours=8), funding_rate=.0004)
    events = pd.concat([events, midnight]).replace({"symbol": {"HYPEUSDT": "PAXGUSDT"}})
    events["mark_price_source"] = "test"
    panels = [x.set_axis(days).rename(columns={"HYPEUSDT": "PAXGUSDT"}) for x in (close, opens, volume)]
    for x in panels:
        x.loc[x.index < LISTED, "PAXGUSDT"] = np.nan
        x.loc[x.index > LAST_DAY, "SOLUSDT"] = np.nan

    def build(universe=phase5.PIT, changed_from=None):
        close, opens, volume = (x.copy() for x in panels)
        rates = events.copy()
        if changed_from is not None:
            # At this open only earlier closes, this open and settlements up to midnight are known.
            close.loc[changed_from:] *= 1.7
            opens.loc[opens.index > changed_from] *= .6
            rates.loc[rates.funding_time > changed_from, "funding_rate"] = -.03
        members = build_pit_liquidity_universe(close, volume) & close.notna()
        fees = pd.DataFrame(dict(symbol=close.columns, maker=.0002, taker=.0005))
        for folder, prefix in (("inputs_pit_v2", "pit"), ("inputs", "portfolio")):
            path = phase5.ROOT / folder
            path.mkdir(parents=True, exist_ok=True)
            opens.to_parquet(path / f"{prefix}_open_prices.parquet")
            name = "pit_" if prefix == "pit" else ""
            rates.to_parquet(path / f"{name}funding_events.parquet")
            fees.to_csv(path / f"{name}commission_rates.csv", index=False)
        pit = phase5.ROOT / "inputs_pit_v2"
        close.to_parquet(pit / "pit_close_prices.parquet")
        close.to_pickle(phase5.ROOT.parent / "crypto_research_prices_1d.pkl")
        members.to_parquet(pit / "pit_universe_10m.parquet")
        (pit / "pit_manifest.json").write_text(json.dumps(dict(
            static_members=list(close.columns), membership=dict(excluded_bases=["XAUT"]))))
        return phase5.Market(universe)
    return build


def random_book(m):
    return np.where(m.live, np.random.default_rng(7).normal(0, .1, m.ids.shape), 0)


@pytest.mark.parametrize("universe", [phase5.PIT, phase5.STATIC])
def test_gold_waits_for_ninety_of_its_own_closes(load, universe):
    m = load(universe)
    gold = m.members.PAXGUSDT
    first = gold.idxmax()
    # Listed 10 July, so 1 October has 83 closes and 1 November has 114.
    assert first == pd.Timestamp("2020-11-01") and gold.loc[first:].all()
    assert not m.live[(m.ids == m.names.index("PAXGUSDT")) & (m.index < first)[:, None]].any()
    assert m.members.BTCUSDT.loc[:first].any()


def test_ticker_rows_add_up_to_the_book(load, monkeypatch):
    monkeypatch.setattr(analytics, "START", "2019-09-08")
    m = load()
    w = random_book(m)
    daily = m.account(w)
    rows = analytics.book_rows(m, "test", w)
    total = rows.groupby("trade_date")[analytics.PNL].sum().reindex(m.index, fill_value=0)
    assert daily.terminal_turnover.loc[LAST_DAY] > 0 and daily.funding_return.abs().sum() > 0
    np.testing.assert_allclose(total.iloc[:-1], daily[analytics.PNL].iloc[:-1], atol=1e-14)
    gold = rows[rows.symbol == "PAXGUSDT"].set_index("trade_date")
    assert gold.index.min() == pd.Timestamp("2020-11-01")
    forward = m.o.PAXGUSDT.shift(-1) / m.o.PAXGUSDT - 1
    np.testing.assert_allclose(gold.gross_return.iloc[:-1], (gold.weight * forward).dropna(), atol=1e-14)


def test_saved_book_loads_by_symbol(load, tmp_path):
    m = load()
    w, n = random_book(m), len(m.names)
    path = tmp_path / "weights.npz"
    ids = np.where(m.ids == n, n+1, n-1-m.ids)
    saved = dict(dates=m.index.to_numpy(), symbols=[*m.names[::-1], "OLDUSDT"])
    np.savez(path, ids=ids, book=w, **saved)
    np.testing.assert_array_equal(m.load(path, "book"), w)
    row, slot = np.argwhere(m.ids == n)[0]
    ids[row, slot], w[row, slot] = n, .1
    np.savez(path, ids=ids, book=w, **saved)
    with pytest.raises(AssertionError, match="outside this market"):
        m.load(path, "book")


def test_ticker_signals_and_sharpe_inputs_ignore_the_future(load):
    day = pd.Timestamp("2021-08-10")

    def results(m):
        panels = analytics.signal_panels(m)
        net = {k: analytics.standalone(m, panels[k], panels["volatility_60d"]) for k in analytics.STANDALONE}
        return panels, net

    (signals, net), (other_signals, other_net) = results(load()), results(load(changed_from=day))
    for name in (*analytics.STANDALONE, "xs_ewmac_percentile", "xs_breakout_percentile", "volatility_60d"):
        assert signals[name].loc[day].notna().any(), name
    for name, panel in signals.items():
        pd.testing.assert_frame_equal(panel.loc[:day], other_signals[name].loc[:day], check_exact=True)
    assert not signals["ts_ewmac"].loc[day:].equals(other_signals["ts_ewmac"].loc[day:])
    # A row's P&L runs to the next open, so the last known one starts the day before.
    known = slice(None, day - pd.Timedelta(days=1))
    for name, panel in net.items():
        assert panel.loc[known].abs().sum().gt(0).all(), name
        pd.testing.assert_frame_equal(panel.loc[known], other_net[name].loc[known], check_exact=True)


def test_breakout_cost_filter_uses_each_books_own_turnover(load, monkeypatch):
    m = load()
    never, always = (1e9,) * 5, (0,) * 5
    ts = dict(zip(phase5.CONTROLS, (never, always, (0, 1e9, 0, 0, 0))))
    xs = dict(zip(phase5.CONTROLS, (always, never, always)))
    monkeypatch.setattr(phase5, "BREAKOUT_TURNOVER", dict(ts=ts, xs=xs))
    raw = phase5.breakouts(m)
    x = phase5.signals(m, 60, "bo", "ts")
    # Every rule waits for the first quarterly cost check. After that only the turnover decides.
    late = m.index >= "2021-01-01"
    assert np.isfinite(raw[late]).any(axis=(0, 1)).all()
    assert np.isnan(x["daily_unbuffered"]).all()
    np.testing.assert_array_equal(x["target_ema_5d"][late], raw[late])
    np.testing.assert_array_equal(x[phase5.BUFFER][late][:, :, [0, 2, 3, 4]], raw[late][:, :, [0, 2, 3, 4]])
    assert np.isnan(x[phase5.BUFFER][:, :, 1]).all()

    books = dict(families(m))
    for name in ("xsb_carver5", "xsb_mid3"):
        assert [np.isfinite(books[name][c]).any() for c in phase5.CONTROLS] == [True, False, True]
    for name in ("xsm_equal_all5", "xsm_no28_equal4", "xsm_slow3", "xsm_ic20_all5"):
        assert all(v is books[name][phase5.BUFFER] for v in books[name].values())
