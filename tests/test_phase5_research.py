"""Regression tests for last-bar fills, short gating and causal covariance."""
import numpy as np
import pandas as pd
import pytest

from momo_bot.research.pairs import DEFAULT_BTC_PAIRS, simulate_pairs_portfolio
from momo_bot.research.portfolio import ex_ante_portfolio_vol
from momo_bot.research.study_metrics import deflated_sharpe
from scripts.phase5 import Market, BUFFER


def test_terminal_exit_once_at_close(market):
    close, opens, _, _ = market
    pair = DEFAULT_BTC_PAIRS[:1]
    result = simulate_pairs_portfolio(close, opens, pd.DataFrame(), pair)
    t = np.flatnonzero(result.pair_weights.ETHBTC.to_numpy())[12]
    close.iloc[t, close.columns.get_loc("ETHUSDT")] = opens.ETHUSDT.iloc[t] * .6
    for frame in (opens, close):
        frame.loc[frame.index[t+1]:, "ETHUSDT"] = np.nan
    book = simulate_pairs_portfolio(close, opens, pd.DataFrame(), pair)
    w = book.leg_weights.iloc[t]
    assert w.ETHUSDT != 0
    btc = opens.BTCUSDT.iloc[t+1] / opens.BTCUSDT.iloc[t] - 1
    assert book.gross_returns.iloc[t] == pytest.approx(-.4*w.ETHUSDT + btc*w.BTCUSDT)
    assert book.daily.terminal_turnover.iloc[t] == pytest.approx(.6 * abs(w.ETHUSDT))
    assert book.fees.iloc[t] == pytest.approx(.0005 * (book.leg_trades.iloc[t].abs().sum() + .6*abs(w.ETHUSDT)))
    assert book.leg_weights.ETHUSDT.iloc[t+1] == book.leg_trades.ETHUSDT.iloc[t+1] == 0
    assert np.isnan(book.net_returns.iloc[-1])


def test_covariance_uses_previous_close_and_ignores_missing(market):
    m = Market.__new__(Market)
    m.returns = market[0].pct_change(fill_method=None).iloc[:200, :3]
    m.returns.iloc[40:70, 2] = np.nan
    m.names = m.returns.columns
    m.ids = np.tile(np.arange(3), (len(m.returns), 1))
    m.covariance = m._covariance()
    w = pd.DataFrame(.3, index=m.returns.index, columns=m.names)
    expected = ex_ante_portfolio_vol(w, m.returns).shift(fill_value=0)
    np.testing.assert_allclose(m.risk(w.to_numpy()), expected, atol=1e-14)


def test_buffer_cannot_hold_short_when_gate_closes():
    m = Market.__new__(Market)
    m.r = np.zeros((4, 1))
    m.terminal = np.zeros((4, 1), bool)
    m.prev = np.zeros((4, 1), int)
    m.covariance = np.ones((4, 1, 1))
    w = m.control(np.array([[0.], [-1.], [.01], [.01]]), np.ones((4, 1), bool), BUFFER,
                  normal=np.ones((4, 1)), allow_short=[True, True, False, False])
    assert w[1, 0] < 0 and w[2, 0] == 0


def test_annual_sharpe_error_and_multiple_trials():
    r = np.tile([-.01, .01], 500)
    single = deflated_sharpe(r, 1)
    assert single["sharpe_se"] == pytest.approx(np.sqrt(365/999))
    assert single["dsr"] == .5
    assert deflated_sharpe(r, 36)["dsr"] < .05
