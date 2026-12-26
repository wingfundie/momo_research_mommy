"""All perturbations start on the next UTC trading day, including at fold boundaries."""
import numpy as np
import pandas as pd
import pytest

from momo_bot.research import signals
from momo_bot.research.config import SignalConfig
from momo_bot.research.pairs import (
    build_pair_forecasts, DEFAULT_BTC_PAIRS, pair_leg_weights, pair_ratio_prices,
    pair_spread_returns, simulate_pairs_portfolio,
)
from momo_bot.research.universe import build_pit_liquidity_universe
from momo_bot.xsec20 import XSec20Service
from scripts import execute_carver_breakout_v2 as breakout
from scripts import execute_complete_crypto_study as study
from scripts.execute_cross_sectional_trend_study import _ic_horizon_returns, ic_weighted_forecast
from scripts.execute_production_like_walkforward import fold_definitions


def perturb(market, cutoff):
    close, opens, volume, events = (x.copy() for x in market)
    rng = np.random.default_rng(83)
    for panel in (close, opens, volume):
        future = panel.index > cutoff
        assert future.any()
        panel.loc[future] *= rng.lognormal(size=panel.loc[future].shape)
    after = events.funding_time.dt.normalize() > cutoff
    events.loc[after, "funding_rate"] = -.02
    events.loc[after, "mark_price"] *= 1.5
    return close, opens, volume, events


def exact(left, right, cutoff):
    pd.testing.assert_frame_equal(left.loc[:cutoff], right.loc[:cutoff], check_exact=True)


def signal_paths(close, schedule, cutoff):
    rules = {s: pd.DataFrame({
        fast: signals.ewmac_forecast(close[s], fast, slow, volatility_lookback=60)
        for fast, slow in SignalConfig().rules}) for s in close}
    returns = close.pct_change(fill_method=None)
    fast = pd.DataFrame({s: frame[2] for s, frame in rules.items()})
    # These two estimators are cross-sectional statistics, not time series.
    history = {s: frame.loc[:cutoff] for s, frame in rules.items()}
    yield signals.pooled_rule_scores(history, close.loc[:cutoff])
    yield signals.pooled_forecast_scalars(history)
    yield from rules.values()
    yield signals.expanding_refit_weights(close, rules, SignalConfig(refit_schedule=schedule))
    yield signals.rolling_betas(returns)
    yield signals.btc_residualized_forecasts(fast, returns)


def study_paths(close, schedule):
    returns = close.pct_change(fill_method=None)
    raw = study.components(close, 60)
    calibration = study.calibration_path(raw, returns.to_numpy(), close.index, schedule, .8, .25, 125)
    yield from calibration
    yield study.combine(raw, *calibration)
    channels = breakout.breakout_components(close)
    parameters = breakout.parameter_path(channels, returns.to_numpy(), close.index, schedule,
                                         fixed_scalars=False, fit_weights=True, shrink=.5, weight_cap=.35)
    yield from parameters
    fees = pd.Series(.0002, index=close.columns)
    eligible, _ = breakout.eligibility_path(close, fees, 2*fees, taker_share=.5, slippage_bps=5,
                                            risk_window=60, schedule=schedule)
    yield eligible
    combined, fdm, weights = breakout.combine_components(channels, *parameters, eligible, close.index, close.columns)
    yield combined
    yield fdm
    yield weights
    unit = study.fast_risk_unit(combined, returns, returns.rolling(60).std()*np.sqrt(365), .25, 60)
    assert unit.abs().sum().sum() > 0
    yield unit


@pytest.mark.parametrize("boundary", ["quarterly", "annual", "outer_cutoff", "purged_cutoff"])
@pytest.mark.parametrize("days_before", [0, 1])
def test_fit_and_sizing_boundaries(market, boundary, days_before):
    prices = market[0]
    schedule = "quarterly" if boundary == "quarterly" else "annual"
    if boundary.endswith("cutoff"):
        date = fold_definitions(prices.index, purge_days=int(boundary == "purged_cutoff"))[-1]["cutoff"]
    else:
        date = prices.index[study.refit_indices(prices.index, schedule)[-1]]
    cutoff = date - pd.Timedelta(days=days_before)
    changed = perturb(market, cutoff)[0]
    for a, b in zip(signal_paths(prices, schedule, cutoff), signal_paths(changed, schedule, cutoff), strict=True):
        if isinstance(a, pd.Series):
            pd.testing.assert_series_equal(a, b, check_exact=True)
        else:
            exact(a, b, cutoff)
    n = prices.index.get_loc(cutoff) + 1
    for a, b in zip(study_paths(prices, schedule), study_paths(changed, schedule), strict=True):
        np.testing.assert_array_equal(np.asarray(a)[:n], np.asarray(b)[:n], strict=True)


def test_ic_prefix_drops_future_entrants_with_price_history(market):
    close, opens, *_ = market
    cutoff = close.index[680]
    members = close.notna()
    members.loc[:cutoff, "HYPEUSDT"] = False
    keep = members.loc[:cutoff].any()
    assert opens.loc[:cutoff, ~keep].notna().all().all()
    x = np.random.default_rng(15).normal(size=(*close.shape, 5))

    def fit(mask):
        c = close.loc[:, mask]
        return ic_weighted_forecast(x[:, mask, :], c, opens.loc[:, mask], (20,), history_days=730,
                                    membership=members.loc[:, mask], close_prices=c)

    full = fit(members.any())
    assert full.loc[:cutoff, ~keep].isna().all().all()
    assert full.loc[:cutoff, keep].notna().all().all()
    pd.testing.assert_frame_equal(full.loc[:cutoff, keep], fit(keep).loc[:cutoff], atol=1e-12, rtol=0)


def test_ic_terminal_crash_survives_delisting_and_relisting():
    opens = pd.DataFrame({"LUNA": [100.] * 23 + [np.nan] * 5 + [400.] * 18,
                          "live": [100.] * 46}, index=pd.date_range("2022-04-20", periods=46))
    close = opens.copy()
    close.iloc[22, 0] = .01
    returns, maturity = _ic_horizon_returns(opens, 20, close)
    assert returns.LUNA.iloc[1] == 0  # Exit at the open before the crash.
    np.testing.assert_allclose(returns.LUNA.iloc[2:22], -.9999)
    assert (maturity[2:22, 0] == 22).all()
    assert np.isnan(returns.LUNA.iloc[22])
    assert returns.live.iloc[-21:].isna().all()


def test_ic_partial_horizon_only_uses_terminal_closes_before_refit(market):
    close, opens, *_ = market
    refit = study.refit_indices(close.index, "quarterly")[0]
    x = np.zeros((*close.shape, 5))
    x[refit-5, :, 0] = np.arange(len(close.columns))
    x[refit+1, :, 0] = 1
    opens.iloc[refit-4] = 100
    members = close.notna()

    def fit(end):
        o, c = opens.copy(), close.copy()
        c.iloc[end] = np.arange(1, len(close.columns)+1)
        o.iloc[end+1:refit+1+2] = np.nan
        return ic_weighted_forecast(x, c, o, (20,), history_days=730,
                                    membership=members, close_prices=c).iloc[refit+1, 0]

    assert fit(refit-1) > .2
    assert fit(refit) == pytest.approx(.2)


@pytest.mark.parametrize("horizon", [1, 5, 20, 60])
@pytest.mark.parametrize("offset", [-1, 0])
def test_ic_horizon_and_refit_boundaries(market, horizon, offset):
    close, opens, *_ = market
    refit_loc = study.refit_indices(close.index, "quarterly")[-1]

    def ic(prices, outcomes):
        return ic_weighted_forecast(study.components(prices, 60), prices, outcomes,
                                    (horizon,), history_days=730)

    baseline = ic(close, opens)
    for loc in (refit_loc, refit_loc - horizon - 1):
        cutoff = close.index[loc + offset]
        changed, future_opens, *_ = perturb(market, cutoff)
        exact(baseline, ic(changed, future_opens), cutoff)
        if loc == refit_loc:
            # Keep the direct input fixed to isolate fitted weights at activation.
            exact(baseline, ic(close, future_opens), close.index[refit_loc + 1])


@pytest.mark.parametrize("offset", [0, 1])
def test_ic_refit_with_simultaneous_component_and_price_shocks(market, offset):
    close, opens, *_ = market
    refit = study.refit_indices(close.index, "quarterly")[0]
    start = refit + offset
    changed, changed_opens, *_ = perturb(market, close.index[start-1])
    components = np.random.default_rng(39).normal(size=(*close.shape, 5))
    # At the first refit all rules still have equal weights. Swapping two
    # opposite signals changes their ranks but preserves the contemporaneous sum.
    components[refit, :, 0] = np.arange(1, len(close.columns)+1)
    components[refit, :, 1] = -components[refit, :, 0]
    shocks = components.copy()
    shocks[start:, :, :2] *= -1
    first = ic_weighted_forecast(components, close, opens, (5, 20), history_days=None)
    other = ic_weighted_forecast(shocks, changed, changed_opens, (5, 20), history_days=None)
    exact(first, other, close.index[refit])
    assert not first.iloc[refit+1].equals(other.iloc[refit+1])


@pytest.mark.parametrize("date", ["2023-09-29", "2023-09-30", "2023-10-01"])
def test_membership_is_frozen_for_the_next_month(market, date):
    cutoff = pd.Timestamp(date)
    close, _, volume, _ = market
    changed, _, changed_volume, _ = perturb(market, cutoff)
    opts = dict(max_members=2, entry_rank=2, exit_rank=3)
    members = build_pit_liquidity_universe(close, volume, **opts)
    other = build_pit_liquidity_universe(changed, changed_volume, **opts)
    assert members.loc[cutoff].sum() == 2
    end = cutoff + pd.offsets.MonthEnd(1) if cutoff.is_month_end else cutoff
    exact(members, other, end)
    assert not members.loc[end:].equals(other.loc[end:])


@pytest.mark.parametrize("mode", ["dollar_neutral", "beta_neutral"])
@pytest.mark.parametrize("date", ["2023-12-31", "2024-01-01"])
def test_pair_execution_and_carry(market, mode, date):
    cutoff = pd.Timestamp(date)

    def paths(data):
        close, opens, _, events = data
        forecast, components = build_pair_forecasts(pair_ratio_prices(close), family="divergent_blend")
        yield forecast
        yield from components.values()
        spread, hedge = pair_spread_returns(close, hedge_mode=mode)
        yield spread
        yield hedge
        legs, standalone = pair_leg_weights(forecast, DEFAULT_BTC_PAIRS, hedge)
        yield legs
        yield from standalone.values()
        sim = simulate_pairs_portfolio(close, opens, events, hedge_mode=mode, buffer_width=.2,
                                       carry_filter=True, target_ema_span=5)
        assert sim.turnover.loc[:cutoff].sum() > 0
        for field in ("forecasts", "spread_volatility", "active_pairs", "target_weights",
                      "pair_weights", "leg_weights", "leg_trades"):
            yield getattr(sim, field)
        yield sim.daily.drop(columns=["gross_return", "net_return", "btc_return", "equity"])
        # Open-to-open P&L becomes observable one day after the row label.
        yield sim.daily.shift(1)

    for a, b in zip(paths(market), paths(perturb(market, cutoff)), strict=True):
        exact(a, b, cutoff)


@pytest.mark.parametrize("date", ["2023-12-31", "2024-01-01"])
def test_runtime_snapshot_prefix(tmp_path, market, write_inputs, date):
    cutoff = pd.Timestamp(date)

    def snapshot(root, data):
        write_inputs(root, *data)
        return XSec20Service(root=root).build_snapshot()

    first = snapshot(tmp_path / "control", market)
    second = snapshot(tmp_path / "changed", perturb(market, cutoff))
    delayed = ["contribution", "standalone_return"]
    # standalone_sr is a full-sample reporting statistic broadcast to history.
    for snap in (first, second):
        assert snap.portfolio.loc[:cutoff, "gross_exposure"].max() > 0
    cols = first.ticker_history.columns.difference(delayed + ["standalone_sr"])
    exact(first.ticker_history[cols], second.ticker_history[cols], cutoff)
    exact(first.ticker_history[delayed], second.ticker_history[delayed], cutoff - pd.Timedelta(days=1))
    realized = ["gross_return", "net_return", "nav", "drawdown", "realized_volatility_60d"]
    exact(first.portfolio.drop(columns=realized), second.portfolio.drop(columns=realized), cutoff)
    exact(first.portfolio.shift(), second.portfolio.shift(), cutoff)
