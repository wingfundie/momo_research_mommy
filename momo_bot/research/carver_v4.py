"""Daily PIT research primitives. Signals use close t, weights are indexed by execution open.

Frames use dates by symbols. Missing forecasts mean unavailable, zero is a valid
forecast. Volatility is daily and fees are decimal one-way rates unless noted.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pandas as pd

from momo_bot.strategies.forecasts import calc_breakout_forecast
from .pairs import (DEFAULT_BTC_PAIRS, _execute, _size, build_pair_forecasts,
                    pair_leg_weights, pair_ratio_prices, pair_spread_returns)
from .portfolio import ex_ante_portfolio_vol

if TYPE_CHECKING:
    from scripts.phase5 import Market

Frame = pd.DataFrame
Rule = int | tuple[int, int]
Rules = dict[Rule, Frame]
Cost = float | Frame | np.ndarray
EWMAC_SPEEDS = tuple((f, 4*f) for f in (2, 4, 8, 16, 32, 64))
BREAKOUT_HORIZONS = (10, 20, 40, 80, 160, 320)
_LENGTH_SLICES = {
    "fast_2": slice(0, 2), "mid_3": slice(1, 4), "med_slow_3": slice(2, 5),
    "ex_fast_4": slice(1, 5), "ex_fast_5": slice(1, 6),
    "classic_5": slice(0, 5), "full_6": slice(0, 6),
}
EWMAC_LENGTH_SUBSETS = {name: EWMAC_SPEEDS[s] for name, s in _LENGTH_SLICES.items()}
BREAKOUT_LENGTH_SUBSETS = {name: BREAKOUT_HORIZONS[s] for name, s in _LENGTH_SLICES.items()}
XS_HORIZONS = (5, 10, 20, 40, 80, 160)
DEFAULT_XS_HORIZONS = XS_HORIZONS[1:]
# Carver (2023), Tables 29/35/36, 91/95/96 and 80/83/84 respectively.
EWMAC_SCALARS = dict(zip(EWMAC_SPEEDS, (12.1, 8.53, 5.95, 4.10, 2.79, 1.91)))
EWMAC_TURNOVER = dict(zip(EWMAC_SPEEDS, (98.5, 50.2, 25.4, 13.2, 7.6, 5.2)))
EWMAC_FDM = dict(enumerate((1., 1.03, 1.08, 1.13, 1.19, 1.26), 1))
BREAKOUT_SCALARS = dict(zip(BREAKOUT_HORIZONS, (.60, .67, .70, .73, .74, .74)))
BREAKOUT_TURNOVER = dict(zip(BREAKOUT_HORIZONS, (74.7, 35.1, 17.4, 8.7, 4.2, 2.0)))
BREAKOUT_FDM = dict(enumerate((1., 1.07, 1.10, 1.17, 1.24, 1.33), 1))
XS_SCALARS = dict(zip(XS_HORIZONS, (56.1, 79., 108.5, 153.5, 217.1, 296.8)))
XS_TURNOVER = dict(zip(XS_HORIZONS, (120.1, 80.6, 35.5, 17.4, 8.5, 4.1)))
XS_FDM = dict(enumerate((1., 1.11, 1.21, 1.30, 1.40, 1.49), 1))
TURNOVER = {"ewmac": EWMAC_TURNOVER, "breakout": BREAKOUT_TURNOVER, "xs": XS_TURNOVER}
FDM = {"ewmac": EWMAC_FDM, "breakout": BREAKOUT_FDM, "xs": XS_FDM}


def turnover_per_365(turnover_per_256: float) -> float:
    return turnover_per_256 * (365. / 256.)


def compute_blended_volatility(returns: Frame, active_pit: Frame, *, floor: float = 1e-4) -> Frame:
    """70% fast, 15% expanding own history, 15% current PIT peer median."""
    fast = returns.ewm(span=32, min_periods=10).std()
    median = fast.where(active_pit & returns.notna()).median(axis=1)
    own = returns.expanding(min_periods=60).std()
    anchor = own.add(median, axis=0).mul(.5).fillna(own)
    anchor = anchor.T.fillna(median).T
    return (.7 * fast + .3 * anchor.fillna(fast)).clip(lower=floor).where(returns.notna())


def compute_rolling_volatility(returns: Frame, window: int = 60, *, floor: float = 1e-4) -> Frame:
    return returns.rolling(window).std().clip(lower=floor)


def compute_tiered_slippage_bps(quote_volume_df: Frame, window: int = 30) -> Frame:
    adv = quote_volume_df.rolling(window, min_periods=1).mean()
    return Frame(np.select([adv >= 500e6, adv >= 50e6], [2., 5.], default=12.),
                 index=adv.index, columns=adv.columns)


def _cost(x: Cost, template: Frame) -> float | np.ndarray:
    if np.isscalar(x):
        return float(x)
    if isinstance(x, Frame):
        return x.reindex_like(template).to_numpy(float)
    if np.shape(x) != template.shape:
        raise ValueError("Expected date by symbol costs")
    return np.asarray(x, float)


def compute_rule_eligibility(close: Frame, daily_vol: Frame, family: str, *,
                             fee_rate: float | pd.Series = .0005, slippage_bps: Cost = 5.,
                             schedule: str = "quarterly", turnover_basis: str = "one_way",
                             max_cost_sr: float = .13, active_pit: Frame | None = None) -> Rules:
    """Screen at the first valid close per symbol per quarter, then gate maturity daily."""
    if family not in TURNOVER or schedule not in ("quarterly", "daily"):
        raise ValueError("Unknown family or schedule")
    if turnover_basis not in ("one_way", "round_trip"):
        raise ValueError("Unknown turnover_basis")
    vol = daily_vol.reindex_like(close)
    cost = Frame(_cost(slippage_bps, close), index=close.index, columns=close.columns) / 1e4 + fee_rate
    ratio = cost.mul(2 if turnover_basis == "round_trip" else 1).div(vol.where(vol > 0)*np.sqrt(365))
    live = close.notna()
    if active_pit is not None:
        live &= active_pit
    ratio = ratio.where(live)
    if schedule == "quarterly":
        quarter = close.index.year * 4 + close.index.quarter
        first = ratio.notna().groupby(quarter).cumsum().eq(1)
        ratio = ratio.where(first).groupby(quarter).ffill()
    count = (close if family == "breakout" else close.pct_change(fill_method=None)).notna().cumsum()
    return {r: live & count.ge(r[1] if isinstance(r, tuple) else r)
            & (ratio * turnover_per_365(turn)).le(max_cost_sr)
            for r, turn in TURNOVER[family].items()}


def compute_ewmac_forecasts(close: Frame, daily_vol: Frame, *, additive: bool = False) -> Rules:
    """Use previous close times daily return vol, or absolute difference vol for additive indices."""
    denom = daily_vol if additive else daily_vol * close.shift()
    count = close.diff().notna().cumsum()
    means = {s: close.ewm(span=s, adjust=False, min_periods=s).mean()
             for s in sorted({s for pair in EWMAC_SPEEDS for s in pair})}
    return {(f, s): ((means[f]-means[s]) / denom.where(denom > 0) * scale)
            .clip(-20, 20).where(close.notna() & count.ge(s))
            for (f, s), scale in EWMAC_SCALARS.items()}


def compute_breakout_forecasts(close: Frame) -> Rules:
    result = {}
    for h, scalar in BREAKOUT_SCALARS.items():
        channel = close.rolling(h)
        valid = (channel.max()-channel.min()).ge(1e-8)
        result[h] = (calc_breakout_forecast(close, h)*scalar).clip(-20, 20).where(valid)
    return result


def select_forecast_subset(rules: Rules, family: str, subset: str) -> Rules:
    """Select cached rule forecasts or eligibility masks without copying panels."""
    lengths = {"ewmac": EWMAC_LENGTH_SUBSETS, "breakout": BREAKOUT_LENGTH_SUBSETS}
    if family not in lengths or subset not in lengths[family]:
        raise ValueError("Unknown forecast family or length subset")
    return {rule: rules[rule] for rule in lengths[family][subset]}


def _family(rules: Rules, family: str, eligible: Rules | None) -> Frame:
    template = next(iter(rules.values()))
    total = np.zeros(template.shape)
    k = np.zeros(template.shape, dtype=int)
    for r, x in rules.items():
        if r not in TURNOVER[family] or not x.index.equals(template.index) or not x.columns.equals(template.columns):
            raise ValueError("Unknown rule or misaligned panel")
        values = (x if eligible is None else x.where(eligible[r])).to_numpy(float)
        valid = np.isfinite(values)
        total += np.where(valid, values, 0)
        k += valid
    multiplier = np.array([np.nan, *FDM[family].values()])[k].clip(1, 2.5)
    return Frame((total * multiplier / k.clip(min=1)).clip(-20, 20), template.index, template.columns)


def combine_forecasts_hierarchical(families: Mapping[str, Rules], *,
                                   eligibility: Mapping[str, Rules] | None = None,
                                   weights: Mapping[str, float] | None = None,
                                   correlation: float | str = .5, window: int = 365) -> tuple[Frame, Frame]:
    """Return combined forecast and daily cross-sectional mean absolute forecasts.

    Scalar correlation is a fixed off-diagonal assumption. Expanding/rolling
    estimates use each coin's paired observations, assuming 1 until estimable.
    """
    panels = {f: _family(rules, f, eligibility.get(f) if eligibility else None)
              for f, rules in families.items()}
    w = {f: 1. if weights is None else weights[f] for f in panels}
    if not all(np.isfinite(v) and v >= 0 for v in w.values()) or not sum(w.values()):
        raise ValueError("Expected nonnegative family weights with positive sum")
    live = {f: x.notna()*w[f] for f, x in panels.items()}
    mass = sum(live.values())
    numerator = sum(x.fillna(0)*w[f] for f, x in panels.items())
    variance = sum(v*v for v in live.values())
    for a, b in combinations(panels, 2):
        if correlation in ("expanding", "rolling"):
            history = panels[a].expanding(2) if correlation == "expanding" else panels[a].rolling(window, min_periods=2)
            rho = history.corr(panels[b]).clip(-1, 1).fillna(1.)
        else:
            rho = float(correlation)
            if not -1 <= rho <= 1:
                raise ValueError("Invalid correlation")
        variance += 2 * live[a] * live[b] * rho
    multiplier = (mass / np.sqrt(variance.clip(lower=1e-24))).clip(1, 2.5)
    combined = (numerator / mass.where(mass > 0) * multiplier).clip(-20, 20)
    return combined, Frame({f: x.abs().mean(axis=1) for f, x in {**panels, "combined": combined}.items()})


class NormalizedPrices(NamedTuple):
    normalized_returns: Frame
    normalized_prices: Frame
    index_return: pd.Series
    index_price: pd.Series
    relative_prices: Frame


def compute_normalized_prices(returns: Frame, daily_vol: Frame, active_pit: Frame) -> NormalizedPrices:
    """Use prior risk. Compound no levels into the index. Empty days contribute zero."""
    rn = returns / daily_vol.where(daily_vol > 0).shift()
    ri = rn.where(active_pit).mean(axis=1).fillna(0.)
    relative = rn.sub(ri, axis=0)
    return NormalizedPrices(rn, rn.cumsum(), ri, ri.cumsum(), relative.cumsum())


def compute_strategy18_index_forecast(index_price: pd.Series, *, correlation: float | str = .5) -> pd.Series:
    price = index_price.to_frame("market")
    vol = compute_blended_volatility(price.diff(), price.notna())
    return combine_forecasts_hierarchical(
        {"ewmac": compute_ewmac_forecasts(price, vol, additive=True),
         "breakout": compute_breakout_forecasts(price)}, correlation=correlation)[0]["market"]


def _neutral(x: Frame) -> Frame:
    # A common contraction preserves zero net even at the cap.
    centered = x.sub(x.mean(axis=1), axis=0)
    return centered.div((centered.abs().max(axis=1)/20).clip(lower=1), axis=0).clip(-20, 20)


def compute_strategy19_xs_forecasts(relative_prices: Frame, active_pit: Frame, *,
                                    horizons: Sequence[int] = DEFAULT_XS_HORIZONS,
                                    eligibility: Rules | None = None, demean: bool = False) -> Frame:
    """Pass the relative_prices field and optional Table 83 masks from compute_rule_eligibility."""
    rules = {}
    for h in horizons:
        raw = relative_prices.diff(h)/h
        smooth = raw.ewm(span=max(2, h/4), adjust=False).mean()
        rules[h] = (smooth*XS_SCALARS[h]).clip(-20, 20).where(active_pit & raw.notna())
    combined = _family(rules, "xs", eligibility)
    return _neutral(combined) if demean else combined


def compute_continuous_demeaned_xs(forecasts: Frame, active_pit: Frame, *, target: float = 10.) -> Frame:
    """Scale today's dispersion, then project to the capped zero-sum set."""
    centered = _neutral(forecasts.where(active_pit))
    scale = target / centered.abs().mean(axis=1).clip(lower=1e-12)
    return _neutral(centered.mul(scale, axis=0).clip(-20, 20))

def _hold_multiplier(multiplier: pd.Series, deadband: float) -> pd.Series:
    values = multiplier.to_numpy(float, copy=True)
    for i in range(1, len(values)):
        prev = values[i-1]
        if prev > 0 and abs(values[i]-prev) <= deadband*prev + 1e-15:
            values[i] = prev
    return pd.Series(values, multiplier.index)


def apply_final_layer_buffer(target: Frame, active_pit: Frame, *, buffer_frac: float = .10,
                             avg_abs_weight: Frame | None = None, vol_scale_floor: float = 0.,
                             forced_exit: Frame | None = None, vol_multiplier: pd.Series | None = None,
                             vol_deadband: float = .10, xs_net_deadband: float | None = None,
                             forward_returns: Frame | None = None, gross_cap: float | None = None) -> Frame:
    """Trade to nearest edge. Supply forecast-10 avg_abs_weight (e.g. risk_target /
    (N_eff * annual_vol)) for Carver half-width B * average position. Both inputs
    precede optional portfolio scaling. Otherwise use B * max(|target|, |prior|, floor).
    Missing targets force exit. Mark mandatory numeric-zero exits in forced_exit.
    forward_returns[t] runs from open t to open t+1. Set xs_net_deadband only for XS.
    """
    if min(buffer_frac, vol_scale_floor, vol_deadband) < 0 or (gross_cap is not None and gross_cap <= 0):
        raise ValueError("Invalid band or cap")
    live = target.notna() & active_pit.reindex_like(target).eq(True)
    if forced_exit is not None:
        live &= ~forced_exit.reindex_like(target).eq(True)
    if vol_multiplier is not None:
        mult = _hold_multiplier(vol_multiplier.reindex(target.index), vol_deadband)
        if not np.isfinite(mult).all() or (mult < 0).any():
            raise ValueError("Invalid portfolio multiplier")
        live = live.mul(mult.gt(0), axis=0)
        target = target.mul(mult, axis=0)
        if avg_abs_weight is not None:
            avg_abs_weight = avg_abs_weight.mul(mult, axis=0)
    width = None if avg_abs_weight is None else avg_abs_weight.reindex_like(target).abs().fillna(0).to_numpy()
    returns = None if forward_returns is None else forward_returns.reindex_like(target).fillna(0).to_numpy()
    out = np.zeros(target.shape)
    prior = np.zeros(target.shape[1])
    for t, (row, ok) in enumerate(zip(target.fillna(0).to_numpy(), live.to_numpy(bool))):
        if t and returns is not None:
            growth = 1 + prior @ returns[t-1]
            if growth <= 0:
                raise ValueError("Nonpositive equity")
            prior = prior * (1+returns[t-1]) / growth
        size = width[t] if width is not None else np.maximum(np.maximum(abs(row), abs(prior)), vol_scale_floor)
        band = buffer_frac * size
        held = np.where(ok, np.clip(prior, row-band, row+band), 0.)
        if xs_net_deadband is not None and abs(held.sum()) > xs_net_deadband:
            held[ok] -= held[ok].mean()
        if gross_cap is not None:
            held *= gross_cap / max(gross_cap, abs(held).sum())
        out[t] = prior = held
    return Frame(out, target.index, target.columns)


CANONICAL_HINDSIGHT_PAIRS = ("ETHBTC", "SOLBTC", "XRPBTC", "HYPEBTC", "ZECBTC")
PAIR_SYMBOLS = ("BTCUSDT", *(name[:-3]+"USDT" for name in CANONICAL_HINDSIGHT_PAIRS))


def build_isolated_pairs_sleeve(close: Frame, opens: Frame, *, vol_target: float = .15,
                                gross_cap: float = 2., hedge_mode: str = "dollar_neutral",
                                sizing_mode: str = "raw_conviction", buffer_frac: float = .25,
                                vol_deadband: float = .10,
                                active_pairs: Sequence[str] = CANONICAL_HINDSIGHT_PAIRS) -> Frame:
    """Hindsight only. Return six open-indexed legs, including zero omitted legs.

    Raw uses archived spread conviction sizing. Daily normalizes that book using
    Phase 5 lagged EW covariance after 60-day spread sizing. Blended normalizes
    before trading, holding the risk multiplier inside its deadband. Buffers act
    on base notionals so each hedge is reconstructed exactly at the execution open.
    Pass the actual execution panel as opens (including 01:00 opens or hourly
    VWAP). Drift uses those prices, with forecasts and hedges lagged one close.
    """
    if not active_pairs or len(set(active_pairs)) != len(active_pairs) or set(active_pairs)-set(CANONICAL_HINDSIGHT_PAIRS):
        raise ValueError("Require unique canonical hindsight pairs")
    if hedge_mode not in ("dollar_neutral", "vol_ratio") or sizing_mode not in (
            "raw_conviction", "daily_normalized", "blended_vol_buffered"):
        raise ValueError("Unknown hedge or sizing mode")
    if min(vol_target, gross_cap) <= 0 or min(buffer_frac, vol_deadband) < 0:
        raise ValueError("Invalid risk parameters")
    pairs = tuple(p for p in DEFAULT_BTC_PAIRS if p.name in active_pairs)
    symbols = [p.base for p in pairs] + ["BTCUSDT"]
    close = close[symbols].where(close[symbols] > 0)
    opens = opens.reindex_like(close).where(lambda x: x > 0)
    forecast, _ = build_pair_forecasts(pair_ratio_prices(close, pairs), family="divergent_blend")
    spread, hedge = pair_spread_returns(close, pairs)
    returns = close.pct_change(fill_method=None)
    blended = sizing_mode == "blended_vol_buffered"
    if hedge_mode == "vol_ratio":
        sigma = (compute_blended_volatility(returns, close.notna()) if blended
                 else compute_rolling_volatility(returns))
        for p in pairs:
            hedge[p.name] = sigma[p.base] / sigma[p.quote]
            spread[p.name] = returns[p.base] - hedge[p.name].shift() * returns[p.quote]
    if blended:
        risk = compute_blended_volatility(spread, spread.notna()) * np.sqrt(365)
        valid = forecast.notna() & hedge.notna() & risk.gt(0)
        count = valid.sum(axis=1).clip(lower=1)
        budget = (forecast/10).div(count, axis=0).clip(-.35, .35)
        units = (budget/risk).where(valid, 0.)
        legs = pair_leg_weights(units, pairs, hedge)[0]
        predicted = ex_ante_portfolio_vol(legs, returns)
        scale = _hold_multiplier(vol_target / predicted.where(predicted > 1e-12), vol_deadband).fillna(0.)
        desired = units.mul(scale, axis=0)
        normal = (1/risk).mul((1/count).clip(upper=.35)*scale, axis=0).where(valid, 0.)
        limit = (1/risk).mul(.35*scale, axis=0).where(valid, 0.)
    else:
        _, _, desired, normal, limit = _size(forecast, spread, hedge, 60, vol_target, .35, 1)
    terminal = opens.notna() & close.notna() & opens.shift(-1).isna()
    terminal.iloc[-1] = False
    forward = opens.shift(-1).mask(terminal, close) / opens - 1
    _, held, _ = _execute(desired, normal, limit, hedge, opens, pairs, buffer_frac, gross_cap, forward, terminal)
    legs = pair_leg_weights(held, pairs, hedge.shift())[0]
    if sizing_mode == "daily_normalized":
        predicted = ex_ante_portfolio_vol(legs, returns.shift())
        legs = legs.mul(np.minimum(vol_target/predicted.clip(lower=1e-12),
                                   gross_cap/legs.abs().sum(axis=1).clip(lower=1e-12)), axis=0)
    return legs.reindex(columns=PAIR_SYMBOLS, fill_value=0.)


def _validate_cutoff(cutoff_hour: int) -> None:
    if (isinstance(cutoff_hour, bool) or not isinstance(cutoff_hour, (int, np.integer))
            or not 0 <= cutoff_hour <= 23):
        raise ValueError("cutoff_hour must be an integer from 0 to 23")


def build_shifted_funding_coefficients(
    close_prices: Frame,
    funding_events: Frame,
    *,
    exec_prices: Frame,
    cutoff_hour: int = 1,
) -> tuple[Frame, Frame]:
    """Return same-day and prior-position coefficients on each UTC settlement day.

    As in Phase 5, round exchange timestamp jitter to the nearest minute. Through
    the cutoff inclusive, apply -rate * mark / yesterday's entry to yesterday's
    retained weight. Later events use today's entry and weight. At 01:00 this
    puts both 00:00 and 01:00 before the trade. For 00:00-01:00 VWAP use cutoff
    zero and VWAP entries, treating the position as filled after midnight funding
    and before the 01:00 settlement. Zero preserves the archived convention of
    skipping missing entries. For VWAP maintenance gaps, pass vwap.ffill() here
    for funding only and the original sparse VWAP panel to the trade ledger.
    """
    _validate_cutoff(cutoff_hour)
    days = pd.to_datetime(close_prices.index, utc=True).tz_localize(None).normalize()
    symbols = close_prices.columns
    same, boundary = np.zeros(close_prices.shape), np.zeros(close_prices.shape)
    entries = exec_prices.reindex_like(close_prices)
    if cutoff_hour:
        # A suspended fill leaves the book marked at its last execution price.
        entries = entries.where(entries.gt(0) & np.isfinite(entries)).ffill()
    prices = entries.to_numpy(float)
    cutoff = pd.Timedelta(hours=int(cutoff_hour))
    first_mark = np.full(len(symbols), np.iinfo(np.int64).max, dtype=np.int64)
    last_missing = np.full(len(symbols), np.iinfo(np.int64).min, dtype=np.int64)
    # Bound temporary memory independently of event count. Accumulate by integer
    # row/column coordinates, avoiding a date by symbol melt and event joins.
    for start in range(0, len(funding_events), 250_000):
        chunk = funding_events.iloc[start:start+250_000]
        col = symbols.get_indexer(chunk["symbol"])
        keep = col >= 0
        if "mark_price_source" in chunk:
            keep &= ~chunk.mark_price_source.isin(["prelisting_first_mark_not_tradable"]).to_numpy()
        col = col[keep]
        # UTC has no DST transitions. Drop the zone after conversion to avoid
        # per-event timezone handling during rounding.
        utc = pd.to_datetime(chunk.funding_time[keep], utc=True, cache=False)
        times = pd.DatetimeIndex(utc).tz_localize(None).round("min")
        settled = times.normalize()
        prior = times <= settled + cutoff
        row = days.get_indexer(settled)
        ref = row.copy()
        ref[prior] = days.get_indexer(settled[prior] - pd.Timedelta(days=1))
        valid = ref >= 0
        col, row, prior = col[valid], row[valid], prior[valid]
        entry = prices[ref[valid], col]
        marks = pd.to_numeric(chunk.mark_price[keep], errors="coerce").to_numpy(float)[valid]
        rates = chunk.funding_rate[keep].to_numpy(float)[valid]
        covered = (entry > 0) & np.isfinite(marks) & (marks > 0)
        missing = (entry > 0) & ~covered
        stamps = times.asi8[valid]
        np.minimum.at(first_mark, col[covered], stamps[covered])
        np.maximum.at(last_missing, col[missing], stamps[missing])
        use = covered & (row >= 0) & ~np.isnan(rates)
        coeff = -marks[use] / entry[use] * rates[use]
        row, col, prior = row[use], col[use], prior[use]
        for dest, mask in ((same, ~prior), (boundary, prior)):
            np.add.at(dest, (row[mask], col[mask]), coeff[mask])
    late = last_missing >= first_mark
    if late.any():
        raise ValueError(f"Required post-eligibility funding mark prices are missing for {list(symbols[late][:5])}")
    return Frame(same, close_prices.index, symbols), Frame(boundary, close_prices.index, symbols)


def dense_account(m: Market, weights: Frame | np.ndarray, *, execution_lag: int = 1,
                  slippage_bps: Cost = 5.) -> Frame:
    """Full symbol ledger for Phase 5 Market. Input rows already represent Open[t+1].
    One additional delay trades Open[t+2]. Arrays must follow m.names exactly.
    """
    return dense_account_at_execution_prices(m, weights, m.o, cutoff_hour=0,
                                             execution_lag=execution_lag, slippage_bps=slippage_bps)


def dense_account_at_execution_prices(
    m: Market,
    weights: Frame | np.ndarray,
    exec_prices: Frame,
    *,
    cutoff_hour: int = 1,
    same_funding: Frame | None = None,
    boundary_funding: Frame | None = None,
    funding_events: Frame | None = None,
    execution_lag: int = 0,
    slippage_bps: Cost = 5.0,
    terminal_prices: Frame | None = None,
) -> Frame:
    """Trade open-indexed weights at each row's execution price.

    Row d already uses close d-1. Lag one delays it another day. Supply both
    coefficient panels or raw events (an empty frame means no settlements).
    Only midnight trades at m.o may reuse the market's archived funding.

    An unfilled intraday trade leaves the previous position marked at its
    last price until reopening. The underlying daily market must also have
    stopped trading to confirm an exit, so a sample ending during maintenance
    does not manufacture an exit. Midnight at m.o keeps Phase 5 gap handling.
    """
    _validate_cutoff(cutoff_hour)
    if execution_lag not in (0, 1):
        raise ValueError("execution_lag must be 0 or 1")
    if isinstance(weights, Frame):
        if not weights.columns.is_unique or len(weights.columns.difference(m.names)):
            raise ValueError("Duplicate or unknown symbol")
        weights = weights.reindex(index=m.index, columns=m.names, fill_value=0.)
    q = np.asarray(weights, float)
    if q.shape != m.o.shape or not np.isfinite(q).all():
        raise ValueError("Expected finite dense weights")
    slip = _cost(slippage_bps, m.o)
    if not np.isfinite(slip).all() or np.any(slip < 0):
        raise ValueError("Invalid slippage")

    def lag(x):
        return np.concatenate([np.zeros_like(x[:1]), x[:-1]])

    prices = exec_prices
    if not prices.index.equals(m.index) or not prices.columns.equals(m.o.columns):
        prices = prices.reindex_like(m.o)
    archived = cutoff_hour == 0 and (prices is m.o or prices.equals(m.o))
    if not archived:
        prices = prices.where(prices.gt(0) & np.isfinite(prices))
    levels = prices if archived else prices.ffill()
    if (same_funding is None) != (boundary_funding is None):
        raise ValueError("Supply both same_funding and boundary_funding")
    if funding_events is not None:
        if same_funding is not None:
            raise ValueError("Supply either raw events or precomputed funding")
        same_funding, boundary_funding = build_shifted_funding_coefficients(
            m.c, funding_events, exec_prices=prices if cutoff_hour else levels, cutoff_hour=cutoff_hour)
    elif same_funding is None:
        if not archived:
            raise ValueError("Shifted execution requires funding_events or both funding panels")
        same_funding, boundary_funding = m.same_full, m.mid_full

    marks = m.c if terminal_prices is None else terminal_prices.reindex_like(m.o)
    if archived:
        opened = m.o.notna()
        terminal = opened & m.o.shift(-1).isna() & marks.notna()
        terminal.iloc[-1] = False
        forward = m.forward if terminal_prices is None else m.o.shift(-1).mask(terminal, marks)/m.o - 1
    else:
        opened = prices.notna()
        # m.o distinguishes an intraday outage from a contract disappearance.
        # A later print also rules out liquidation during a whole-day outage.
        returns_later = opened.iloc[::-1].cummax().iloc[::-1].shift(-1, fill_value=False)
        terminal = opened & ~returns_later & m.o.shift(-1).isna() & marks.notna()
        terminal.iloc[-1] = False
        forward = levels.shift(-1).mask(terminal, marks)/levels - 1
    opened, terminal = opened.to_numpy(), terminal.to_numpy()
    r = forward.fillna(0).to_numpy()
    q = np.where(opened, lag(q) if execution_lag else q, 0.)
    for t in range(1, len(q)):
        gap = ~opened[t] & ~terminal[t-1] & (q[t-1] != 0)
        if gap.any():
            q[t, gap] = q[t-1, gap]*(1+r[t-1, gap])/(1+q[t-1] @ r[t-1])
    gross = (q*r).sum(axis=1)
    if (gross <= -1).any():
        raise ValueError("Nonpositive equity")
    retained = q * ~terminal
    drift = lag(retained*(1+r))/(1+lag(gross))[:, None]
    exits = abs(q)*(1+r)*terminal
    trades = abs(q-drift) + exits
    fees = trades @ m.commission.taker.loc[m.names].to_numpy()
    slippage = (trades*slip).sum(axis=1)/1e4

    def coefficients(panel):
        if not panel.index.equals(m.index) or not panel.columns.equals(m.o.columns):
            panel = panel.reindex(index=m.index, columns=m.names, fill_value=0.)
        return panel.to_numpy(float)

    funding = (q*coefficients(same_funding) + lag(retained)*coefficients(boundary_funding)).sum(axis=1)
    gross[-1] = np.nan
    # Delays can leave positions outside the compact slots on an exit day.
    packed = m.pack(q)
    risk = m.risk(packed)
    outside = (q != 0).sum(axis=1) != (packed != 0).sum(axis=1)
    if outside.any():
        used = np.any(q != 0, axis=0)
        panel = Frame(q[:, used], m.index, np.asarray(m.names)[used])
        risk[outside] = ex_ante_portfolio_vol(panel, m.returns.shift()).to_numpy()[outside]
    return Frame(dict(gross_return=gross, fees=fees, slippage=slippage, funding_return=funding,
                      net_return=gross-fees-slippage+funding, turnover=trades.sum(axis=1),
                      terminal_turnover=exits.sum(axis=1), net_exposure=q.sum(axis=1),
                      gross_exposure=abs(q).sum(axis=1), active_symbols=(abs(q)>1e-14).sum(axis=1),
                      ex_ante_vol=risk, btc_return=forward.BTCUSDT.to_numpy()), index=m.index)


def compute_carver_risk_metrics(daily: Frame, *, gross_cap: float = 2.) -> dict[str, float]:
    """Annualized arithmetic drags (positive paid), signed funding, negative drawdowns.
    Tails use mean-centered daily quantiles divided by the Gaussian ratio.
    """
    d = daily.dropna(subset=["net_return"])
    x = d.net_return
    if len(x) < 2:
        raise ValueError("Need at least two returns")
    equity = (1+x).cumprod()
    additive = x.cumsum()
    monthly = (1+x).resample("ME").prod()-1
    a, b, c, e = (x-x.mean()).quantile([.01, .30, .70, .99])
    gaussian = 2.3263478740408408 / .5244005127080409
    return dict(sharpe=x.mean()/x.std()*np.sqrt(365) if x.std() else np.nan,
                cagr=equity.iloc[-1]**(365/len(x))-1, ann_vol=x.std()*np.sqrt(365),
                max_drawdown=(equity/equity.cummax().clip(lower=1)-1).min(),
                mean_additive_drawdown=(additive-additive.cummax().clip(lower=0)).mean(),
                monthly_skew=monthly.skew(), lower_tail_ratio=a/b/gaussian if b else np.nan,
                upper_tail_ratio=e/c/gaussian if c else np.nan, annual_turnover=d.turnover.mean()*365,
                fee_drag=d.fees.mean()*365, slippage_drag=d.slippage.mean()*365,
                funding_pnl=d.funding_return.mean()*365, mean_gross=d.gross_exposure.mean(),
                max_gross=d.gross_exposure.max(), pct_at_cap=100*d.gross_exposure.ge(gross_cap-1e-10).mean())


def paired_bootstrap_sharpe_diff(left: pd.Series, right: pd.Series, *, draws: int = 4000,
                                 block: int = 20, seed: int = 42) -> dict[str, float]:
    """Paired circular stationary bootstrap, geometric runs of expected length block."""
    data = pd.concat([left, right], axis=1).dropna().to_numpy()
    n = len(data)
    if n < 2 or min(draws, block) < 1 or (data.std(axis=0) == 0).any():
        raise ValueError("Need variable paired samples and positive draws/block")

    def diff(x):
        sd = x.std(axis=-2, ddof=1)
        sr = x.mean(axis=-2)*np.sqrt(365)/np.where(sd > 0, sd, np.nan)
        return sr[..., 0]-sr[..., 1]

    rng = np.random.default_rng(seed)
    boot = []
    days = np.arange(n)
    for i in range(0, draws, 100):
        shape = (min(100, draws-i), n)
        restart = rng.random(shape) < 1/block
        start = np.maximum.accumulate(np.where(restart, days, 0), axis=1)
        offsets = rng.integers(n, size=shape)
        ids = (days + np.take_along_axis(offsets, start, axis=1)) % n
        boot.extend(diff(data[ids]))
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return dict(delta=float(diff(data)), low=float(lo), high=float(hi))
