"""Daily UTC pairs research. Close decisions, next-open trades, open-to-open P&L."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Sequence

import numpy as np
import pandas as pd

from momo_bot.strategies.forecasts import calc_breakout_forecast
from momo_bot.strategies.scalars import CARVER_EWMAC_FORECAST_SCALARS

from .study_metrics import REGIMES
from .config import CANONICAL_BTC_PAIRS, CARVER_BREAKOUT_HORIZONS, CARVER_BREAKOUT_SCALARS, EWMAC_RULES
from .portfolio import ex_ante_portfolio_vol, smooth_target_weights
from .signals import combine_forecasts, ewmac_forecast


@dataclass(frozen=True)
class PairSpec:
    base: str
    quote: str
    name: str


DEFAULT_BTC_PAIRS: tuple[PairSpec, ...] = tuple(
    PairSpec(base, quote, base.removesuffix("USDT") + quote.removesuffix("USDT"))
    for base, quote in CANONICAL_BTC_PAIRS
)
_EWMAC = {"ewmac_all5": EWMAC_RULES, "ewmac_no28": EWMAC_RULES[1:], "ewmac_mid": EWMAC_RULES[1:3]}
_BREAKOUT = {"breakout_v2_all5": CARVER_BREAKOUT_HORIZONS, "breakout_v2_mid": CARVER_BREAKOUT_HORIZONS[:3]}
FAMILIES = (*_EWMAC, *_BREAKOUT, "divergent_blend")


def _symbols(pairs):
    if not pairs or len({p.name for p in pairs}) != len(pairs) or any(p.base == p.quote for p in pairs):
        raise ValueError("Require unique pair names and distinct base and quote symbols")
    # Shared quotes last, in particular BTC after all five base exposures.
    return list(dict.fromkeys([p.base for p in pairs] + [p.quote for p in pairs]))


def _prices(prices, pairs):
    panel = prices.loc[:, _symbols(pairs)].astype(float)
    return panel.where(np.isfinite(panel) & panel.gt(0))


def pair_ratio_prices(close_prices: pd.DataFrame, pairs: Sequence[PairSpec] = DEFAULT_BTC_PAIRS) -> pd.DataFrame:
    prices = _prices(close_prices, pairs)
    return pd.DataFrame({p.name: prices[p.base] / prices[p.quote] for p in pairs})


def pair_spread_returns(
    close_prices: pd.DataFrame, pairs: Sequence[PairSpec] = DEFAULT_BTC_PAIRS, *,
    hedge_mode: str = "dollar_neutral", beta_lookback: int = 90, beta_clip: tuple[float, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """h[t] uses closes through t, for execution at Open[t+1].

    The close-to-close risk estimate ending at t uses h[t-1]. Actual trade
    P&L is computed separately from both executed legs and their open prices.
    """
    prices = _prices(close_prices, pairs)
    returns = prices.pct_change(fill_method=None)
    if hedge_mode not in ("dollar_neutral", "beta_neutral"):
        raise ValueError(f"Unknown hedge mode {hedge_mode}")
    hedges, spreads = {}, {}
    for p in pairs:
        if hedge_mode == "dollar_neutral":
            valid = prices[p.base].notna() & prices[p.quote].notna()
            h = pd.Series(1.0, index=prices.index).where(valid)
        else:
            quote = returns[p.quote]
            variance = quote.rolling(beta_lookback).var()
            covariance = returns[p.base].rolling(beta_lookback).cov(quote)
            h = covariance / variance.where(np.isfinite(variance) & (variance > 1e-12))
            h = h.where(np.isfinite(h))
            if beta_clip is not None:
                h = h.clip(*beta_clip)
        hedges[p.name] = h
        spreads[p.name] = returns[p.base] - h.shift(1) * returns[p.quote]
    return pd.DataFrame(spreads), pd.DataFrame(hedges)


def _combine_rules(frame, cap):
    """Equal active weights with expanding pairwise correlations through today's close."""
    active = frame.notna()
    count = active.sum(axis=1)
    # n diagonal terms and two copies of each off-diagonal term.
    total = count.astype(float)
    for a, b in combinations(frame, 2):
        corr = frame[a].expanding(min_periods=2).corr(frame[b]).clip(-1, 1).fillna(1)
        total += 2 * corr.where(active[a] & active[b], 0)
    fdm = (count / np.sqrt(total.clip(lower=1e-12))).clip(1, 2.5)
    return (combine_forecasts(frame, cap=cap) * fdm).clip(-cap, cap)


def build_pair_forecasts(
    ratio_prices: pd.DataFrame, *, family: str, vol_window: int = 60, cap: float = 20.0,
    use_carver_scalars: bool = True,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Return composite forecasts and a rule panel per pair (two sleeves for the blend)."""
    if family not in FAMILIES:
        raise ValueError(f"Unknown family {family}")
    components = {}
    if family == "divergent_blend":
        sleeves = {
            name: build_pair_forecasts(ratio_prices, family=name, vol_window=vol_window,
                                       cap=cap, use_carver_scalars=use_carver_scalars)[0]
            for name in ("ewmac_no28", "breakout_v2_all5")
        }
        for name in ratio_prices:
            components[name] = pd.DataFrame({key: frame[name] for key, frame in sleeves.items()})
        return pd.DataFrame({k: combine_forecasts(v, cap=cap) for k, v in components.items()}), components

    def scale(raw, fixed):
        scalar = fixed if use_carver_scalars else 10 / raw.abs().expanding().median().replace(0, np.nan)
        return (raw * scalar).clip(-cap, cap)

    for name, price in ratio_prices.items():
        price = price.where(np.isfinite(price) & price.gt(0))
        rules = {}
        for fast, slow in _EWMAC.get(family, ()):
            raw = ewmac_forecast(price, fast, slow, volatility_lookback=vol_window, cap=np.inf)
            rules[f"ewmac_{fast}_{slow}"] = scale(raw, CARVER_EWMAC_FORECAST_SCALARS[fast, slow])
        for horizon in _BREAKOUT.get(family, ()):
            raw = calc_breakout_forecast(price, horizon)
            # EWMA carries its last output over missing input. Require a live channel.
            channel = price.rolling(horizon, min_periods=horizon)
            raw = raw.where((channel.max() - channel.min()).ge(1e-8))
            rules[f"breakout_{horizon}"] = scale(raw, dict(CARVER_BREAKOUT_SCALARS)[horizon])
        components[name] = pd.DataFrame(rules)
    return pd.DataFrame({k: _combine_rules(v, cap) for k, v in components.items()}), components


def _coefficients(close, opens, events):
    # Lazy import keeps the research package importable from the Phase 1 script itself.
    from scripts.execute_full_crypto_study import funding_coefficients

    if events.empty:
        zero = pd.DataFrame(0.0, index=close.index, columns=close.columns)
        return zero, zero.copy()
    return funding_coefficients(close, events, open_prices=opens)


def _condition(forecasts, pairs, hedge_ratios, coefficients, lookback_days, annual_threshold, damp_factor):
    same, midnight = coefficients
    cash = same + midnight
    result = forecasts.copy()
    for p in pairs:
        net = cash[p.base] - hedge_ratios[p.name] * cash[p.quote]
        carry = 365 * net.rolling(lookback_days, min_periods=lookback_days).mean()
        # Coefficients are receipts, so negative long carry hurts a long signal.
        adverse = -np.sign(forecasts[p.name]) * carry
        result.loc[adverse > annual_threshold, p.name] *= damp_factor
        result.loc[adverse > 2 * annual_threshold, p.name] = 0.0
    return result


def apply_pair_carry_filter(
    forecasts: pd.DataFrame, close_prices: pd.DataFrame, open_prices: pd.DataFrame,
    funding_events: pd.DataFrame, pairs: Sequence[PairSpec], hedge_ratios: pd.DataFrame, *,
    lookback_days: int = 7, annual_threshold: float = 0.35, damp_factor: float = 0.5,
) -> pd.DataFrame:
    """Use settlement days through the UTC close only, including that day's midnight."""
    coeff = _coefficients(_prices(close_prices, pairs), _prices(open_prices, pairs), funding_events)
    return _condition(forecasts, pairs, hedge_ratios, coeff, lookback_days, annual_threshold, damp_factor)


def pair_leg_weights(
    pair_weights: pd.DataFrame, pairs: Sequence[PairSpec], hedge_ratios: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Weights and hedges must already refer to the same decision or execution time."""
    net = pd.DataFrame(0.0, index=pair_weights.index, columns=_symbols(pairs))
    standalone = {}
    for p in pairs:
        h = hedge_ratios[p.name].reindex(pair_weights.index)
        w = pair_weights[p.name].where(np.isfinite(h), 0.0).fillna(0)
        quote = -w * h.fillna(0)
        standalone[p.name] = pd.DataFrame({p.base: w, p.quote: quote})
        net[p.base] += w
        net[p.quote] += quote
    return net, standalone


@dataclass(frozen=True)
class PairsSimulationResult:
    """Targets and hedges are close-dated. Weights, trades and P&L are open-dated."""

    ratio_prices: pd.DataFrame
    spread_returns: pd.DataFrame
    hedge_ratios: pd.DataFrame
    forecasts: pd.DataFrame
    spread_volatility: pd.DataFrame
    active_pairs: pd.DataFrame
    target_weights: pd.DataFrame
    pair_weights: pd.DataFrame
    leg_weights: pd.DataFrame
    standalone_leg_weights: dict[str, pd.DataFrame]
    leg_trades: pd.DataFrame
    standalone_leg_trades: dict[str, pd.DataFrame]
    daily: pd.DataFrame
    pair_daily: dict[str, pd.DataFrame]
    metrics: dict[str, float]
    pair_metrics: pd.DataFrame
    regime_breakdown: pd.DataFrame

    @property
    def gross_returns(self):
        return self.daily.gross_return

    @property
    def net_returns(self):
        return self.daily.net_return

    @property
    def turnover(self):
        return self.daily.turnover

    @property
    def standalone_turnover(self):
        return self.daily.standalone_turnover

    @property
    def fees(self):
        return self.daily.fees

    @property
    def slippage(self):
        return self.daily.slippage

    @property
    def funding_returns(self):
        return self.daily.funding_return


def _size(forecasts, spread, hedge, vol_window, target_vol, pair_risk_cap, target_ema_span):
    vol = spread.rolling(vol_window, min_periods=vol_window).std() * np.sqrt(365)
    active = forecasts.notna() & hedge.notna() & vol.gt(0) & np.isfinite(vol)
    count = active.sum(axis=1).clip(lower=1)
    conviction = (forecasts / 10).clip(-2, 2).where(active, 0)
    budget = conviction.div(count, axis=0).clip(-pair_risk_cap, pair_risk_cap)
    units = budget.div(vol.where(active)).fillna(0)
    # Phase 1 conviction convention: only scale down excess predicted risk.
    predicted = ex_ante_portfolio_vol(units, spread, span=vol_window)
    scale = target_vol / predicted.clip(lower=1)
    desired = smooth_target_weights(units.mul(scale, axis=0), target_ema_span).where(active, 0)
    limit = (target_vol * pair_risk_cap / vol.where(active)).fillna(0)
    average = (1 / count).clip(upper=pair_risk_cap) * scale
    normal_size = (1 / vol.where(active)).mul(average, axis=0).fillna(0)
    return vol, active, desired.clip(-limit, limit), normal_size, limit


def _execute(desired, normal_size, limit, hedge, opens, pairs, buffer_width, gross_cap, forward, terminal):
    """Clip drifted base notionals to the nearest band edge, then enforce leg gross.

    The band is a fraction of the forecast-10 position. A pair's weight is its
    base leg, whose drift uses the base price and the whole book's gross P&L.
    Only the execution open (never the next open) enters the no-trade decision.
    """
    symbols = _symbols(pairs)
    base = [symbols.index(p.base) for p in pairs]
    quote = [symbols.index(p.quote) for p in pairs]
    base_map, quote_map = np.eye(len(symbols))[base], np.eye(len(symbols))[quote]
    levels = opens[symbols].to_numpy()
    tradable = np.isfinite(levels[:, base]) & np.isfinite(levels[:, quote])
    changes = forward[symbols].shift().fillna(0).to_numpy()
    exited = terminal[symbols].to_numpy()
    targets = desired.to_numpy(copy=True)
    ratios = hedge.fillna(0).to_numpy()
    widths = buffer_width * normal_size.to_numpy()
    bounds = limit.to_numpy()
    held = np.zeros_like(targets)
    drift_factor = np.ones_like(levels)

    def constrain(w, h):
        legs = w @ base_map - (w * h) @ quote_map
        gross = np.abs(legs).sum()
        if gross > gross_cap:
            w *= gross_cap / gross
            legs *= gross_cap / gross
        return legs

    previous = np.zeros(len(symbols))
    for t in range(len(targets)):
        constrain(targets[t], ratios[t])
        if t == 0:
            continue
        growth = 1 + previous @ changes[t]
        if growth <= 0:
            raise ValueError(f"Nonpositive portfolio equity at {opens.index[t]}")
        drift_factor[t] = (1 + changes[t]) / growth
        drift_factor[t, exited[t - 1]] = 0
        target = targets[t - 1]
        if buffer_width:
            drift = held[t - 1] * drift_factor[t, base]
            band = widths[t - 1]
            target = np.clip(drift, target - band, target + band)
            target = np.clip(target, -bounds[t - 1], bounds[t - 1])
        held[t] = np.where(tradable[t], target, 0)
        previous = constrain(held[t], ratios[t - 1])
    return (pd.DataFrame(targets, index=desired.index, columns=desired.columns),
            pd.DataFrame(held, index=desired.index, columns=desired.columns),
            pd.DataFrame(drift_factor, index=opens.index, columns=symbols))


def _rates(commissions, symbols, taker_share):
    rates = pd.DataFrame(index=symbols) if commissions is None else commissions
    if "symbol" in rates:
        rates = rates.set_index("symbol")
    rates = rates.reindex(index=symbols, columns=["maker", "taker"]).astype(float)
    rates = rates.fillna({"maker": 0.0002, "taker": 0.0005})
    return rates.taker * taker_share + rates.maker * (1 - taker_share)


def _account(weights, drift, forward, coeff, rates, slippage_bps, terminal):
    cols = weights.columns
    prior = weights.shift(1, fill_value=0)
    trades = weights - prior * drift[cols]
    same, midnight = coeff
    funding = (weights * same[cols] + prior * midnight[cols]).sum(axis=1)
    exit_size = (weights.abs() * (1 + forward[cols])).where(terminal[cols], 0)
    traded = trades.abs() + exit_size
    turnover = traded.sum(axis=1)
    fees = traded.mul(rates[cols]).sum(axis=1)
    slip = turnover * slippage_bps / 10000
    incomplete = (weights.ne(0) & forward[cols].isna()).any(axis=1)
    incomplete.iloc[-1] = True
    gross = (weights * forward[cols]).sum(axis=1).mask(incomplete)
    daily = pd.DataFrame({
        "gross_return": gross, "net_return": gross - fees - slip + funding,
        "fees": fees, "slippage": slip, "funding_return": funding, "turnover": turnover,
        "gross_exposure": weights.abs().sum(axis=1), "net_exposure": weights.sum(axis=1),
        "standalone_turnover": turnover, "standalone_fees": fees, "terminal_turnover": exit_size.sum(axis=1),
    })
    return daily, trades


def _btc_regression(y, x):
    valid = np.isfinite(x)
    y, x = y[valid], x[valid]
    if len(x) < 3 or np.var(x) == 0:
        return (np.nan,) * 4
    dx, dy = x - x.mean(), y - y.mean()
    xx = dx @ dx
    beta = dx @ dy / xx
    alpha = y.mean() - beta * x.mean()
    residual = dy - beta * dx
    se = np.sqrt((residual @ residual) / (len(y) - 2) * (1 / len(y) + x.mean() ** 2 / xx))
    corr = beta * np.sqrt(xx / (dy @ dy)) if dy @ dy else np.nan
    return beta, corr, 365 * alpha, alpha / se if se else np.nan


def pairs_metrics(daily: pd.DataFrame, btc_returns: pd.Series) -> dict[str, float]:
    """365-day arithmetic annualization. Costs are positive sums, funding is signed.

    Both turnover columns and their difference are annualized. BTC alpha uses
    daily open-to-open OLS with an intercept and conventional standard errors.
    """
    clean = daily.loc[daily.net_return.notna()]
    if clean.empty:
        return {"days": 0}
    net = clean.net_return.to_numpy()
    gross = clean.gross_return.to_numpy()
    annual = 365 * net.mean()
    vol = np.std(net, ddof=1) * np.sqrt(365) if len(net) > 1 else np.nan
    gross_vol = np.std(gross, ddof=1) * np.sqrt(365) if len(net) > 1 else np.nan
    downside = np.sqrt(365 * np.mean(np.minimum(net, 0) ** 2))
    equity = np.cumprod(1 + net)
    drawdown = (equity / np.maximum.accumulate(equity.clip(min=1)) - 1).min()
    cagr = equity[-1] ** (365 / len(net)) - 1 if equity[-1] >= 0 else np.nan
    beta, corr, alpha, tstat = _btc_regression(net, btc_returns.reindex(clean.index).to_numpy())
    turnover = 365 * clean.turnover.mean()
    standalone = 365 * clean.standalone_turnover.mean()
    return {
        "days": len(net), "net_sharpe": annual / vol if vol else np.nan,
        "gross_sharpe": 365 * gross.mean() / gross_vol if gross_vol else np.nan,
        "sortino": annual / downside if downside else np.nan,
        "calmar": cagr / -drawdown if drawdown else np.nan, "cagr": cagr,
        "annual_return": annual, "annual_volatility": vol, "max_drawdown": drawdown,
        "annual_turnover": turnover, "standalone_sum_turnover": standalone,
        "btc_netting_turnover_savings": standalone - turnover,
        "btc_netting_fee_savings": (clean.standalone_fees - clean.fees).sum(),
        "fees_return": clean.fees.sum(), "slippage_return": clean.slippage.sum(),
        "funding_return": clean.funding_return.sum(), "btc_beta": beta, "btc_corr": corr,
        "btc_alpha_ann": alpha, "btc_alpha_tstat": tstat,
        "mean_gross_exposure": clean.gross_exposure.mean(),
        "mean_abs_net_exposure": clean.net_exposure.abs().mean(),
        "max_abs_net_exposure": clean.net_exposure.abs().max(),
    }


def _regimes(index):
    dates = pd.to_datetime(index, utc=True).tz_localize(None)
    return {name: (dates >= start) & (dates <= end) for name, (start, end) in REGIMES.items()}


def simulate_pairs_portfolio(
    close_prices: pd.DataFrame, open_prices: pd.DataFrame, funding_events: pd.DataFrame,
    pairs: Sequence[PairSpec] = DEFAULT_BTC_PAIRS, *, family: str = "ewmac_no28",
    hedge_mode: str = "dollar_neutral", vol_window: int = 60, target_vol: float = 0.15,
    gross_cap: float = 2.0, pair_risk_cap: float = 0.35, buffer_width: float = 0.0,
    target_ema_span: int = 1, carry_filter: bool = False, commissions: pd.DataFrame | None = None,
    taker_share: float = 1.0, slippage_bps: float = 5.0, beta_lookback: int = 90,
) -> PairsSimulationResult:
    """Simulate daily UTC bars. Missing legs must be NaN, never filled across listings.

    Pair-level attribution uses actual allocated weights and the portfolio's
    common drift denominator, with standalone transaction costs before netting.
    """
    index = close_prices.index
    if not isinstance(index, pd.DatetimeIndex) or index.empty or not index.equals(
        pd.date_range(index[0], periods=len(index), freq="D")
    ):
        raise ValueError("Supply a complete ascending daily DatetimeIndex")
    if (vol_window < 2 or beta_lookback < 2 or target_ema_span < 1 or not 0 <= taker_share <= 1
            or min(buffer_width, target_vol, pair_risk_cap, gross_cap, slippage_bps) < 0):
        raise ValueError("Invalid window, risk limit or trading cost")
    close = _prices(close_prices, pairs)
    opens = _prices(open_prices, pairs).reindex(index)
    ratios = pair_ratio_prices(close, pairs)
    spread, hedge = pair_spread_returns(close, pairs, hedge_mode=hedge_mode, beta_lookback=beta_lookback)
    forecasts, _ = build_pair_forecasts(ratios, family=family, vol_window=vol_window)
    coeff = _coefficients(close, opens, funding_events)
    if carry_filter:
        forecasts = _condition(forecasts, pairs, hedge, coeff, 7, 0.35, 0.5)
    vol, active, desired, normal_size, limit = _size(
        forecasts, spread, hedge, vol_window, target_vol, pair_risk_cap, target_ema_span
    )
    terminal = opens.notna() & close.notna() & opens.shift(-1).isna()
    terminal.iloc[-1] = False
    forward = opens.shift(-1).mask(terminal, close) / opens - 1
    targets, held, drift = _execute(
        desired, normal_size, limit, hedge, opens, pairs, buffer_width, gross_cap, forward, terminal
    )
    legs, standalone = pair_leg_weights(held, pairs, hedge.shift(1))
    btc = open_prices.get("BTCUSDT", pd.Series(np.nan, index=index)).reindex(index)
    btc_returns = btc.shift(-1) / btc - 1
    rates = _rates(commissions, legs.columns, taker_share)
    daily, trades = _account(legs, drift, forward, coeff, rates, slippage_bps, terminal)
    pair_daily, pair_trades = {}, {}
    for name, weights in standalone.items():
        pair_daily[name], pair_trades[name] = _account(weights, drift, forward, coeff, rates, slippage_bps, terminal)
    daily["standalone_turnover"] = sum(d.turnover for d in pair_daily.values())
    daily["standalone_fees"] = sum(d.fees for d in pair_daily.values())
    daily["btc_return"] = btc_returns
    daily["active_pairs"] = active.sum(axis=1)
    daily["equity"] = (1 + daily.net_return).cumprod()
    metrics = pairs_metrics(daily, btc_returns)
    pair_metrics = pd.DataFrame.from_dict(
        {name: pairs_metrics(frame, btc_returns) for name, frame in pair_daily.items()}, orient="index"
    ).rename_axis("pair")
    regimes = pd.DataFrame([
        {"pair": name, "regime": label, **pairs_metrics(frame.loc[mask], btc_returns)}
        for label, mask in _regimes(index).items()
        for name, frame in {"portfolio": daily, **pair_daily}.items()
    ])
    return PairsSimulationResult(
        ratio_prices=ratios, spread_returns=spread, hedge_ratios=hedge, forecasts=forecasts,
        spread_volatility=vol, active_pairs=active, target_weights=targets, pair_weights=held,
        leg_weights=legs, standalone_leg_weights=standalone, leg_trades=trades,
        standalone_leg_trades=pair_trades, daily=daily, pair_daily=pair_daily, metrics=metrics,
        pair_metrics=pair_metrics, regime_breakdown=regimes,
    )
