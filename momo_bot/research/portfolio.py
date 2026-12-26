from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import RiskConfig


@dataclass(frozen=True)
class SimulationResult:
    positions: pd.DataFrame
    weights: pd.DataFrame
    gross_returns: pd.Series
    fees: pd.Series
    slippage: pd.Series
    funding_cashflow: pd.Series
    net_returns: pd.Series
    equity: pd.Series
    turnover: pd.Series
    metrics: dict[str, float]


def rebalance_mask(index: pd.DatetimeIndex, frequency: str) -> pd.Series:
    if frequency == "daily":
        return pd.Series(True, index=index)
    if frequency == "weekly":
        return pd.Series(index.weekday == 0, index=index)
    if frequency == "monthly":
        periods = index.to_period("M")
        return pd.Series(~periods.duplicated(), index=index)
    raise ValueError(f"Unsupported rebalance frequency: {frequency}")


def apply_rank_buffer(
    desired: pd.DataFrame, percentiles: pd.DataFrame, previous: pd.DataFrame, buffer: float,
    fraction: float = 0.20,
) -> pd.DataFrame:
    """Retain existing longs/shorts until they cross an outer percentile buffer."""
    result = desired.copy()
    if buffer > 0:
        retain = ((previous > 0) & (percentiles >= 1 - fraction - buffer)) | (
            (previous < 0) & (percentiles <= fraction + buffer)
        )
        result = result.mask(retain, previous)
    return _balance_legs(result, pd.Series(0.5, index=result.index))


def _balance_legs(weights, half_gross):
    long = weights.clip(lower=0)
    short = -weights.clip(upper=0)
    def scale(leg):
        return leg.mul(half_gross / leg.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    return scale(long) - scale(short)


def smooth_target_weights(targets: pd.DataFrame, span: int) -> pd.DataFrame:
    return targets.ewm(span=span, adjust=False).mean() if span > 1 else targets.copy()


def _execute_targets(targets, returns, buffer_width, relative_to_gross, rebalance, tradable,
                     dollar_neutral=False, betas=None):
    if buffer_width < 0:
        raise ValueError("Buffer width must be nonnegative")
    desired = targets.fillna(0).to_numpy(float)
    changes = returns.reindex_like(targets).fillna(0).to_numpy(float)
    held = np.zeros_like(desired)
    trades = np.zeros_like(desired)
    drift = np.zeros(targets.shape[1])
    for t, target in enumerate(desired):
        if rebalance[t]:
            width = buffer_width * (np.abs(target).sum() if relative_to_gross else 1.0)
            held[t] = np.clip(drift, target - width, target + width) if width else target
        else:
            held[t] = drift
        if tradable is not None:
            held[t, ~tradable[t]] = 0
        if dollar_neutral or betas is not None:
            # The following bar must drift from the final constrained holdings.
            _neutralize_row(held[t], dollar_neutral, None if betas is None else betas[t])
        trades[t] = held[t] - drift
        denominator = 1 + held[t] @ changes[t]
        drift = held[t] * (1 + changes[t]) / denominator if denominator > 1e-12 else np.zeros_like(drift)
    return tuple(pd.DataFrame(a, index=targets.index, columns=targets.columns) for a in (held, trades))


def apply_trade_buffer(targets: pd.DataFrame, returns: pd.DataFrame, *, buffer_width: float,
                       relative_to_gross: bool = False, tradable: pd.DataFrame | None = None,
                       dollar_neutral: bool = False, betas: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return weights and signed trades, applying any mandatory constraints after buffering."""
    available = None if tradable is None else tradable.reindex_like(targets).fillna(False).to_numpy(bool)
    exposures = None if betas is None else betas.reindex_like(targets).to_numpy(float)
    return _execute_targets(targets, returns, buffer_width, relative_to_gross, np.ones(len(targets), bool),
                            available, dollar_neutral, exposures)


def _neutralize_row(row, dollar_neutral, beta):
    if beta is not None:
        row[~np.isfinite(beta)] = 0
    if dollar_neutral:
        long = row > 0
        short = row < 0
        positive, negative = row[long].sum(), -row[short].sum()
        if not positive or not negative:
            row[:] = 0
            return
        half = (positive + negative) / 2
        row[long] *= half / positive
        row[short] *= half / negative
    if beta is None:
        return
    active = row != 0
    if not active.any():
        return
    b = beta[active]
    if dollar_neutral:
        b = b - b.mean()
    if b @ b > 1e-24:
        row[active] -= b * ((row[active] @ b) / (b @ b))
    row[np.abs(row) < 1e-14] = 0


def project_neutral_weights(weights: pd.DataFrame, *, dollar_neutral: bool = False,
                            betas: pd.DataFrame | None = None, beta_neutral: bool = False,
                            benchmark: str = "BTCUSDT") -> pd.DataFrame:
    result = weights.fillna(0.0).astype(float)
    if beta_neutral:
        if betas is None:
            raise ValueError("Beta neutrality requires betas")
        exposures = betas.reindex_like(result).copy()
        if benchmark in result and benchmark not in betas:
            exposures[benchmark] = 1.0
    if not beta_neutral:
        if not dollar_neutral:
            return result
        both = result.gt(0).any(axis=1) & result.lt(0).any(axis=1)
        return _balance_legs(result, result.abs().sum(axis=1).where(both, 0) / 2)
    values = result.to_numpy(copy=True)
    for row, beta in zip(values, exposures.to_numpy(float)):
        _neutralize_row(row, dollar_neutral, beta)
    return pd.DataFrame(values, index=result.index, columns=result.columns)


def ex_ante_portfolio_vol(weights: pd.DataFrame, returns: pd.DataFrame, *, span: int = 30,
                          shrinkage: float = 0.25) -> pd.Series:
    """Recursive EW covariance. Missing observations contribute no innovation."""
    if span < 2 or not 0 <= shrinkage <= 1:
        raise ValueError("Require span >= 2 and shrinkage in [0, 1]")
    alpha = 2 / (span + 1)
    n = weights.shape[1]
    mean = np.full(n, np.nan)
    cov = np.zeros((n, n))
    variance = np.zeros(len(weights))
    for t, (w, r) in enumerate(zip(weights.fillna(0).to_numpy(float), returns.reindex_like(weights).to_numpy(float))):
        observed = np.isfinite(r)
        first = observed & np.isnan(mean)
        mean[first] = r[first]
        delta = np.where(observed, r - mean, 0)
        mean += alpha * delta
        decay = np.where(observed, np.sqrt(1 - alpha), 1.0)
        cov *= np.outer(decay, decay)
        cov += alpha * (1 - alpha) * np.outer(delta, delta)
        variance[t] = (1 - shrinkage) * (w @ cov @ w) + shrinkage * ((w ** 2) @ cov.diagonal())
    return pd.Series(np.sqrt(365 * variance.clip(min=0)), index=weights.index)


def _risk_budgets(raw: pd.DataFrame, cap: float) -> pd.DataFrame:
    """Redistribute excess allocations pro rata among uncapped active names."""
    values = raw.to_numpy(float)
    magnitude = np.abs(values)
    free = magnitude > 0
    effective = np.maximum(cap, 1.0 / np.maximum(1, free.sum(axis=1)))
    result = np.zeros_like(magnitude)
    remaining = np.ones(len(raw))
    for _ in range(raw.shape[1]):
        denominator = (magnitude * free).sum(axis=1)
        scale = np.divide(remaining, denominator, out=np.zeros_like(remaining), where=denominator > 0)
        proposal = magnitude * scale[:, None]
        over = free & (proposal > effective[:, None] + 1e-12)
        if not over.any():
            result[free] = proposal[free]
            break
        result[over] = np.broadcast_to(effective[:, None], result.shape)[over]
        free[over] = False
        remaining = 1 - result.sum(axis=1)
    return pd.DataFrame(np.sign(values) * result, index=raw.index, columns=raw.columns)


def risk_target_weights(
    raw_weights: pd.DataFrame,
    asset_volatility: pd.DataFrame,
    config: RiskConfig,
    *,
    asset_returns: pd.DataFrame | None = None,
    portfolio_volatility_lookback: int = 90,
    min_asset_volatility: float = 0.0,
    conviction_scaling: bool = False,
    dollar_neutral: bool = False,
    beta_neutral: bool = False,
    betas: pd.DataFrame | None = None,
    tradable: pd.DataFrame | None = None,
    vol_mode: str = "preliminary",
) -> pd.DataFrame:
    """Allocate capped risk budgets, target ex-ante volatility, then cap gross notional."""
    clean = raw_weights.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    volatility = asset_volatility.reindex_like(clean).clip(lower=max(min_asset_volatility, config.min_asset_volatility))
    clean = clean.where(np.isfinite(volatility) & volatility.gt(0), 0.0)
    if tradable is not None:
        clean = clean.where(tradable.reindex_like(clean).fillna(False), 0.0)
    cap = config.single_ticker_risk_cap
    conviction = conviction_scaling or config.conviction_scaling
    risk_units = clean.clip(-1, 1) * cap if conviction else _risk_budgets(clean, cap)
    inverse_vol = risk_units.div(volatility.replace(0, np.nan)).fillna(0)
    beta_neutral = beta_neutral or config.beta_neutral_after_vol
    if beta_neutral and betas is None and asset_returns is not None:
        from .signals import rolling_betas
        betas = rolling_betas(asset_returns, lookback=portfolio_volatility_lookback)
    inverse_vol = project_neutral_weights(
        inverse_vol, dollar_neutral=dollar_neutral or config.dollar_neutral_after_vol,
        beta_neutral=beta_neutral, betas=betas,
    )
    if vol_mode not in {"preliminary", "ewma_cov"}:
        raise ValueError(f"Unsupported vol_mode: {vol_mode}")
    if vol_mode == "ewma_cov":
        if asset_returns is None:
            raise ValueError("EWMA covariance requires asset returns")
        predicted_vol = ex_ante_portfolio_vol(inverse_vol, asset_returns, span=portfolio_volatility_lookback)
    elif asset_returns is None:
        predicted_vol = ((inverse_vol * volatility) ** 2).sum(axis=1).pow(0.5)
    else:
        aligned_returns = asset_returns.reindex_like(inverse_vol).fillna(0.0)
        preliminary_return = (inverse_vol.shift(1).fillna(0.0) * aligned_returns).sum(axis=1)
        predicted_vol = preliminary_return.rolling(
            portfolio_volatility_lookback, min_periods=portfolio_volatility_lookback
        ).std() * np.sqrt(365)
    if conviction:
        # Never lever a partial risk budget back to full exposure.
        predicted_vol = predicted_vol.clip(lower=1.0)
    scaled = inverse_vol.mul(
        float(config.annual_volatility_target) / predicted_vol.replace(0.0, np.nan), axis=0
    ).fillna(0.0)
    gross = scaled.abs().sum(axis=1)
    factor = (float(config.gross_leverage_cap) / gross.replace(0.0, np.nan)).clip(upper=1.0).fillna(0.0)
    return scaled.mul(factor, axis=0)


def simulate_portfolio(
    prices: pd.DataFrame,
    target_weights: pd.DataFrame,
    config: RiskConfig,
    *,
    funding_cashflows_usd: pd.Series | None = None,
    tradable: pd.DataFrame | None = None,
    open_prices: pd.DataFrame | None = None,
    same_coeff: pd.DataFrame | None = None,
    midnight_coeff: pd.DataFrame | None = None,
) -> SimulationResult:
    """Shared causal daily simulator for every sleeve and benchmark."""
    prices = prices.sort_index().astype(float)
    targets = target_weights.reindex(index=prices.index, columns=prices.columns).fillna(0.0)
    if config.activation not in {"next_open", "next_close"}:
        raise ValueError("activation must be next_open or next_close")
    delay = 1 if config.activation == "next_open" else 2
    mask = rebalance_mask(prices.index, config.rebalance).shift(delay, fill_value=False)
    targets = smooth_target_weights(targets, config.target_ema_span).shift(delay).fillna(0)
    execution_prices = prices.shift(1)
    returns = prices.pct_change(fill_method=None)
    if open_prices is not None and config.activation == "next_open":
        execution_prices = open_prices.reindex_like(prices)
        returns = execution_prices.shift(-1).div(execution_prices).sub(1)
    available = None if tradable is None else tradable.reindex_like(prices).fillna(False).to_numpy(bool)
    held, trades = _execute_targets(targets, returns, config.trade_buffer_width, False, mask.to_numpy(), available)
    gross = (held * returns).sum(axis=1)
    if open_prices is not None and config.activation == "next_open":
        gross = gross.mask(returns.isna().all(axis=1))
    turnover = trades.abs().sum(axis=1)
    blended_fee = config.taker_share * config.taker_fee + (1.0 - config.taker_share) * config.maker_fee
    fees = turnover * blended_fee
    slippage = turnover * config.slippage_bps / 10_000.0
    funding_return = pd.Series(0.0, index=prices.index)
    if same_coeff is not None:
        funding_return += (held * same_coeff.reindex_like(held)).sum(axis=1)
    if midnight_coeff is not None:
        funding_return += (held.shift(1) * midnight_coeff.reindex_like(held)).sum(axis=1)
    net = gross - fees - slippage + funding_return
    cash = pd.Series(0.0, index=prices.index) if funding_cashflows_usd is None else funding_cashflows_usd.reindex(prices.index).fillna(0)
    balances = np.empty(len(prices))
    balance = config.portfolio_value
    for t, (ret, flow) in enumerate(zip(net, cash)):
        if np.isfinite(ret):
            balance = balance * (1 + ret) + flow
        balances[t] = balance
    equity = pd.Series(balances, index=prices.index)
    previous = equity.shift(1).fillna(config.portfolio_value)
    funding_cashflow = funding_return * previous + cash
    cash_return = cash / previous.replace(0, np.nan)
    funding_return += cash_return
    net += cash_return
    positions = held.mul(previous, axis=0).div(execution_prices).where(held.ne(0), 0)
    return SimulationResult(
        positions=positions, weights=held, gross_returns=gross, fees=fees, slippage=slippage,
        funding_cashflow=funding_cashflow, net_returns=net, equity=equity,
        turnover=turnover, metrics=performance_metrics(net, turnover[net.notna()], funding_return[net.notna()]),
    )


def performance_metrics(net_returns: pd.Series, turnover: pd.Series, funding_returns: pd.Series) -> dict[str, float]:
    clean = net_returns.dropna()
    annual_return = float(clean.mean() * 365) if len(clean) else np.nan
    annual_vol = float(clean.std() * np.sqrt(365)) if len(clean) > 1 else np.nan
    sharpe = annual_return / annual_vol if annual_vol and np.isfinite(annual_vol) else np.nan
    cumulative = (1.0 + clean).cumprod()
    drawdown = cumulative / cumulative.cummax() - 1.0 if not cumulative.empty else pd.Series(dtype=float)
    return {
        "annual_return": annual_return,
        "annual_volatility": annual_vol,
        "net_sharpe": float(sharpe),
        "max_drawdown": float(drawdown.min()) if not drawdown.empty else np.nan,
        "annual_turnover": float(turnover.mean() * 365),
        "funding_return": float(funding_returns.sum()),
    }


def benchmark_weights(prices: pd.DataFrame, kind: str, fdv: pd.DataFrame | None = None) -> pd.DataFrame:
    available = prices.notna().astype(float)
    if kind == "btc_buy_hold":
        result = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
        if "BTCUSDT" not in result:
            raise KeyError("BTCUSDT is required for the BTC benchmark")
        result["BTCUSDT"] = available["BTCUSDT"]
        return result
    if kind == "equal_weight":
        return available.div(available.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)
    if kind == "fdv_weight":
        if fdv is None:
            raise ValueError("fdv is required for fdv_weight")
        eligible_fdv = fdv.reindex_like(prices).where(available.astype(bool))
        return eligible_fdv.div(eligible_fdv.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)
    if kind == "no_skill":
        signs = pd.DataFrame(
            np.where(np.indices(prices.shape)[1] % 2 == 0, 1.0, -1.0),
            index=prices.index, columns=prices.columns,
        ) * available
        return signs.div(signs.abs().sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)
    raise ValueError(f"Unsupported benchmark: {kind}")
