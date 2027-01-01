"""Read-only Strategy A reporting. Weights and returns are fractions, *_pct are percentages.

Decision rows are indexed by signal close. Ledger rows are indexed by the execution
open, one day later. Treat cached reports as immutable, copying before presentation.
"""
from __future__ import annotations

from collections import OrderedDict
from functools import cached_property, wraps
from threading import RLock

import numpy as np
import pandas as pd

from momo_bot.research import carver_v4 as v
from momo_bot.xsec20 import (
    HORIZONS, PORTFOLIO_VALUE, SLIPPAGE_BPS, XSec20Service, XSecSnapshot, annual_metrics,
    get_xsec20_service, horizon_panels, normalize_symbol, research_periods,
)

YEAR = np.sqrt(365)
_SECTORS = {"l1": "L1", "eth_beta": "ETH Beta", "sol_beta": "SOL Beta", "meme": "Meme"}
_INSTANCES = OrderedDict()
_LOCK = RLock()


def get_analytics(snapshot: XSecSnapshot) -> SnapshotAnalytics:
    """Retain only the two most recently queried snapshots, keyed by identity."""
    with _LOCK:
        key = id(snapshot)
        if key not in _INSTANCES:
            _INSTANCES[key] = SnapshotAnalytics(snapshot)
            if len(_INSTANCES) > 2:
                _INSTANCES.popitem(last=False)
        _INSTANCES.move_to_end(key)
        return _INSTANCES[key]


def _memo(method):
    @wraps(method)
    def report(self, *args, **kwargs):
        key = (method.__name__, args, tuple(sorted(kwargs.items())))
        with self._lock:
            if key not in self._reports:
                self._reports[key] = method(self, *args, **kwargs)
                if len(self._reports) > 128:
                    self._reports.popitem(last=False)
            self._reports.move_to_end(key)
            return self._reports[key]
    return report


def _window(frame, days):
    if days is None or frame.empty:
        return frame
    if days < 1:
        raise ValueError("Expected a positive lookback")
    return frame.loc[frame.index[-1] - pd.Timedelta(days=days - 1):]


def _side(x):
    return "LONG" if x > 1e-10 else "SHORT" if x < -1e-10 else "FLAT"


def _stats(series):
    metrics = annual_metrics(series)
    metrics["ann_vol"] = metrics["annual_volatility"]
    return metrics


def _corr(a, b):
    if a.std() > 1e-14 and b.std() > 1e-14:
        return a.corr(b)
    return np.nan


def _shares(frame, portfolio):
    """Marginal share of portfolio variance, allowing negative contributions."""
    net = portfolio.reindex(frame.index)
    centered = net - net.mean()
    denom = centered.pow(2).sum()
    if denom <= 1e-24:
        return pd.Series(np.nan, index=frame.columns)
    return frame.fillna(0).mul(centered, axis=0).sum() / denom


def _exposure(weights):
    return dict(gross=weights.abs().sum(), net=weights.sum(), long=weights.clip(lower=0).sum(),
                short=weights.clip(upper=0).sum())


class SnapshotAnalytics:
    def __init__(self, snapshot: XSecSnapshot):
        self.snapshot = snapshot
        self.manifest = snapshot.manifest
        self.base = self.manifest.get("portfolio_value", PORTFOLIO_VALUE)
        self.history = snapshot.ticker_history
        self.latest = snapshot.latest
        self.portfolio = snapshot.portfolio
        self._lock = RLock()
        self._reports = OrderedDict()

    @cached_property
    def _net(self):
        net = self.portfolio.net_return.copy()
        if self.manifest.get("incomplete_final_open") and len(net):
            net.iloc[-1] = np.nan
        return net

    @cached_property
    def _diagnostics(self):
        panel = self.snapshot.diagnostics.get("horizon_diagnostics")
        if panel is not None and panel.index.equals(self.history.index):
            return panel
        # Legacy caches have prices but lack exact PIT membership and fee history.
        close = self._wide("price")
        active = close.notna()
        sigma = v.compute_blended_volatility(close.pct_change(fill_method=None), active)
        rates = pd.Series(self.manifest.get("taker_rates", {}), dtype=float).reindex(close.columns).fillna(.0005)
        eligible = v.compute_rule_eligibility(close, sigma, "breakout", fee_rate=rates, active_pit=active)
        panels = horizon_panels(close, sigma * YEAR, active, rates, v.compute_breakout_forecasts(close), eligible)
        rows = close.index.get_indexer(self.history.index.get_level_values("timestamp"))
        cols = close.columns.get_indexer(self.history.index.get_level_values("symbol"))
        panel = pd.DataFrame({k: x.to_numpy()[rows, cols] for k, x in panels.items()}, index=self.history.index)
        panel["unbuffered_target"] = self.history.get("unbuffered_target_weight", self.history.target_weight)
        panel["buffer_half_width"] = self.history.target_weight.abs().groupby(level=0).transform(
            "mean") * self.manifest.get("final_buffer_frac", .1)
        return panel

    @cached_property
    def _layout(self):
        # Reuse sparse PIT coordinates instead of sorting the same MultiIndex
        # separately for every forecast, eligibility flag and ledger component.
        index = self.history.index.remove_unused_levels()
        dates, symbols = index.levels
        if not dates.is_monotonic_increasing or not symbols.is_monotonic_increasing:
            dates, symbols = dates.sort_values(), symbols.sort_values()
            return dates, symbols, (dates.get_indexer(index.get_level_values(0)),
                                    symbols.get_indexer(index.get_level_values(1)))
        return dates, symbols, tuple(index.codes)

    @_memo
    def _wide(self, key):
        source = self.history if key in self.history else self._diagnostics
        dates, symbols, coordinates = self._layout
        data = source[key].to_numpy()
        values = (np.zeros((len(dates), len(symbols)), dtype=bool) if data.dtype == bool else
                  np.full((len(dates), len(symbols)), np.nan, dtype=np.result_type(data, np.float32)))
        values[coordinates] = data
        return pd.DataFrame(values, index=dates, columns=symbols)

    @cached_property
    def _returns(self):
        if "execution_return" in self._diagnostics:
            values = self._wide("execution_return")
        else:
            prices = self._wide("exec_price_0100" if "exec_price_0100" in self.history else "price")
            values = prices.shift(-1) / prices.where(prices > 0) - 1
        return values.where(self._net.notna(), axis=0)

    @cached_property
    def _sector_map(self):
        service = get_xsec20_service()
        if self.snapshot.source_root is not None and service.root != self.snapshot.source_root:
            service = XSec20Service(root=self.snapshot.source_root)
        result = {}
        for key, label in _SECTORS.items():
            result.update(dict.fromkeys(service.sector_symbols(key), label))
        return result

    @_memo
    def standalone_sharpe(self, days: int | None = None) -> pd.Series:
        panel = _window(self._wide("standalone_return").where(self._net.notna(), axis=0), days)
        data = panel.to_numpy(dtype=float)
        valid = np.isfinite(data)
        count = valid.sum(axis=0)
        values = np.where(valid, data, 0.)
        mean = values.sum(axis=0) / count.clip(min=1)
        var = np.where(valid, (values - mean) ** 2, 0.).sum(axis=0) / (count - 1).clip(min=1)
        varying = np.max(values, axis=0, initial=-np.inf, where=valid) > np.min(
            values, axis=0, initial=np.inf, where=valid)
        scores = np.divide(mean * YEAR, np.sqrt(var), out=np.full_like(mean, np.nan),
                           where=(count >= 30) & (var > 0) & varying)
        return pd.Series(scores, panel.columns, name="standalone_sr")

    @_memo
    def ticker_summary(self, symbol, days):
        history = _window(self.snapshot.ticker(symbol), days)
        if not history.price.notna().any():
            return None
        settled = history.contribution.where(self._net.notna())
        row = history.iloc[-1]
        return dict(standalone_sr=self.standalone_sharpe(days).get(symbol), target_weight=row.target_weight,
                    forecast=row.ts_forecast, rank=row["rank"], contribution=settled.sum(min_count=1))

    @_memo
    def _ticker_panel(self, symbol):
        history = self.snapshot.ticker(symbol)
        idx = pd.MultiIndex.from_arrays([history.index, np.repeat(symbol, len(history))])
        panel = self._diagnostics.reindex(idx)
        panel.index = history.index
        return history.join(panel)

    def _horizons(self, frame):
        row = frame.iloc[-1]
        history = int(row.history_days)
        result = []
        for h in HORIZONS:
            series = frame[f"fc_{h}"].dropna()
            flips = series.index[np.flatnonzero(np.diff(np.sign(series.to_numpy()))) + 1]
            age = (frame.index[-1] - flips[-1]).days if len(flips) else None
            forecast, cost = row[f"fc_{h}"], row[f"cost_sr_{h}"]
            eligible = bool(row[f"el_{h}"])
            reason = ("ok" if eligible else f"history < {h}" if history < h else
                      "cost drag > 0.13" if cost > .13 else "inactive" if not row.active else "cost unavailable")
            result.append(dict(horizon=h, required_days=h, history_days=history, forecast=forecast,
                               direction=_side(forecast), cost_sr=cost, max_cost_sr=.13, eligible=eligible,
                               ineligible_reason=reason, status_reason=reason, recent_flip_days=age))
        return result

    @_memo
    def decision_weights(self, day):
        """Signal-close rows describe the trade at the following execution open."""
        state = self.history.xs(day)
        diag = self._diagnostics.xs(day)
        raw = diag.unbuffered_target
        if "drifted_prior_weight" in diag:
            drift = diag.drifted_prior_weight
        else:
            # Legacy panels can estimate drift only where execution returns exist.
            returns = (state["execution_return"] if "execution_return" in state
                       else self._returns.loc[day].reindex(state.index)).fillna(0.)
            held = state.held_weight
            drift = held * (1 + returns) / (1 + held @ returns)
        if "buffer_suppressed" in diag:
            suppressed = diag.buffer_suppressed
        else:
            suppressed = (raw - drift).abs().gt(1e-10) & (state.target_weight - drift).abs().le(1e-10)
        return pd.DataFrame(dict(drifted_prior_weight=drift, buffer_suppressed=suppressed,
                                 unbuffered_target_weight=raw, ts_raw_weight=diag.get(
                                     "ts_unbuffered_weight", raw - state.xs_weight)))

    @_memo
    def why_ticker(self, symbol: str, as_of: pd.Timestamp | None = None) -> dict:
        symbol = normalize_symbol(symbol)
        frame = self._ticker_panel(symbol)
        if as_of is not None:
            frame = frame.loc[:pd.Timestamp(as_of)]
        if frame.empty:
            raise ValueError(f"No {symbol} history through {as_of}")
        day, row = frame.index[-1], frame.iloc[-1]
        cross = self.history.xs(day)
        active = self._diagnostics.xs(day).active
        forecasts = cross.ts_forecast[active].dropna()
        target, held, raw = row.target_weight, row.held_weight, row.unbuffered_target
        ts, xs, forecast = row.ts_weight, row.xs_weight, row.ts_forecast
        side, trend = _side(target), _side(forecast)
        opposing = trend != "FLAT" and _side(xs) not in (trend, "FLAT")
        reversed_target = trend != "FLAT" and side not in ("FLAT", trend)
        aligned = _side(ts) == _side(xs) != "FLAT"
        dominant = ("Flat" if side == "FLAT" else "Aligned" if aligned else "XS" if abs(xs) > abs(ts) else "TS")
        decision = self.decision_weights(day).loc[symbol]
        suppressed = bool(decision.buffer_suppressed)
        cap = bool(cross.target_weight.abs().sum() >= self.manifest.get("gross_cap", 3.) - 1e-8)
        coin = symbol.removesuffix("USDT")
        if side == "FLAT":
            reason = "The sleeves offset or have no active exposure."
        elif dominant == "XS" and opposing:
            sign = "negative" if forecast < 0 else "positive"
            reason = f"The XS weight ({xs:+.2%}) outweighs the {sign} TS trend (TS weight {ts:+.2%})."
        elif aligned:
            reason = f"Trend ({ts:+.2%}) and relative strength ({xs:+.2%}) agree."
        else:
            reason = f"{dominant} dominates after netting TS ({ts:+.2%}) and XS ({xs:+.2%})."
        if suppressed:
            reason += " The target stays within the no-trade band."
        horizons = self._horizons(frame)
        return dict(symbol=symbol, coin=coin, date=day, price=row.price, side=side,
                    ts_forecast=forecast, ts_weight=ts, xs_universe_mean=forecasts.mean(),
                    xs_signal=row.xsec_signal, xs_percentile=row["rank"], xs_weight=xs,
                    prev_held_weight=held, unbuffered_target_weight=raw, target_weight=target,
                    ts_raw_weight=decision.ts_raw_weight, drifted_prior_weight=decision.drifted_prior_weight,
                    target_notional=target * self.base, prev_notional=held * self.base,
                    annual_vol=row.annual_vol, buffer_half_width=row.buffer_half_width,
                    buffer_suppressed=suppressed, buffer_delta=target-raw, gross_cap_binding=cap,
                    conflict=opposing or reversed_target, dominant_sleeve=dominant, fdm=row.fdm,
                    eligible_horizons_count=sum(x["eligible"] for x in horizons), horizons=horizons,
                    explanation=f"{coin} is {side} at {target:+.2%}. {reason}", universe_forecasts=forecasts)

    @_memo
    def speeds_ticker(self, symbol: str, lookback_days: int = 120) -> dict:
        symbol = normalize_symbol(symbol)
        panel = self._ticker_panel(symbol)
        horizons = self._horizons(panel)
        forecast = panel.ts_forecast.iloc[-1]
        signals = [h["direction"] == _side(forecast) for h in horizons if h["eligible"] and np.isfinite(h["forecast"])]
        columns = [f"fc_{h}" for h in HORIZONS] + ["ts_forecast"]
        history = _window(panel[columns], lookback_days).rename(columns={"ts_forecast": "combined"})
        return dict(symbol=symbol, horizons=horizons, forecast=forecast, fdm=panel.fdm.iloc[-1],
                    agreement_pct=np.mean(signals) * 100 if signals else np.nan, history_df=history,
                    recent_changes=[h for h in horizons if h["recent_flip_days"] is not None and h["recent_flip_days"] < 14])

    @_memo
    def eligibility_ticker(self, symbol: str) -> dict:
        data = self.speeds_ticker(symbol)
        return dict(symbol=data["symbol"], horizons=data["horizons"], fdm=data["fdm"],
                    active_count=sum(x["eligible"] for x in data["horizons"]))

    @_memo
    def eligibility_universe(self) -> dict:
        panel = self._diagnostics.xs(self.history.index[-1][0])
        counts, history, cost = {}, {}, {}
        for h in HORIZONS:
            counts[h] = int(panel[f"el_{h}"].sum())
            history[h] = panel.index[panel.history_days < h].tolist()
            cost[h] = panel.index[(panel.history_days >= h) & (panel[f"cost_sr_{h}"] > .13)].tolist()
        return dict(counts=counts, history_gated=history, cost_gated=cost, avg_fdm=panel.fdm.mean(),
                    universe_size=len(panel))

    @_memo
    def conflicts(self, limit: int = 15) -> dict:
        frame = self.latest[["ts_forecast", "xs_weight", "ts_weight", "target_weight"]].reset_index()
        ts, xs, net = frame.ts_forecast, frame.xs_weight, frame.target_weight
        disagree, reverse = ts * xs < 0, ts * net < 0
        frame["conflict_type"] = np.select([reverse, disagree], ["Target reversal", "TS vs XS"], default="Aligned")
        frame["target_opposes_trend"] = reverse
        frame["gap"] = (xs - frame.ts_weight).abs()
        top = frame[disagree | reverse].sort_values(["gap", "target_weight"], key=abs, ascending=False).head(limit)
        return dict(total_conflicts=int((disagree | reverse).sum()), ts_neg_target_pos=int((reverse & (ts < 0)).sum()),
                    ts_pos_target_neg=int((reverse & (ts > 0)).sum()), ts_neg_xs_pos=int((disagree & (ts < 0)).sum()),
                    ts_pos_xs_neg=int((disagree & (ts > 0)).sum()), top=top, scatter=frame)

    @cached_property
    def _speed_series(self):
        """Equal capital per eligible coin, signal / 10 scaled by inverse vol.

        These directional portfolios are diagnostic. Composite and leave-one-out
        returns use the same equal-sleeve convention, before XS or net buffering.
        """
        returns = self._returns
        fwd = returns.fillna(0).to_numpy()
        annual = self._wide("annual_vol").to_numpy()
        rates = pd.Series(self.manifest.get("taker_rates", {}), dtype=float).reindex(returns.columns).fillna(.0005)
        costs = rates.to_numpy() + self.manifest.get("slippage_bps", SLIPPAGE_BPS) / 1e4
        series = {}
        for h in HORIZONS:
            fc = self._wide(f"fc_{h}").to_numpy()
            active = self._wide(f"el_{h}").eq(True).to_numpy() & np.isfinite(fc) & (annual > 0)
            sized = np.divide(fc * self.manifest.get("target_vol", .25) / 10, annual,
                              out=np.zeros_like(annual), where=active)
            cap = self.manifest.get("gross_cap", 3.)
            weights = np.zeros_like(sized)
            weights[1:] = np.clip(sized[:-1], -cap, cap) / active[:-1].sum(axis=1, keepdims=True).clip(min=1)
            gross = (weights * fwd).sum(axis=1)
            trades = weights.copy()
            trades[1:] -= weights[:-1] * (1 + fwd[:-1]) / (1 + gross[:-1, None])
            traded = np.abs(trades)
            cost = (traded * costs).sum(axis=1)
            frame = pd.DataFrame(dict(net=gross - cost, turnover=traded.sum(axis=1),
                                      cost=cost, gross_weight=np.abs(weights).sum(axis=1)), index=returns.index)
            valid = pd.Series(active.any(axis=1), returns.index).shift(fill_value=False)
            series[h] = frame.where((valid | frame.turnover.gt(0)) & self._net.notna(), axis=0)
        return series

    @_memo
    def speeds_performance(self, days: int | None = None) -> dict:
        windows = {h: _window(frame, days) for h, frame in self._speed_series.items()}
        net = pd.DataFrame({h: frame.net for h, frame in windows.items()})
        common = net.dropna()
        composite = _stats(common.mean(axis=1))["sharpe"]
        rows = []
        for h, window in windows.items():
            stats = _stats(window.net)
            n = window.net.count()
            growth = 1 + stats["cumulative_return"]
            turnover = window.turnover.mean()
            without = _stats(common.drop(columns=h).mean(axis=1))["sharpe"]
            rows.append(dict(horizon=h, observations=n, standalone_sharpe=stats["sharpe"],
                             cagr=growth ** (365 / n) - 1 if n and growth > 0 else np.nan,
                             max_drawdown=stats["max_drawdown"], annual_turnover=turnover * 365,
                             cost_drag_ann=window.cost.mean() * 365,
                             avg_holding_days=2 * window.gross_weight.mean() / turnover if turnover > 0 else np.nan,
                             marginal_sharpe_delta=composite - without))
        return dict(horizons=rows, correlation_matrix=net.corr(), composite_sharpe=composite,
                    composite_observations=len(common), daily_returns=net)

    @cached_property
    def _pair_returns(self):
        pairs = self.snapshot.isolated_pairs
        if pairs is None or pairs.empty:
            return pd.DataFrame(index=self.portfolio.index)
        if "net_return" in pairs:
            return pairs.pivot(index="timestamp", columns="pair", values="net_return").where(self._net.notna(), axis=0)
        result = {}
        for name, frame in pairs.groupby("pair"):
            frame = frame.set_index("timestamp").sort_index()
            alt = frame.alt_symbol.iloc[-1]
            legs = self._returns.reindex(columns=[alt, "BTCUSDT"])
            result[name] = (frame.alt_weight.shift() * legs[alt] + frame.btc_weight.shift() * legs.BTCUSDT)
        return pd.DataFrame(result)

    @cached_property
    def _sleeves(self):
        p = self.portfolio
        pairs = self.snapshot.isolated_pairs
        pair_total = (pairs.groupby("timestamp").sleeve_net_return.first()
                      if pairs is not None and "sleeve_net_return" in pairs
                      else self._pair_returns.sum(axis=1, min_count=1))
        return pd.DataFrame({"TS": p.sleeve_ts_return, "XS": p.sleeve_xs_return, "Netted Total": self._net,
                             "Isolated Pairs": pair_total}).where(
                                 self._net.notna(), axis=0)

    def _strategy_breakdown(self, index):
        sleeve = self._sleeves.reindex(index)
        p = self.portfolio.reindex(index)
        funding = p.get("funding", pd.Series(0., index=index))
        costs = (sleeve["Netted Total"] - sleeve.TS - sleeve.XS - funding)
        return pd.Series({"TS gross": sleeve.TS.sum(), "XS gross": sleeve.XS.sum(),
                          "Costs & Slippage": costs.sum(), "Funding": funding.sum(),
                          "Netted Total": sleeve["Netted Total"].sum(),
                          "Isolated Pairs (separate)": sleeve["Isolated Pairs"].sum(min_count=1)})

    @staticmethod
    def _drawdown(net):
        if net.empty:
            return {}, net
        equity = (1 + net).cumprod()
        dd = equity / equity.cummax().clip(lower=1) - 1
        current = dd.iloc[-1] < -.02
        trough = dd.index[-1] if current else dd.idxmin()
        past = equity.loc[:trough]
        peak = past.iloc[::-1].idxmax() if past.max() >= 1 else net.index[0] - pd.Timedelta(days=1)
        return dict(peak_date=peak, trough_date=trough, drawdown_pct=100 * dd.loc[trough],
                    current=bool(current)), past.loc[past.index > peak]

    @_memo
    def attribution(self, mode: str = "summary", target: str | None = None, days: int | None = 30) -> dict:
        if mode not in {"summary", "ticker", "sector", "strategy", "single_ticker", "drawdown"}:
            raise ValueError(f"Unknown attribution mode {mode}")
        net = _window(self._net, days).dropna()
        drawdown = {}
        if mode == "drawdown":
            drawdown, span = self._drawdown(net)
            net = net.reindex(span.index)
        idx = net.index
        contrib = self._wide("contribution").reindex(idx)
        held = self._wide("held_weight").reindex(idx)
        def component(key):
            if key in self._diagnostics:
                return self._wide(key).reindex(idx).sum()
            return pd.Series(np.nan, index=contrib.columns)

        total = contrib.sum()
        table = pd.DataFrame(dict(portfolio_contribution=total, contribution_usd=total * self.base,
                                  risk_contribution_pct=100 * _shares(contrib, net), avg_abs_weight=held.abs().mean(),
                                  cost_drag=component("cost_contrib"), funding_pnl=component("funding_contrib"),
                                  standalone_sr=self.standalone_sharpe(days).reindex(total.index),
                                  sector=total.index.map(lambda name: self._sector_map.get(name, "Other"))))
        table = table.loc[held.notna().any()].sort_values("portfolio_contribution", ascending=False)
        sectors = table.drop(columns="standalone_sr").groupby("sector").sum(min_count=1)
        result = dict(mode=mode, observations=len(idx), tickers=table, sectors=sectors,
                      strategy=self._strategy_breakdown(idx), top_contributors=table.head(10),
                      top_detractors=table.tail(10).iloc[::-1], **drawdown)
        if mode == "drawdown":
            result.update(top_losers=table[table.portfolio_contribution < 0].tail(10).iloc[::-1],
                          top_cushioning=table[table.portfolio_contribution > 0].head(10))
        if mode == "single_ticker":
            if not target:
                raise ValueError("A ticker is required")
            name = normalize_symbol(target)
            if name not in table.index:
                raise ValueError(f"No observations for {name} in the selected period")
            alone = self._wide("standalone_return")[name].reindex(idx)
            result.update(symbol=name, summary=table.loc[name].to_dict(),
                          series=pd.DataFrame({"portfolio_contribution": contrib[name].cumsum(),
                                               "standalone_return": (1 + alone).cumprod() - 1}))
        return result

    @staticmethod
    def _mean_correlation(returns):
        """Exact mean off-diagonal correlation on complete 30-day histories.

        Standardize each window and use var(sum(z)) = N + N*(N-1)*rho.
        Block the fixed-width windows to bound temporary memory.
        """
        result = pd.Series(np.nan, index=returns.index)
        if len(returns) < 30:
            return result
        windows = np.lib.stride_tricks.sliding_window_view(returns.to_numpy(), 30, axis=0)
        for start in range(0, len(windows), 64):
            block = windows[start:start+64]
            centered = block - block.mean(axis=-1, keepdims=True)
            norm = np.sqrt((centered ** 2).sum(axis=-1))
            valid = norm > 1e-14
            n = valid.sum(axis=1)
            z = np.divide(centered, norm[..., None], out=np.zeros_like(centered), where=valid[..., None])
            variance = (z.sum(axis=1) ** 2).sum(axis=1)
            result.iloc[start+29:start+29+len(n)] = np.divide(
                variance - n, n * (n-1), out=np.full(len(n), np.nan), where=n > 1).clip(-1, 1)
        return result

    @cached_property
    def _regimes(self):
        active = self._wide("active").eq(True)
        fc = self._wide("ts_forecast").where(active)
        quartiles = fc.quantile([.25, .75], axis=1)
        history = pd.DataFrame(dict(direction=fc.mean(axis=1),
                                    breadth=fc.gt(0).sum(axis=1) * 100 / fc.count(axis=1).replace(0, np.nan),
                                    dispersion=quartiles.loc[.75] - quartiles.loc[.25],
                                    correlation=self._mean_correlation(self._wide("price").pct_change(
                                        fill_method=None).where(active)),
                                    volatility=self._wide("annual_vol").where(active).median(axis=1)))
        for field in list(history):
            history[field + "_percentile"] = history[field].expanding().rank(pct=True) * 100
        # Bucket by yesterday's close, before the corresponding open-to-open return.
        prior = history.shift()
        direction = prior.direction
        masks = {"Direction < -5": direction < -5, "Direction -5 to +5": direction.between(-5, 5),
                 "Direction > +5": direction > 5}
        for key in ("dispersion", "correlation", "volatility"):
            pct = prior[key + "_percentile"]
            masks[f"Low {key}"] = pct <= 50
            masks[f"High {key}"] = pct > 50
        rows = []
        for label, mask in masks.items():
            sample = self._sleeves.loc[mask, ["TS", "XS", "Netted Total"]].dropna()
            row = dict(bucket=label, n=len(sample))
            for key, name in zip(("ts", "xs", "net"), sample.columns):
                stats = _stats(sample[name])
                row[key+"_sharpe"] = stats["sharpe"]
                row[key+"_annual_return"] = stats["annual_return"]
            rows.append(row)
        return history, pd.DataFrame(rows)

    @_memo
    def regime(self, days: int = 90) -> dict:
        history, performance = self._regimes
        current = history.iloc[-1].to_dict()
        d, b, disp = (current[k] for k in ("direction", "breadth", "dispersion_percentile"))
        current["classification"] = " / ".join([
            "Unknown" if pd.isna(d) else "Bearish" if d < -5 else "Bullish" if d > 5 else "Neutral",
            "Unknown" if pd.isna(b) else "Narrow" if b < 40 else "Broad" if b > 60 else "Mixed",
            "Unknown" if pd.isna(disp) else "High Dispersion" if disp > 50 else "Low Dispersion"])
        return dict(current=current, history=_window(history, days), bucket_performance=performance)

    @_memo
    def sleeves_diagnostics(self, days: int | None = None) -> dict:
        sleeves = _window(self._sleeves, days).dropna(subset=["Netted Total"])
        corr = _corr(sleeves.TS, sleeves.XS)
        rolling = sleeves.TS.rolling(60).corr(sleeves.XS)
        rolling = rolling.where((sleeves.TS.rolling(60).std() > 1e-14) & (sleeves.XS.rolling(60).std() > 1e-14))
        weights = {"TS": self.latest.ts_weight, "XS": self.latest.xs_weight, "Netted Total": self.latest.target_weight,
                   "Isolated Pairs": pd.Series(dtype=float)}
        pairs = self.snapshot.isolated_pairs
        if pairs is not None and not pairs.empty:
            last = pairs.loc[pairs.timestamp == pairs.timestamp.max()]
            weights["Isolated Pairs"] = pd.Series([*last.alt_weight, last.btc_weight.sum()])
        stats = {k: dict(**_stats(sleeves[k]), **_exposure(weights[k])) for k in weights}
        standalone = stats["TS"]["ann_vol"] + stats["XS"]["ann_vol"]
        combined = stats["Netted Total"]["ann_vol"]
        benefit = 100 * (1 - combined / standalone) if standalone > 1e-14 else np.nan
        return dict(sleeves=stats, rolling_corr_60d=rolling, full_corr=corr, diversification_benefit_pct=benefit,
                    equity=(1 + sleeves).cumprod(), portfolio=self.portfolio.reindex(sleeves.index),
                    pairs_return=sleeves["Isolated Pairs"])

    @_memo
    def diversification(self, days: int | None = 365) -> dict:
        sleeve = self.sleeves_diagnostics(days)
        ts, xs, net = (sleeve["sleeves"][k]["ann_vol"] for k in ("TS", "XS", "Netted Total"))
        w = self.latest.target_weight.abs()
        table = self.attribution(days=days)["tickers"]
        rc = table.risk_contribution_pct / 100
        weight_hhi = (w / w.sum()).pow(2).sum()
        risk_hhi = rc.pow(2).sum()
        vol = self._sleeves.reindex(sleeve["rolling_corr_60d"].index).rolling(60).std()
        benefit = 1 - vol["Netted Total"] / (vol.TS + vol.XS).where(vol.TS + vol.XS > 1e-14)
        return dict(ts_vol=ts, xs_vol=xs, net_vol=net, sleeve_correlation=sleeve["full_corr"],
                    history=pd.DataFrame(dict(correlation=sleeve["rolling_corr_60d"], benefit=benefit)),
                    risk_share=rc,
                    rolling_corr=sleeve["rolling_corr_60d"], diversification_ratio=(ts+xs)/net if net > 1e-14 else np.nan,
                    diversification_benefit_pct=sleeve["diversification_benefit_pct"],
                    n_eff=1 / weight_hhi if weight_hhi > 0 else np.nan,
                    n_eff_risk=1 / risk_hhi if risk_hhi > 0 else np.nan,
                    top_risk_contributors=table.nlargest(10, "risk_contribution_pct"),
                    sector_risk_shares=table.groupby("sector").risk_contribution_pct.sum(min_count=1))

    @_memo
    def replay_ticker(self, symbol: str, date_str: str) -> dict:
        symbol = normalize_symbol(symbol)
        frame = self._ticker_panel(symbol)
        start, end = frame.index[0], frame.index[-1]
        message = f"Expected YYYY-MM-DD between {start.date()} and {end.date()} for {symbol}"
        try:
            requested = pd.Timestamp(date_str)
            if str(requested.date()) != date_str or not start <= requested <= end:
                raise ValueError(message)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(message) from exc
        day = frame.index.asof(requested)
        decision = self.why_ticker(symbol, day)
        execution_day = day + pd.Timedelta(days=1)
        settled = execution_day in frame.index and pd.notna(self._net.get(execution_day))
        realized = frame.loc[execution_day] if settled else None
        span = pd.Timedelta(days=45)
        context = frame.loc[day-span:day+span]
        return dict(**decision, decision=decision, requested_date=requested, execution_date=execution_day,
                    settled=settled, execution_return=self._returns.at[execution_day, symbol] if settled else np.nan,
                    portfolio_contribution=realized.contribution if settled else np.nan,
                    standalone_return=realized.standalone_return if settled else np.nan,
                    context=context, history=context)

    @_memo
    def forward_summary(self) -> dict:
        frozen = self.manifest.get("config_frozen_at")
        if frozen is None and self.snapshot.source_root is not None:
            service = XSec20Service(root=self.snapshot.source_root)
            frozen = service.recorded_freeze(self.manifest.get("config_id"))
        frozen = frozen or str(self.snapshot.data_cutoff.date())
        periods = self.manifest.get("research_periods") or research_periods(
            self.portfolio.assign(net_return=self._net), frozen, self.snapshot.data_cutoff)
        equity = {}
        for name, entry in periods.items():
            sample = self._net.loc[entry["start"]:entry["end"]].dropna() if entry["observations"] else self._net.iloc[:0]
            equity[name] = (1 + sample).cumprod()
        return dict(config_frozen_at=frozen, research_periods=periods, forward=periods["forward"],
                    status=periods["forward"]["status"], equity=pd.DataFrame(equity))

    @_memo
    def changes_decomposed(self, days: int = 1, limit: int = 10) -> pd.DataFrame:
        dates = self.portfolio.index
        then = dates.asof(max(dates[0], dates[-1] - pd.Timedelta(days=days)))
        old, new = self.history.xs(then), self.latest
        before, after = self._diagnostics.xs(then), self._diagnostics.xs(dates[-1])
        delta = new[["target_weight", "ts_weight", "xs_weight", "ts_forecast", "rank"]].sub(
            old[["target_weight", "ts_weight", "xs_weight", "ts_forecast", "rank"]], fill_value=0)
        delta.columns = ["target_change", "ts_change", "xs_change", "forecast_change", "rank_change"]
        decision = self.decision_weights(dates[-1])
        delta["drifted_prior_weight"] = decision.drifted_prior_weight.reindex(delta.index, fill_value=0.)
        delta["buffer_suppressed"] = decision.buffer_suppressed.reindex(delta.index, fill_value=False)
        prior = old.target_weight.reindex(delta.index).fillna(0)
        target = new.target_weight.reindex(delta.index).fillna(0)
        if days == 1:
            # Net book drift, like the net buffer residual, is attributed to TS.
            prior = delta.drifted_prior_weight
            delta["target_change"] = target - prior
            delta["ts_change"] = delta.target_change - delta.xs_change
        delta["vol_change_pct"] = (after.annual_vol / before.annual_vol - 1) * 100
        raw_prior = prior if days == 1 else before.unbuffered_target
        delta["buffer_impact"] = delta.target_change - after.unbuffered_target.sub(raw_prior, fill_value=0)
        vol_effect = old.target_weight * (before.annual_vol / after.annual_vol - 1)
        effects = pd.DataFrame({"Forecast": delta.ts_change - delta.buffer_impact, "Rel Strength": delta.xs_change,
                                "Volatility": vol_effect, "Buffer": delta.buffer_impact})
        delta["driver"] = effects.fillna(0).abs().idxmax(axis=1)
        if days == 1:
            delta.loc[delta.buffer_suppressed, "driver"] = "Buffer"
        delta.loc[prior.eq(0) ^ target.eq(0), "driver"] = "Exit/Entry"
        delta["previous_weight"], delta["target_weight"] = prior, target
        return delta.sort_values("target_change", key=abs, ascending=False).head(limit)

    def rebalance_summary(self, rounded_df: pd.DataFrame) -> dict:
        """One-way turnover equals total absolute traded dollars divided by sizing capital."""
        table = rounded_df.copy()
        if "symbol" in table:
            table = table.set_index("symbol")
        if "quantity" in table:
            target = table.quantity.fillna(0)
        elif "target_quantity" in table:
            target = table.target_quantity.fillna(0)
        else:
            target = table.target_weight * self.base / table.price
        decision = self.decision_weights(self.history.index[-1][0])
        drift = decision.drifted_prior_weight.reindex(table.index)
        # Explicit quantities are already lot-rounded at the drifted weight by the adapter.
        if "held_quantity" not in table:
            table["held_quantity"] = drift * self.base / table.price
        table["trade_quantity"] = target - table.held_quantity
        table["trade_notional"] = table.trade_quantity * table.price
        absolute = table.trade_notional.abs()
        minimum = table["min_notional"].fillna(0) if "min_notional" in table else 0.
        trades = table[(absolute > 1.) & (absolute >= minimum)].sort_values("trade_notional", key=abs, ascending=False)
        dollars = trades.trade_notional.abs()
        rates = pd.Series(self.manifest.get("taker_rates", {}), dtype=float).reindex(dollars.index).fillna(.0005)
        fee = (dollars * rates).sum()
        volume = dollars.sum()
        slip = volume * self.manifest.get("slippage_bps", SLIPPAGE_BPS) / 1e4
        change = (decision.unbuffered_target_weight - decision.drifted_prior_weight).abs()
        suppressed = change[decision.buffer_suppressed]
        return dict(trades=trades.reset_index(), trade_count=len(trades), turnover_usd=volume,
                    turnover_pct=100 * volume / self.base, fee_usd=fee, slippage_usd=slip, cost_usd=fee+slip,
                    fee_bps=fee * 1e4 / self.base, slippage_bps=slip * 1e4 / self.base,
                    cost_bps=(fee+slip) * 1e4 / self.base, trade_cost_bps=(fee+slip)*1e4/volume if volume else 0.,
                    suppressed_count=len(suppressed), suppressed_notional=suppressed.sum() * self.base)

    @_memo
    def risk_diagnostics(self, days: int | None = 365) -> dict:
        w = self.latest.target_weight
        sectors = w.index.map(lambda k: self._sector_map.get(k, "Other"))
        sector = pd.DataFrame(dict(gross=w.abs().groupby(sectors).sum(), net=w.groupby(sectors).sum()))
        variance = pd.Series(self.manifest.get("target_risk_variance", {}), dtype=float).reindex(w.index)
        if not variance.notna().any():
            # Older snapshots have no lagged production covariance. Estimate from recent closes.
            returns = self._wide("price").reindex(columns=w.index).tail(61).pct_change(fill_method=None)
            projected = returns.mul(w, axis=1).sum(axis=1, min_count=1)
            variance = (returns.mul(projected - projected.mean(), axis=0).sum()
                        / max(projected.count() - 1, 1) * w * 365)
        total = variance.sum()
        risk = 100 * variance / total if total > 0 else variance * np.nan
        table = pd.DataFrame(dict(target_weight=w, risk_contribution_pct=risk, sector=sectors))
        p = self.portfolio.copy()
        btc = p["btc_return"] if "btc_return" in p else self._returns.get("BTCUSDT", pd.Series(np.nan, index=p.index))
        rolling = btc.where(self._net.notna()).rolling(60)
        p["btc_beta_60d"] = rolling.cov(self._net) / rolling.var().where(rolling.var() > 1e-18)
        if "realized_volatility_60d" not in p:
            p["realized_volatility_60d"] = self._net.rolling(60).std() * YEAR
        settled = p.loc[self._net.notna()]
        return dict(**_exposure(w), ex_ante_vol=np.sqrt(total) if total > 0 else p.iloc[-1].get("ex_ante_vol", np.nan),
                    realized_vol_60d=settled.realized_volatility_60d.iloc[-1] if len(settled) else np.nan,
                    btc_beta_60d=settled.btc_beta_60d.iloc[-1] if len(settled) else np.nan,
                    sector_concentration=sector, top_risk_contributors=table.nlargest(8, "risk_contribution_pct"),
                    portfolio=_window(p, days))

    @_memo
    def pairs_diagnostics(self) -> dict:
        pairs = self.snapshot.isolated_pairs
        equity = (1 + self._pair_returns).cumprod()
        if pairs is None or pairs.empty:
            return dict(pairs=pd.DataFrame(), equity=equity, highest_concentration=None,
                        returns=self._pair_returns, gross=pd.Series(dtype=float))
        last = pairs.loc[pairs.timestamp == pairs.timestamp.max()].copy().set_index("pair")
        gross = last.alt_weight.abs() + last.btc_weight.abs()
        largest = gross.idxmax() if gross.sum() else None
        last["concentration_share"] = gross / gross.sum() if gross.sum() else 0.
        last["concentration_pct"] = last.concentration_share * 100
        last["highest_concentration"] = last.index == largest
        for name, frame in pairs.groupby("pair"):
            frame = frame.set_index("timestamp").sort_index()
            stats = _stats(self._pair_returns[name])
            alt = frame.alt_symbol.iloc[-1]
            alt_return = frame["alt_return"] if "alt_return" in frame else self._returns.get(alt)
            btc = frame["btc_return"] if "btc_return" in frame else self._returns.get("BTCUSDT")
            effectiveness = np.nan
            if alt_return is not None and btc is not None:
                spread = (alt_return - frame.vol_ratio.shift() * btc).where(self._net.notna()).dropna()
                denom = alt_return.reindex(spread.index).std()
                if denom > 1e-14:
                    effectiveness = 100 * (1 - spread.std() / denom)
            last.loc[name, ["cumulative_return", "max_drawdown", "realized_vol", "hedge_effectiveness_pct"]] = (
                stats["cumulative_return"], stats["max_drawdown"], stats["ann_vol"], effectiveness)
        return dict(pairs=last.reset_index(), equity=equity, highest_concentration=largest,
                    returns=self._pair_returns, gross=gross)

    @_memo
    def today_briefing(self) -> dict:
        weekly = self.attribution(days=7)["tickers"]
        return dict(data_cutoff=self.snapshot.data_cutoff, stale=get_xsec20_service().is_stale(self.snapshot),
                    settled=bool(pd.notna(self._net.iloc[-1])), refresh_error=self.manifest.get("refresh_error", False),
                    exposure=_exposure(self.latest.target_weight), ts=_exposure(self.latest.ts_weight),
                    xs=_exposure(self.latest.xs_weight), regime=self.regime()["current"],
                    rebalance=self.rebalance_summary(self.latest), conflicts=self.conflicts(3)["top"],
                    contributors=weekly[weekly.portfolio_contribution > 0].head(3),
                    detractors=weekly[weekly.portfolio_contribution < 0].tail(3).iloc[::-1],
                    forward=self.forward_summary()["forward"])

