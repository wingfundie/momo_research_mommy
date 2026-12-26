"""Pre-registered next-open pairs study. No input refresh or production writes."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from momo_bot.research.study_metrics import REGIMES, deflated_sharpe
from momo_bot.research.pairs import (
    DEFAULT_BTC_PAIRS, FAMILIES, PairsSimulationResult, pairs_metrics, simulate_pairs_portfolio,
)

RESEARCH = ROOT / "data_store/crypto_momentum_research"
HEDGES = ("dollar_neutral", "beta_neutral")
CONTROLS = {"unbuffered": (0.0, 1), "buffer_25pct": (0.25, 1), "ema_5d": (0.0, 5)}
SLIPPAGE_BPS = (5.0, 10.0, 15.0, 25.0)
RISK = dict(vol_window=60, beta_lookback=90, target_vol=0.15, gross_cap=2.0, pair_risk_cap=0.35,
            taker_share=1.0)
SYMBOLS = [p.base for p in DEFAULT_BTC_PAIRS] + ["BTCUSDT"]


def _check(result: PairsSimulationResult, mode: str):
    d = result.daily
    if mode == "dollar_neutral":
        np.testing.assert_array_equal(result.leg_weights.sum(axis=1).to_numpy(), 0.0)
    np.testing.assert_allclose(d.net_return, d.gross_return - d.fees - d.slippage + d.funding_return)
    np.testing.assert_allclose(d.funding_return, sum(x.funding_return for x in result.pair_daily.values()),
                               atol=1e-14)
    np.testing.assert_allclose(result.leg_trades, sum(
        t.reindex_like(result.leg_trades).fillna(0) for t in result.standalone_leg_trades.values()
    ), atol=1e-14)
    if (d.turnover > d.standalone_turnover + 1e-12).any() or (d.gross_exposure > RISK["gross_cap"] + 1e-12).any():
        raise AssertionError("Turnover or gross exposure bound violated")
    if not d.iloc[-1][["gross_return", "net_return"]].isna().all():
        raise AssertionError("Final open-to-open return must be unavailable")
    if not np.isfinite(list(result.metrics.values())).all():
        raise AssertionError(f"Non-finite portfolio metrics for {mode}")


def synthetic_checks():
    """Exercise both hedge modes without accessing any on-disk datasets."""
    rng = np.random.default_rng(3107)
    dates = pd.date_range("2025-01-01", periods=480, tz="UTC")
    shocks = rng.normal(0, 0.021, (len(dates), len(SYMBOLS)))
    shocks[:, :-1] += shocks[:, -1:]
    close = pd.DataFrame(100 * np.exp(shocks.cumsum(axis=0)), index=dates, columns=SYMBOLS)
    opens = close.shift(1).fillna(100) * np.exp(rng.normal(0, 0.003, close.shape))
    for panel in (opens, close):
        panel.loc[dates[:150], "HYPEUSDT"] = np.nan
    events = opens.rename_axis("funding_time").stack(future_stack=True).dropna().rename("mark_price")
    events = events.rename_axis(["funding_time", "symbol"]).reset_index()
    events["funding_rate"] = np.where(events.symbol == "SOLUSDT", 0.0015, 0.0001)
    events = pd.concat([events, events.assign(funding_time=events.funding_time + pd.Timedelta(hours=8))],
                       ignore_index=True)
    cutoff = dates[375]
    future_close, future_opens, future_events = close.copy(), opens.copy(), events.copy()
    future_close.loc[dates > cutoff, "ETHUSDT"] *= 2
    future_opens.loc[dates > cutoff, "BTCUSDT"] *= 1.5
    future_events.loc[events.funding_time.dt.normalize() > cutoff, "funding_rate"] = -0.01
    for mode in HEDGES:
        settings = dict(hedge_mode=mode, family="divergent_blend", buffer_width=0.25, carry_filter=True)
        result = simulate_pairs_portfolio(close, opens, events, **settings)
        changed = simulate_pairs_portfolio(future_close, future_opens, future_events, **settings)
        _check(result, mode)
        warmup = 150 + 60 + (91 if mode == "beta_neutral" else 1)
        if result.pair_weights.HYPEBTC.iloc[:warmup].ne(0).any() or not result.forecasts.HYPEBTC.iloc[:159].isna().all():
            raise AssertionError("Late listing traded or forecast before warmup")
        if not result.pair_weights.HYPEBTC.iloc[warmup:].ne(0).any():
            raise AssertionError("Late listing never activated")
        if result.turnover.sum() >= result.standalone_turnover.sum():
            raise AssertionError("Expected offsetting BTC trades")
        for field in ("hedge_ratios", "spread_returns", "forecasts", "target_weights", "pair_weights", "leg_weights"):
            pd.testing.assert_frame_equal(getattr(result, field).loc[:cutoff], getattr(changed, field).loc[:cutoff],
                                          check_exact=True)
        print(f"{mode} PASS | HYPE first held {result.pair_weights.HYPEBTC.ne(0).idxmax().date()} | "
              f"turnover {result.turnover.sum():.6f} < {result.standalone_turnover.sum():.6f} | "
              f"max abs net {result.daily.net_exposure.abs().max():.6g} | exact prefix through {cutoff.date()}")


def _input_paths(inputs_dir, pit_dir, prices_path):
    directories = [inputs_dir] if pit_dir is None else [pit_dir, inputs_dir]

    def find(*names, pit_name=None, optional=False):
        for directory in directories:
            candidates = (pit_name, *names) if directory == pit_dir and pit_name else names
            for filename in candidates:
                path = directory / filename
                if path.is_file():
                    return path
        if optional:
            return None
        raise FileNotFoundError(f"Missing {names} in {directories}")

    if prices_path is None and pit_dir is None and inputs_dir.resolve() == (RESEARCH / "inputs").resolve():
        prices_path = RESEARCH.parent / "crypto_research_prices_1d.pkl"
    paths = {
        "close": prices_path or find("research_prices.parquet", "close_prices.parquet",
                                     "pit_close_prices.parquet", "crypto_research_prices_1d.pkl",
                                     pit_name="pit_close_prices.parquet"),
        "open": find("portfolio_open_prices.parquet", "open_prices.parquet", "pit_open_prices.parquet",
                     pit_name="pit_open_prices.parquet"),
        "funding": find("funding_events.parquet", pit_name="pit_funding_events.parquet"),
    }
    commissions = find("commission_rates.csv", pit_name="pit_commission_rates.csv", optional=True)
    if commissions is not None:
        paths["commissions"] = commissions
    return paths


def _read_panel(path):
    frame = pd.read_pickle(path) if path.suffix in (".pkl", ".pickle") else pd.read_parquet(path)
    frame = frame.loc[:, SYMBOLS].astype(float)
    frame.index = pd.to_datetime(frame.index, utc=True)
    if frame.index.has_duplicates or not frame.index.equals(frame.index.normalize()):
        raise ValueError(f"Expected one UTC midnight per price row in {path}")
    return frame.sort_index().asfreq("D")


def _inputs(paths):
    close, opens = _read_panel(paths["close"]), _read_panel(paths["open"])
    events = pd.read_parquet(paths["funding"])
    events = events.loc[events.symbol.isin(SYMBOLS)].copy()
    events["funding_time"] = pd.to_datetime(events.funding_time, utc=True)
    events = events.loc[events.funding_time.dt.normalize().isin(close.index)]
    if events.duplicated(["symbol", "funding_time"]).any() or set(SYMBOLS) - set(events.symbol):
        raise ValueError("Missing pair symbol or duplicate funding settlement")
    commissions = pd.read_csv(paths["commissions"]) if "commissions" in paths else None
    return close, opens.reindex(close.index), events, commissions


def _digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return {"path": str(path.resolve()), "sha256": sha.hexdigest()}


def _pair_panel(result):
    rows = []
    for p in DEFAULT_BTC_PAIRS:
        name = p.name
        legs = result.standalone_leg_weights[name]
        trades = result.standalone_leg_trades[name]
        rows.append(result.pair_daily[name].assign(
            pair=name, ratio=result.ratio_prices[name], spread_return=result.spread_returns[name],
            forecast=result.forecasts[name], hedge_ratio=result.hedge_ratios[name],
            spread_volatility=result.spread_volatility[name], active=result.active_pairs[name],
            target_weight=result.target_weights[name], held_weight=result.pair_weights[name],
            base_weight=legs[p.base], quote_weight=legs[p.quote],
            base_trade=trades[p.base], quote_trade=trades[p.quote],
        ))
    return pd.concat(rows).rename_axis("timestamp").reset_index()


def _leg_panel(result):
    return pd.concat([
        pd.DataFrame({"symbol": symbol, "weight": result.leg_weights[symbol], "trade": result.leg_trades[symbol]})
        for symbol in result.leg_weights
    ]).rename_axis("timestamp").reset_index()


def _stress(daily, bps):
    # Gross drift and execution are independent of fees, so repricing is exact.
    slip = daily.turnover * bps / 10000
    repriced = daily.assign(slippage=slip, net_return=daily.gross_return - daily.fees - slip + daily.funding_return)
    return pairs_metrics(repriced, daily.btc_return)


def run_study(inputs_dir: Path, out_dir: Path, pit_dir: Path | None = None, prices_path: Path | None = None):
    synthetic_checks()
    paths = _input_paths(inputs_dir, pit_dir, prices_path)
    close, opens, events, commissions = _inputs(paths)
    if inputs_dir.resolve() == (RESEARCH / "inputs").resolve():
        assert close.index[-1] == pd.Timestamp("2026-12-21", tz="UTC")
    manifest = {
        "regimes": REGIMES, "trials": 72, "funding_non_zero_pre_2023_10_31": True,
        "version": "pairs_momentum_v1", "cutoff": close.index[-1].isoformat(),
        "inputs": {name: _digest(path) for name, path in paths.items()},
        "pairs": [asdict(p) for p in DEFAULT_BTC_PAIRS], "risk": RISK, "controls": CONTROLS,
        "beta_neutral": "Raw rolling close-return beta through prior close, unclipped",
        "families": FAMILIES, "hedge_modes": HEDGES, "slippage_bps": SLIPPAGE_BPS,
        "carry_modes": ["no_carry", "carry_filter"], "activation": "next_open",
        "active_pair_dates": {}, "daily_slippage_bps": SLIPPAGE_BPS[0],
        "buffer_basis": "forecast-10 base notional, drifted at execution open",
        "carry": {"lookback_days": 7, "annual_threshold": 0.35, "damp_factor": 0.5},
    }
    portfolios, pairs, regimes, sensitivities = [], [], [], []
    states, positions, legs = [], [], []
    for family, mode, control, carry in product(FAMILIES, HEDGES, CONTROLS, (False, True)):
        width, span = CONTROLS[control]
        condition = "carry_filter" if carry else "no_carry"
        spec = f"{family}__{mode}__{control}__{condition}"
        labels = dict(spec=spec, family=family, hedge_mode=mode, turnover_control=control, carry=condition)
        result = simulate_pairs_portfolio(
            close, opens, events, family=family, hedge_mode=mode, buffer_width=width,
            target_ema_span=span, carry_filter=carry, commissions=commissions,
            slippage_bps=SLIPPAGE_BPS[0], **RISK,
        )
        _check(result, mode)
        active_dates = {}
        for name, active in result.active_pairs.items():
            eligible = active.index[active]
            held = result.pair_weights[name].ne(0)
            active_dates[name] = {
                "first_eligible_close": eligible[0].isoformat() if len(eligible) else None,
                "last_eligible_close": eligible[-1].isoformat() if len(eligible) else None,
                "first_held_open": held.idxmax().isoformat() if held.any() else None,
            }
        manifest["active_pair_dates"][spec] = active_dates
        if not result.daily.loc[:"2023-10-30", "funding_return"].abs().sum():
            manifest["funding_non_zero_pre_2023_10_31"] = False
        full = result.daily.loc[slice(*REGIMES["full_2022_2026"])]
        portfolios.append({**labels, "slippage_bps": SLIPPAGE_BPS[0],
                           **pairs_metrics(full, full.btc_return), **deflated_sharpe(full.net_return, 72)})
        pairs.append(result.regime_breakdown.query("regime == 'full_2022_2026' and pair != 'portfolio'").assign(**labels, slippage_bps=SLIPPAGE_BPS[0]))
        regimes.append(result.regime_breakdown.assign(**labels, slippage_bps=SLIPPAGE_BPS[0]))
        states.append(result.daily.rename_axis("timestamp").reset_index().assign(spec=spec))
        positions.append(_pair_panel(result).assign(spec=spec))
        legs.append(_leg_panel(result).assign(spec=spec))
        for bps in SLIPPAGE_BPS:
            sensitivities.append({**labels, "slippage_bps": bps, **_stress(full, bps)})

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in (("portfolio_summary", pd.DataFrame(portfolios)),
                        ("pair_summary", pd.concat(pairs, ignore_index=True))):
        frame.to_parquet(out_dir / f"{name}.parquet", index=False)
        frame.to_csv(out_dir / f"{name}.csv", index=False)
    for name, panels in (("daily_portfolio_state", states), ("daily_pair_positions", positions),
                         ("daily_leg_weights", legs)):
        pd.concat(panels, ignore_index=True).to_parquet(out_dir / f"{name}.parquet", index=False)
    pd.DataFrame(sensitivities).to_csv(out_dir / "slippage_sensitivity.csv", index=False)
    pd.concat(regimes, ignore_index=True).to_csv(out_dir / "regime_breakdown.csv", index=False)
    (out_dir / "study_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-dir", type=Path, default=RESEARCH / "inputs")
    parser.add_argument("--pit-dir", type=Path, help="Prefer matching point-in-time panels from this directory")
    parser.add_argument("--prices-path", type=Path, help="Explicit close panel (parquet or pickle)")
    parser.add_argument("--out-dir", type=Path, default=RESEARCH / "pairs_momentum_v1")
    run_study(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
