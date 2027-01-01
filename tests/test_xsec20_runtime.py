import numpy as np
import pandas as pd
import pytest

from momo_bot.chart_theme import (
    CANVAS,
    TEAL,
    performance_figures,
    portfolio_figure,
    risk_figure,
    signal_distribution_figure,
)
from momo_bot.xsec20 import (
    CONFIG_ID,
    GROSS_CAP,
    MODEL,
    PORTFOLIO_VALUE,
    SLIPPAGE_BPS,
    TARGET_VOL,
    TICKER_RISK_CAP,
    VOLATILITY_WINDOW,
    XSec20Service,
    annual_metrics,
    compare_returns,
    normalize_symbol,
    round_quantity,
)
from momo_bot.xsec_telegram import (
    _performance_args,
    _portfolio_message,
    lookback_token,
    parse_lookback,
    result_count,
    wants_legacy,
)


def test_snapshot_research_parity_cache_and_completed_holdout(tmp_path, market, write_inputs, monkeypatch):
    from momo_bot.research import carver_v4 as v

    close, opens, volume, funding = market
    shift = pd.Timedelta(days=1000)
    for panel in (close, opens, volume):
        panel.index = panel.index + shift
    funding.funding_time += shift
    write_inputs(tmp_path, *market)
    snapshot = XSec20Service(root=tmp_path).build_snapshot()
    history = snapshot.ticker_history
    missing = history.absolute_forecast.isna()
    assert missing.any() and history.loc[missing, "trend_side"].eq("FLAT").all()
    for legacy, key in (("confirmation", "confirmation_2025"), ("holdout", "holdout_2026")):
        period = snapshot.manifest["research_periods"][key]
        assert snapshot.manifest[f"{legacy}_net_sharpe"] == period["net_sharpe"]
        assert period["start"][:4] == period["end"][:4] == key[-4:]
    net = snapshot.portfolio.net_return.loc["2026":]
    assert net.iloc[:-1].notna().all() and pd.isna(net.iloc[-1])
    realized = net.iloc[:-1]
    assert len(realized) >= 180
    assert snapshot.manifest["holdout_net_sharpe"] == pytest.approx(
        realized.mean()/realized.std(ddof=1)*np.sqrt(365), abs=1e-13, rel=1e-13)

    returns = close.pct_change(fill_method=None)
    blend = v.compute_blended_volatility(returns, close.notna())
    eligible = v.compute_rule_eligibility(close, blend, "breakout", active_pit=close.notna())
    rules = v.select_forecast_subset(v.compute_breakout_forecasts(close), "breakout", "ex_fast_5")
    absolute, _ = v.combine_forecasts_hierarchical({"breakout": rules}, eligibility={"breakout": eligible})
    signal = v.compute_continuous_demeaned_xs(absolute, close.notna())
    targets = (history.ts_weight + history.xs_weight).unstack().reindex_like(close)
    for name, expected in [("absolute_forecast", absolute), ("xsec_signal", signal),
                           ("target_weight", targets), ("held_weight", targets.shift(1, fill_value=0))]:
        actual = history[name].unstack().reindex_like(close)
        np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=1e-13)

    service = XSec20Service(root=tmp_path)
    monkeypatch.setattr(service, "build_snapshot", lambda: pytest.fail("cache miss"))
    cached = service.get_snapshot()
    assert cached.manifest == snapshot.manifest
    pd.testing.assert_frame_equal(cached.portfolio, snapshot.portfolio, check_exact=True, check_freq=False)
    pd.testing.assert_frame_equal(cached.ticker_history, history, check_exact=True, check_freq=False)


def test_pinned_xsec20_contract() -> None:
    assert MODEL == "carver_v4_bo_two_cont_ex_fast5"
    assert CONFIG_ID == "0e6f40858ae684e9e218"
    assert TARGET_VOL == 0.25
    assert GROSS_CAP == 3.0
    assert TICKER_RISK_CAP == 0.25
    assert VOLATILITY_WINDOW == 60
    assert PORTFOLIO_VALUE == 100_000.0
    assert SLIPPAGE_BPS == 5.0


def test_symbol_and_command_argument_compatibility() -> None:
    assert normalize_symbol("sol") == "SOLUSDT"
    assert normalize_symbol("btc/usdt") == "BTCUSDT"
    assert normalize_symbol("eth-usdt") == "ETHUSDT"
    assert wants_legacy(["10", "legacy"])
    assert not wants_legacy(["10"])
    assert result_count(["50"]) == 25
    assert result_count(["invalid"], default=7) == 7
    assert _performance_args(["90d", "btc"]) == ("90d", 90, "BTCUSDT")
    assert _performance_args(["ETH", "all"]) == ("all", None, "ETHUSDT")


def test_flexible_lookback_parser() -> None:
    assert lookback_token("45d") == ("45d", 45)
    assert lookback_token("12w") == ("12w", 84)
    assert lookback_token("6m") == ("6m", 180)
    assert lookback_token("2y") == ("2y", 730)
    assert lookback_token("all") == ("all", None)
    assert lookback_token("0d") is None
    assert lookback_token("11y") is None
    assert parse_lookback(["BTC", "6m"], default="1y") == ("6m", 180)
    assert parse_lookback(["BTC"], default="1y") == ("1y", 365)


def test_exchange_quantity_rounding_never_increases_risk() -> None:
    assert round_quantity(1.239, step_size=0.01, min_qty=0.01) == 1.23
    assert round_quantity(-1.239, step_size=0.01, min_qty=0.01) == -1.23
    assert round_quantity(0.005, step_size=0.01, min_qty=0.01) == 0.0
    assert round_quantity(np.nan, step_size=0.01) == 0.0


def test_portfolio_output_is_one_message_with_ticker_strength_and_sharpe() -> None:
    active = pd.DataFrame(
        {
            "symbol": ["BTCUSDT", "SOLUSDT", "PAXGUSDT"],
            "xsec_side": ["LONG", "LONG", "SHORT"],
            "absolute_forecast": [15.25, 17.80, 0.62],
            "rank": [0.80, 0.95, 0.05],
            "standalone_sr": [1.25, 1.80, 0.40],
            "target_weight": [0.02, 0.04, -0.03],
            "target_notional": [2_000.0, 4_000.0, -3_000.0],
            "quantity": [0.02, 30.0, -0.7],
        }
    )
    state = pd.Series(
        {
            "long_exposure": 0.06,
            "short_exposure": -0.03,
            "gross_exposure": 0.09,
            "net_exposure": 0.03,
        }
    )

    message = _portfolio_message(active, state)

    assert message.count("<pre>") == 1
    assert "LONGS 2 | $6.00k" in message
    assert "SHORTS 1 | $3.00k" in message
    assert "SOL     4.00     30 | +17.8  95 +1.8" in message
    assert "PAXG    3.00    0.7 |  +0.6   5 +0.4" in message
    assert "Str −20…20" in message
    assert "Rk percentile" in message
    assert len(message) <= 4096


def test_return_comparison_aligns_periods_and_reports_beta() -> None:
    index = pd.date_range("2026-01-01", periods=5, freq="D")
    portfolio = pd.Series([0.01, 0.02, -0.01, 0.00, 0.03], index=index)
    benchmark = pd.Series([0.005, 0.01, -0.005, 0.00], index=index[1:])

    aligned, comparison = compare_returns(portfolio, benchmark)

    assert list(aligned.index) == list(index[1:])
    assert comparison["observations"] == 4
    assert np.isfinite(comparison["beta"])
    assert comparison["portfolio"] == annual_metrics(aligned["portfolio"])


def test_reference_chart_theme_and_calendar_axes() -> None:
    dates = pd.date_range("2026-01-01", periods=10, freq="D")
    portfolio = pd.DataFrame(
        {
            "long_exposure": np.linspace(0.5, 0.7, 10),
            "short_exposure": np.linspace(-0.5, -0.4, 10),
            "gross_exposure": np.linspace(1.0, 1.1, 10),
            "net_exposure": np.linspace(0.0, 0.3, 10),
        },
        index=dates,
    )
    risk = risk_figure(portfolio)

    assert risk.layout.paper_bgcolor == CANVAS
    assert risk.layout.xaxis.type == "date"
    assert risk.layout.xaxis.rangeslider.visible is True
    assert {trace.line.color for trace in risk.data} >= {TEAL}
    assert any(annotation.text == "<b>RISK</b>" for annotation in risk.layout.annotations)
    assert len(risk.layout.shapes) == 2  # USD/Share segmented control

    figures = performance_figures(pd.Series(np.full(10, 0.001), index=dates))
    assert all(figure.layout.xaxis.type == "date" for figure in figures)
    assert all(str(figure.data[0].x[0]).startswith("2026-01-01") for figure in figures)


def test_portfolio_chart_limits_dense_universe_to_largest_exposures() -> None:
    frame = pd.DataFrame(
        {
            "symbol": [f"COIN{i}USDT" for i in range(40)],
            "target_weight": np.linspace(-0.2, 0.2, 40),
            "target_notional": np.linspace(-20_000, 20_000, 40),
        }
    )
    figure = portfolio_figure(frame)
    assert len(figure.data[0].x) == 30


def test_signal_distribution_chart_uses_forecast_paths_and_percentiles() -> None:
    dates = pd.date_range("2026-01-01", periods=20, freq="D")
    panel = pd.DataFrame(
        {
            "BTCUSDT": np.linspace(-10, 10, 20),
            "ETHUSDT": np.linspace(-5, 15, 20),
            "SOLUSDT": np.linspace(-15, 5, 20),
        },
        index=dates,
    )

    figure = signal_distribution_figure(panel, period_label="30d")

    assert len(figure.data) == 6  # three ticker paths plus P25, P75 and mean
    assert [trace.name for trace in figure.data[-3:]] == [
        "75th percentile",
        "25th percentile",
        "Average signal",
    ]
    assert figure.layout.xaxis.type == "date"
    assert figure.layout.xaxis.rangeslider.visible is True
    assert tuple(figure.layout.yaxis.range) == (-20.5, 20.5)
