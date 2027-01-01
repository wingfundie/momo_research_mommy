"""Exercise the real command registry without Telegram, Binance or production files."""
import asyncio
import html
import io
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pandas as pd
import pytest
from telegram.ext import CommandHandler, CallbackQueryHandler
from telegram.constants import ChatAction

from momo_bot import analytics, telegram_ui as ui

import mom_break_bot as bot
from momo_bot import xsec_telegram as tg
from momo_bot.execution_telemetry import BENCHMARK_COLUMNS, ExecutionTelemetryStore
from momo_bot.xsec20 import CONFIG_ID, MODEL, XSec20Service, XSecSnapshot


@pytest.fixture
def snapshot():
    dates = pd.date_range("2025-01-01", periods=400, name="timestamp")
    coins = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "HYPEUSDT", "ZECUSDT"]

    def panel(values):
        return pd.DataFrame(np.broadcast_to(values, (len(dates), 6)), dates, coins)

    # ETH has a long trend and a short XS sleeve but a long net target.
    target = panel([-.1, .2, 0, 0, 0, 0])
    xs = panel([.05, -.05, 0, 0, 0, 0])
    sr = pd.Series([1.25, 1.75, np.nan, np.nan, np.nan, np.nan], index=coins)
    prices = panel([100., 50., 1., 1., 1., 1.])
    execution = panel([1., 1., 1., 1., 1., 1.])
    execution = execution.copy()
    execution["ETHUSDT"] = 1.01 ** np.arange(len(dates))
    history = XSec20Service._ticker_history(
        portfolio_prices=prices, absolute_forecast=panel([-5., 8., 0, 0, 0, 0]),
        ranks=panel([.9, .1, .5, .5, .5, .5]), raw_weights=xs,
        target=target, held=panel([.1, .1, 0, 0, 0, 0]), contribution=panel(0.),
        standalone_return=panel(np.sin(np.arange(len(dates)))[:, None] * .01),
        standalone_sr=sr, ts_weight=target-xs, xs_weight=xs, exec_price_0100=execution, adv_tier=panel(2.),
    )
    daily = pd.DataFrame(dict(
        sleeve_ts_return=.001, sleeve_xs_return=-.0005, net_return=.0004,
        gross_exposure=.2, net_exposure=.2, long_exposure=.2, short_exposure=0.,
        realized_volatility_60d=.23,
    ), index=dates)
    pairs = pd.DataFrame({
        "timestamp": dates.repeat(5),
        "pair": ["ETHBTC", "SOLBTC", "XRPBTC", "HYPEBTC", "ZECBTC"] * len(dates),
        "alt_symbol": coins[1:] * len(dates),
        "forecast": 8.5, "vol_ratio": 1.2, "alt_weight": .1, "btc_weight": -.12, "net_btc_weight": -.6,
        "alt_notional": 10000., "btc_notional": -12000., "net_btc_notional": -60000., "standalone_sr": .77,
    })
    manifest = dict(model=MODEL, config_id=CONFIG_ID, portfolio_value=100000., gross_cap=3.,
                    target_vol=.25, execution_basis="0100utc", final_buffer_frac=.10,
                    data_cutoff=dates[-1].isoformat(), universe_as_of="2026-02-01", universe_assets=6,
                    incomplete_final_open=True, exec_0100utc_coverage=dict(exact_fraction=.99, missing_final=["ETH"]),
                    design_net_sharpe=1., confirmation_net_sharpe=.8, validation_net_sharpe=.7,
                    holdout_net_sharpe=None, full_net_sharpe=.9)
    return XSecSnapshot(manifest, history, daily, sr, pairs)


def checked_replies(msg):
    replies = []
    for call in msg.reply_text.await_args_list:
        text = call.args[0] if call.args else call.kwargs["text"]
        assert 0 < len(text) <= 4096
        assert "Loading Strategy A" not in text
        stack = []
        for close, tag in re.findall(r"<(/?)(\w+)>", text):
            if close:
                assert stack.pop() == tag
            else:
                stack.append(tag)
        assert not stack
        for block in re.findall(r"<pre>(.*?)</pre>", text, flags=re.S):
            assert all(ui.display_width(line) <= 34 for line in html.unescape(block).splitlines()), block
        replies.append(text)
    assert replies
    return "\n".join(replies)


@pytest.fixture
def chat(snapshot, monkeypatch, tmp_path):
    service = SimpleNamespace(get_snapshot=lambda: snapshot, is_stale=lambda _: False,
                              sector_symbols=lambda _: {"ETHUSDT", "BTCUSDT"})
    service.benchmark_returns = lambda symbol, **kw: pd.Series(
        np.cos(np.arange(len(snapshot.portfolio))) / 100, snapshot.portfolio.index)
    monkeypatch.setattr(analytics, "get_xsec20_service", lambda: service)
    monkeypatch.setattr(tg, "get_xsec20_service", lambda: service)
    monkeypatch.setattr(tg, "settings", SimpleNamespace(telemetry_db_path=tmp_path / "fills.sqlite"))
    monkeypatch.setattr(bot, "settings", SimpleNamespace(
        momentum_price_data_path=tmp_path / "mom.pkl", breakout_price_data_path=tmp_path / "bo.pkl",
        breakout_pairs_params_path=tmp_path / "pairs.pkl", market_data_mode="websocket_closed_candles",
    ))
    monkeypatch.setattr(bot, "_load_latest_strategy_params", lambda *_: pytest.fail("Legacy access"))
    monkeypatch.setattr(tg.BinanceFuturesExchange, "get_symbol_rules", lambda *_: SimpleNamespace(
        step_size=.01, min_qty=.01, min_notional=5.))
    monkeypatch.setattr(tg.positions_api, "get_futures_positions", lambda: [
        dict(symbol="ETHUSDT", positionSide="BOTH", notional=1000., positionAmt=20., unRealizedProfit=0.)])
    monkeypatch.setattr(tg, "_send_figures", AsyncMock())
    registered = []
    app = SimpleNamespace(bot_data={}, add_handler=registered.append, bot=SimpleNamespace(set_my_commands=AsyncMock()))
    bot._register_commands(app)
    handlers = {next(iter(h.commands)): h.callback for h in registered if isinstance(h, CommandHandler)}
    assert handlers == app.bot_data["bare_command_handlers"]

    def send(command):
        msg = SimpleNamespace(text=command, reply_text=AsyncMock())
        update = SimpleNamespace(message=msg, effective_message=msg)
        context = SimpleNamespace(application=app, args=None)
        if command.startswith("/"):
            name, *context.args = command[1:].split()
            asyncio.run(handlers[name](update, context))
        else:
            asyncio.run(bot._dispatch_bare_command(update, context))
        send.msg = msg
        return checked_replies(msg)

    callback, = [h.callback for h in registered if isinstance(h, CallbackQueryHandler)]
    assert callback == tg.callback_handler

    def tap(data, *, expired=False):
        msg = SimpleNamespace(reply_text=AsyncMock())
        query = SimpleNamespace(data=data, message=msg, answer=AsyncMock())
        context = SimpleNamespace(application=app, args=None)
        asyncio.run(callback(SimpleNamespace(callback_query=query), context))
        if expired:
            query.answer.assert_awaited_once_with("Button expired — re-run the command.", show_alert=False)
            msg.reply_text.assert_not_awaited()
            return
        query.answer.assert_awaited_once_with()
        assert context.args is None
        send.msg = msg
        return checked_replies(msg)

    send.tap = tap
    send.app = app
    send.service = service
    return send


def test_registry_and_bare_dispatch(chat, monkeypatch):
    commands = set("model portfolio rebalance sleeves pairs execution risk performance distribution changes "
                   "health manual help mc bc chart_breakout portfolio_momo portfolio_breakout breakout_pairs".split())
    commands.update(f"{prefix}_{suffix}" for prefix in ("mom", "breakout")
                    for suffix in ("sig_sr", "sig_str", "l1", "eth_beta", "sol_beta", "meme", "sr_100", "str_100"))
    commands.update("today why speeds attribution attr conflicts regime eligibility elig "
                    "diversification div replay forward learn".split())
    assert commands == set(chat.app.bot_data["bare_command_handlers"])
    for name in sorted(commands):
        args = " ETH 6m" if name in {"mc", "bc", "chart_breakout", "speeds"} else (
            " ETH" if name in {"why", "replay"} else "")
        text = chat(name + args)
        assert text == chat("/" + name + args)
        if name.startswith(("breakout_", "mom_")):
            assert "SR" in text
    monkeypatch.setattr(bot, "_load_latest_strategy_params", lambda *_: ({}, None, "missing"))
    asyncio.run(bot._start_market_data_streams(chat.app))
    assert not chat.app.bot_data["market_data_stream_tasks"]
    menu = chat.app.bot.set_my_commands.await_args.args[0]
    assert len(menu) <= 100 and all(re.fullmatch("[a-z0-9_]{1,32}", x.command) and len(x.description) <= 256 for x in menu)
    assert {"why", "today", "learn", "speeds", "attribution", "pairs", "breakout_pairs", "execution", "sleeves", "bc"} <= {entry.command for entry in menu}


@pytest.mark.parametrize("name", ["mom_sig_str", "mom_sig_sr", "breakout_sig_str", "breakout_sig_sr", "mc ETH", "bc ETH"])
def test_strategy_a_ticker_sr(chat, name, snapshot):
    computed = tg._standalone_sharpe(snapshot, None)["ETHUSDT"]
    assert np.isfinite(computed) and computed != 1.75
    output = chat("/" + name)
    assert all(word in output for word in ("Strategy A", "25%", "3×", "01:00 UTC", "SR", f"{computed:+.2f}"))
    assert "n/a" in chat(name + " 7d")
    assert "45d" in chat(name + " 45d")


def test_account_uses_net_alignment(chat, monkeypatch):
    output = chat("/portfolio_breakout")
    assert all(field in output for field in ("TS", "XS", "Target", "Aligned", "SR"))
    assert all(item in output for item in ("ETH · LONG · $1,000", "LONG / SHORT", "+1.00% / +20.00%",
                                          "Δ wt / Δ $", "-19.00% / -$19,000"))
    assert "YES" in output

    def fail():
        raise RuntimeError("private error text")

    monkeypatch.setattr(tg.positions_api, "get_futures_positions", fail)
    error = chat("portfolio_momo")
    assert "credentials" in error and "private error" not in error


def test_legacy_is_opt_in_and_requires_files(chat, monkeypatch):
    assert "files unavailable" in chat("bc ETH legacy")
    assert "Strategy A" in chat("breakout_sig_sr legacy")
    bot.settings.breakout_price_data_path.touch()
    monkeypatch.setattr(bot, "_load_latest_strategy_params", lambda *_: ({"ETH": {}}, None, "legacy"))
    frame = pd.DataFrame(dict(Name=["ETHUSDT"], Direction=["LONG"], SR=[1.2], Signal=[8.]))
    monkeypatch.setattr(bot, "_get_breakout_df", lambda **kwargs: frame.copy())
    monkeypatch.setattr(bot, "_safe_format_multi_text", lambda *_: "old engine")
    assert "old engine" in chat("breakout_sig_sr legacy")
    assert "old engine" not in chat("breakout_sig_sr")
    assert "Isolated BTC crosses" in chat("pairs legacy")
    pd.to_pickle({}, bot.settings.breakout_pairs_params_path)
    assert "old engine" in chat("breakout_pairs legacy")


def test_isolated_pairs_and_primary_book(chat, snapshot):
    output = chat("/pairs")
    assert output == chat("breakout_pairs") == chat("/breakout_pairs")
    for name in ("ETHBTC", "SOLBTC", "XRPBTC", "HYPEBTC", "ZECBTC"):
        assert output.count(name) == 1
    for value in ("Strategy 28", "Rₜ 1.20", "SR +0.77", "Alt +10.00% / $+10.00k",
                  "BTC hedge -12.00% / $-12.00k", "Net BTC total -60.00% / $-60.00k",
                  "5 hindsight-selected BTC crosses (high ZEC concentration)"):
        assert value in output
    primary = [chat("/portfolio"), chat("/rebalance")]
    assert "Target L 20.0% · S 10.0%\nGross 30.0% · Net +10.0%" in primary[0]
    assert "TS G/N 40.0% / +10.0%\nXS G/N 10.0%" in primary[0]
    assert "SR" in primary[0] and "+1.8" in primary[0]
    assert "FLIP" in primary[1] and "-20,000" in primary[1] and "INCREASE" in primary[1]
    assert all("01:00 UTC" in row and "25%" in row and "3×" in row for row in primary)
    chat.service.get_snapshot = lambda: replace(snapshot, isolated_pairs=None)
    assert "No isolated pairs" in chat("pairs")
    assert primary == [chat("portfolio"), chat("rebalance")]


def test_model_health_and_dynamic_sizing(chat, snapshot):
    model = chat("/model")
    for word in (MODEL, CONFIG_ID, "20–320d", "25%", "3.0×", "01:00 UTC", "10%", "$100,000", "display-only",
                 "Design 2022–2024", "OOS Confirmation 2025", "OOS Holdout 2026", "Full 2022–present",
                 "n=365", "Forward Live", "Net SR", "overlapping windows"):
        assert word in model
    health = chat("/health")
    assert "FRESH" in health and "99.0%" in health and "2026-02-01" in health
    assert "Targets ready for 01:00 UTC" in health and "settle after 01:05 UTC" in health
    snapshot.manifest.update(portfolio_value=50000., execution_basis="0000utc", target_vol=.18,
                             gross_cap=1.5, incomplete_final_open=False, config_id="test-config")
    chat.service.is_stale = lambda _: True
    for cmd in ("portfolio", "rebalance", "model", "health", "bc ETH 1y"):
        output = chat(cmd)
        assert "00:00 UTC" in output and "18%" in output and "1.5×" in output
        if cmd in ("portfolio", "rebalance", "model"):
            assert "$50,000" in output
    assert "test-config" in chat("model")
    assert "STALE" in chat("health") and "settled" in chat("health")
    assert "-10,000" in chat("rebalance")
    assert "LONGS 1 | $10.00k" in chat("portfolio")


def test_sleeves_and_execution_alignment(chat, snapshot):
    text = chat("sleeves")
    assert all(name in text for name in ("TS Directional", "XS Continuous Demeaned", "Netted Two-Sleeve Total",
                                          "Isolated Pairs Sidecar (separate)", "30d", "90d", "1y", "all"))
    assert "Gross 110.0% · Net -10.0%" in text
    assert all(name in text for name in ("Sharpe", "Max DD", "Ann vol", "60d", "Diversification benefit"))
    assert "6m" in chat("sleeves 6m")
    # Seven calendar days ending on an unsettled open contain six settled returns.
    assert "+0.6%" in chat("/sleeves 7d").split("Sidecar")[1]
    pairs = snapshot.isolated_pairs.copy()
    pairs.loc[pairs.timestamp == snapshot.data_cutoff, "alt_weight"] = 10.
    chat.service.get_snapshot = lambda: replace(snapshot, isolated_pairs=pairs)
    assert "+0.6%" in chat("sleeves 7d").split("Sidecar")[1]
    missing = snapshot.ticker_history.copy()
    missing.loc[(snapshot.data_cutoff, "ETHUSDT"), "exec_price_0100"] = np.nan
    chat.service.get_snapshot = lambda: replace(snapshot, ticker_history=missing)
    assert "+0.5%" in chat("sleeves 7d").split("Sidecar")[1]


def test_execution_is_read_only(chat):
    path = tg.settings.telemetry_db_path
    empty = chat("/execution")
    assert "No execution fills" in empty and str(path) in empty and "total_slippage_bps" in empty
    assert not path.exists()
    store = ExecutionTelemetryStore(path)
    assert empty == chat("execution")
    stamp = "2026-01-01T00:00:00Z"
    for tier, mid in (("liquid", 100.1), ("thin", 100.3)):
        store.log_execution(strategy_id=MODEL, symbol="ETHUSDT", side=1, target_qty=1, filled_qty=1,
                            signal_close_ts=stamp, signal_close_price=100., midnight_open_ts=stamp,
                            midnight_open_price=100., submit_ts=stamp, submit_mid_price=mid, fill_ts=stamp,
                            vwap_fill_price=mid+.1, fee_bps=5., adv_tier=tier)
    with closing(sqlite3.connect(path)) as db, db:
        for column in BENCHMARK_COLUMNS:
            db.execute(f"ALTER TABLE executions DROP COLUMN {column}")
    original = path.read_bytes(), path.stat().st_mtime_ns
    result = " ".join(chat("execution").split())
    assert "Latency +20.00 +20.00 +29.00" in result
    assert "No measured 01:00" in result
    for key in ("mean", "median", "p95", "thin", "liquid", "Execution", "Total"):
        assert key in result
    assert (path.read_bytes(), path.stat().st_mtime_ns) == original
    store = ExecutionTelemetryStore(path)
    store.log_execution(strategy_id=MODEL, symbol="ETHUSDT", side=1, target_qty=1, filled_qty=1,
                        signal_close_ts=stamp, signal_close_price=100., midnight_open_ts=stamp,
                        midnight_open_price=100., submit_ts=stamp, submit_mid_price=101.1, fill_ts=stamp,
                        vwap_fill_price=101.2, fee_bps=5., adv_tier="A&B", benchmark_open_price=101.,
                        benchmark_open_ts="2026-01-01T01:00:00Z")
    original = path.read_bytes(), path.stat().st_mtime_ns
    result = " ".join(chat("/execution").split())
    for item in ("00:00 → 01:00 UTC", "01:00 UTC → submit", "01:00 UTC → fill", "Benchmark · n=1",
                 "Overnight +100.00", "Submit +9.90", "Shortfall +19.80", "A&amp;B", "Legacy · n=3"):
        assert item in result
    assert (path.read_bytes(), path.stat().st_mtime_ns) == original
    path.write_bytes(b"invalid")
    assert "unavailable" in chat("execution")


def test_large_portfolio_keeps_every_row(chat, snapshot):
    ticker = pd.concat([snapshot.latest.loc[["ETHUSDT"]]] * 225)
    ticker.index = pd.MultiIndex.from_product([[snapshot.data_cutoff], [f"COIN{i}USDT" for i in range(225)]],
                                             names=["timestamp", "symbol"])
    chat.service.get_snapshot = lambda: replace(snapshot, ticker_history=ticker)
    for command in ("portfolio", "rebalance"):
        output = chat(command)
        assert chat.msg.reply_text.await_count > 1
        if command == "portfolio":
            assert chat.msg.reply_text.await_args.kwargs["reply_markup"] == ui.portfolio_keyboard()
        assert output.count("COIN") == 225


def test_chart_labels_and_capital(chat, snapshot):
    snapshot.manifest["portfolio_value"] = 50000.
    chat("portfolio usd 45d")
    portfolio, risk = tg._send_figures.await_args.args[1]
    assert risk.data[0].y[-1] == pytest.approx(10000.)
    chat("bc ETH 45d")
    ticker = tg._send_figures.await_args.args[1]
    for chart in [portfolio, risk, *ticker]:
        labels = " ".join(a.text for a in chart.layout.annotations)
        assert "01:00 UTC" in labels and "25%" in labels and "3×" in labels
    assert {"TS target", "XS target"} <= {trace.name for trace in ticker[2].data}
    assert {"20d", "40d", "80d", "160d", "320d", "Position flip"} == {t.name for t in ticker[-1].data}
    assert len(ticker[0].data[0].x) == 45


@pytest.mark.parametrize("command, phrases, charts", [
    ("why ETH full", ["ETH · Strategy A · LONG", "Sleeve conflict", "Universe mean", "Sizing breakdown",
                      "+10.00% → +20.00%", "Gross cap", "Buffer", "Inverse vol"], 1),
    ("speeds ETH", ["120d", "Hor", "Fcast", "Elig", "Agreement", "FDM", "Recent flips"], 1),
    ("speeds perf 6m", ["6m", "Max DD", "Hold days", "Turn / cost", "Leave-one-out ΔSR"], 2),
    ("speeds performance 1y", ["1y", "Speed performance"], 2),
    ("attribution", ["summary", "30d", "Contributors", "Detractors"], 1),
    ("attr ticker 7d 2", ["ticker", "n=6", "Standalone SR", "avg |wt|", "Cost / funding"], 1),
    ("attr sector", ["sector", "Other", "Cost / funding"], 1),
    ("attribution strategy", ["TS gross", "XS gross", "Costs &amp; Slippage", "Netted Total"], 1),
    ("attr ETH 6m", ["ETH", "6m", "Standalone SR", "Risk", "Cost / funding"], 1),
    ("conflicts 2", ["2 conflicts", "TS−/Net+", "TS+/Net−", "TS leads", "ETH"], 1),
    ("regime", ["90d", "Observational", "Direction", "Breadth", "Dispersion", "Correlation",
                "Volatility", "Historical percentiles", "n=", "Ann ret", "Netted"], 2),
    ("eligibility", ["Universe", "Average FDM", "Cost gate", "Maturity"], 0),
    ("elig ETH", ["History", "Cost / cap", "0.13", "FDM", "Active speeds"], 0),
    ("div", ["1y", "Effective bets", "Diversification benefit", "Coin risk", "Sector risk", "60d"], 1),
    ("replay ETH 2025-10-10", ["2025-10-10", "2025-10-11", "Next-day return", "Contribution", "Held → target"], 1),
    ("forward", ["Post-freeze", CONFIG_ID, "Settled days", "tracking", "OOS Holdout 2026"], 0),
    ("today", ["FRESH", "01:00 UTC", "pending", "TS / XS", "Market regime", "Rebalance preview",
               "Conflicts", "7d winners", "7d losers", "Forward"], 0),
    ("risk usd 30d", ["Ex-ante vol", "Realized vol", "BTC beta", "Sector concentration", "Top risk"], 1),
    ("changes 2 7d", ["Target Δ", "Forecast Δ", "Rank Δ", "Driver"], 1),
    ("rebalance", ["One-way turnover", "Fee + slippage", "bps", "10% buffer skipped", "FLIP"], 0),
    ("pairs", ["Max DD", "Cumulative return", "Hedge vol reduction", "Concentration share", "Highest share"], 1),
    ("bc ETH 90d", ["Standalone SR", "Current target", "TS forecast", "XS percentile", "Contribution"], 4),
    ("manual", ["SIGNALS", "PORTFOLIO", "PERFORMANCE", "RESEARCH", "OPERATIONS", "/learn"], 0),
])
def test_command_reports(chat, command, phrases, charts):
    output = chat("/" + command)
    assert all(s.casefold() in output.casefold() for s in phrases), output
    if command.startswith(("speeds", "elig", "replay")):
        assert all(f"{n}d" in output for n in (20, 40, 80, 160, 320))
    if charts:
        tg._send_figures.assert_awaited_once()
        args, kwargs = tg._send_figures.await_args
        assert len(args[1]) == charts
        assert kwargs["cache_key"] == tg._chart_cache_key(chat.service.get_snapshot(), args[2])
    else:
        tg._send_figures.assert_not_awaited()


def test_replay_flip_change_and_invalid_dates(chat, snapshot):
    history = snapshot.ticker_history.copy()
    history.loc[("2025-12-12", "ETHUSDT"), "target_weight"] = -.4
    chat.service.get_snapshot = lambda: replace(snapshot, ticker_history=history)
    assert "Replay · 2025-12-13" in chat.tap("replay:ETHUSDT")
    history.loc[("2025-12-12", "ETHUSDT"), "target_weight"] = .4
    chat.service.get_snapshot = lambda: replace(snapshot, ticker_history=history)
    assert "Replay · 2025-12-13" in chat("replay ETH")
    assert "between 2025-01-01 and 2026-02-04" in chat("replay ETH 2023-01-01")
    assert "pending" in chat("replay ETH 2026-02-04")
    for command in ("bc", "why", "speeds", "replay"):
        assert "Choose a ticker" in chat(command)
        assert "No breakout history" in chat(command + " <invalid>")


def test_drawdown_conflict_and_forward(chat, snapshot):
    snapshot.manifest["config_frozen_at"] = "2026-01-31"
    snapshot.portfolio.loc["2026-02-02", "net_return"] = -.08
    snapshot.ticker_history.loc[("2026-02-02", "ETHUSDT"), "contribution"] = -.05
    snapshot.ticker_history.loc[(snapshot.data_cutoff, "BTCUSDT"), ["xs_weight", "target_weight"]] = [.3, .15]
    output = chat("attr drawdown 30d")
    assert all(s in output for s in ("Current drawdown", "2026-02-01 → 2026-02-03", "WORST COINS", "ETH",
                                     "-$5k", "TS gross", "Loss")), output
    assert "negative TS trend" in chat("why BTC")
    assert "1 of 6" in chat("conflicts")
    assert "Pre-freeze mean" in chat("forward")
    figure, = tg._send_figures.await_args.args[1]
    assert len(figure.data[0].x) == 3
    assert figure.data[1].y[-1] == pytest.approx(100000 * 1.0004**3)


@pytest.mark.parametrize("topic, value", [
    ("", "ETH"), ("ts", "+8.00"), ("xs", "ETH"), ("pairs", "ETHBTC"),
    ("buffer", "Held"), ("buffering", "Raw"), ("speeds", "/5 speeds"), ("fdm", "/5 speeds"),
    ("vol", "Annual vol"), ("regime", "Breadth"),
])
def test_learn_examples(chat, topic, value):
    text = chat("/learn " + topic)
    assert value in text and "Snapshot example · 2026-02-04" in text
    assert chat.msg.reply_text.await_args.kwargs["reply_markup"] == ui.learn_keyboard()


def test_every_keyboard_button(chat):
    for command, keyboard in [
        ("why ETH", ui.ticker_keyboard("ETHUSDT", active_tab="why")),
        ("today", ui.today_keyboard()), ("help", ui.help_keyboard()),
        ("learn", ui.learn_keyboard()), ("portfolio usd", ui.portfolio_keyboard("usd")),
        ("attr 90d", ui.attribution_keyboard("90d")),
    ]:
        chat(command)
        assert chat.msg.reply_text.await_args.kwargs["reply_markup"] == keyboard
        for row in keyboard.inline_keyboard:
            for button in row:
                output = chat.tap(button.callback_data)
                action, args = ui.decode_cb(button.callback_data)
                assert "Usage" not in output and "unavailable for this period" not in output
                if command == "why ETH":
                    assert "ETH" in output
                    assert chat.msg.reply_text.await_args.kwargs["reply_markup"] == ui.ticker_keyboard(
                        "ETHUSDT", active_tab=action)
                if action == "attr" and len(args) == 2:
                    assert f"{args[0]} · 90d" in output
                if action == "portfolio":
                    assert chat.msg.reply_text.await_args.kwargs["reply_markup"] == ui.portfolio_keyboard(
                        args[0] if args else "share")
    for invalid in ("~expired", "unknown:ETH", "", None, "why", "portfolio:bogus", "attr:strategy:invalid"):
        chat.tap(invalid, expired=True)


def test_mobile_unicode_and_large_values(chat, snapshot, monkeypatch):
    names = {"BTCUSDT": "币安人生USDT", "ETHUSDT": "1000PEPEUSDT"}
    history = snapshot.ticker_history.rename(index=names, level="symbol")
    history.loc[:, "price"] = .000012345678
    history.loc[:, "absolute_forecast"] = -19.99
    history.loc[:, "rank"] = 1.
    history.loc[:, "standalone_sr"] = -10.1
    chat.service.get_snapshot = lambda: replace(snapshot, ticker_history=history, isolated_pairs=None)
    monkeypatch.setattr(tg.positions_api, "get_futures_positions", lambda: [
        dict(symbol=symbol, notional=-500., positionSide="BOTH") for symbol in names.values()])
    for command in ("portfolio", "rebalance", "mom_sig_sr", "conflicts", "attr ticker", "changes", "portfolio_momo"):
        output = chat(command)
        assert "币安人生" in output and "1000PEPE" in output
    for name in names.values():
        assert "320d" in chat(f"speeds {name}")
    for column in ("absolute_forecast", "rank", "standalone_sr", "price"):
        history[column] = snapshot.ticker_history[column].to_numpy()
    chat.service.get_snapshot = lambda: replace(snapshot, ticker_history=history, isolated_pairs=None)
    text = chat("portfolio")
    assert "<pre>" in text and "币安人生" in text and "1000PEPE" in text


def test_in_memory_upload_and_chat_actions(monkeypatch):
    chat = SimpleNamespace(send_action=AsyncMock())
    message = SimpleNamespace(reply_photo=AsyncMock(), reply_media_group=AsyncMock())
    update = SimpleNamespace(message=message, effective_chat=chat)
    seen = []
    def render(figures, *, cache_key):
        seen.append(cache_key)
        return figures
    monkeypatch.setattr(tg, "render_figures_bytes", render)
    asyncio.run(tg._send_figures(update, [b"image"], "one", cache_key="key"))
    photo = message.reply_photo.await_args.kwargs["photo"]
    assert isinstance(photo, io.BytesIO) and photo.read() == b"image"
    chat.send_action.assert_awaited_once_with(ChatAction.UPLOAD_PHOTO)
    chat.send_action.side_effect = RuntimeError("ignored indicator")
    asyncio.run(tg._send_figures(update, [b"first", b"second"], "two"))
    media = message.reply_media_group.await_args.kwargs["media"]
    assert [m.media.input_file_content for m in media] == [b"first", b"second"]
    assert seen == ["key", None]


def test_exchange_rules_ttl_and_monkeypatch(snapshot, monkeypatch):
    calls = []
    def info(exchange):
        calls.append(exchange)
        return {"symbols": [dict(symbol="ETHUSDT", filters=[dict(filterType="LOT_SIZE", stepSize="3", minQty="3")])]}
    monkeypatch.setattr(tg.BinanceFuturesExchange, "_exchange_info", info)
    monkeypatch.setattr(tg, "_rules", {})
    monkeypatch.setattr(tg, "_exchange", None)
    monkeypatch.setattr(tg, "_expiry", 0)
    monkeypatch.setattr(tg, "monotonic", lambda: 100)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(tg._symbol_rules, [["ETHUSDT", "BTCUSDT"]] * 8))
    assert len(calls) == 1
    assert asyncio.run(tg._rounded_portfolio(snapshot)).set_index("symbol").at["ETHUSDT", "quantity"] == 399.
    monkeypatch.setattr(tg, "monotonic", lambda: 100 + 6 * 3600)
    asyncio.run(tg._rounded_portfolio(snapshot))
    assert len(calls) == 2
    monkeypatch.setattr(tg.BinanceFuturesExchange, "get_symbol_rules", lambda *_: SimpleNamespace(
        step_size=1., min_qty=1., min_notional=30000.))
    assert asyncio.run(tg._rounded_portfolio(snapshot)).quantity.eq(0).all()


def test_telegram_id_lists_and_authorization(monkeypatch):
    from momo_bot.config import load_settings

    monkeypatch.setenv("MOMO_TELEGRAM_ALLOWED_USER_IDS", "10, 11")
    monkeypatch.setenv("MOMO_TELEGRAM_ALLOWED_CHAT_IDS", "-20, -21")
    cfg = load_settings()
    assert cfg.telegram_allowed_user_ids == (10, 11) and cfg.telegram_allowed_chat_ids == (-20, -21)
    monkeypatch.setattr(tg, "settings", cfg)
    update = SimpleNamespace(effective_user=SimpleNamespace(id=10), effective_chat=SimpleNamespace(id=-21, type="group"))
    assert tg._is_authorized(update, sensitive_account=True)
    for user, chat in [(10, -22), (15, -21), (None, -21), (10, None)]:
        update.effective_user = SimpleNamespace(id=user) if user else None
        update.effective_chat = SimpleNamespace(id=chat) if chat else None
        assert not tg._is_authorized(update)
    monkeypatch.setattr(tg, "settings", replace(cfg, telegram_allowed_chat_ids=()))
    assert tg._is_authorized(update)
    monkeypatch.setenv("MOMO_TELEGRAM_ALLOWED_USER_IDS", "invalid")
    with pytest.raises(ValueError, match="ALLOWED_USER_IDS"):
        load_settings()


@pytest.mark.parametrize("command", ["portfolio_momo", "portfolio_breakout", "today"])
def test_denied_commands_never_read_data(command, monkeypatch):
    cfg = SimpleNamespace(telegram_allowed_user_ids=(9,) if command == "today" else (),
                          telegram_allowed_chat_ids=())
    monkeypatch.setattr(tg, "settings", cfg)
    monkeypatch.setattr(tg, "get_xsec20_service", lambda: pytest.fail("Snapshot access"))
    monkeypatch.setattr(bot, "_use_legacy", lambda *a: pytest.fail("Legacy access"))
    monkeypatch.setattr(tg.positions_api, "get_futures_positions", lambda: pytest.fail("Account access"))
    handlers = []
    app = SimpleNamespace(bot_data={}, add_handler=handlers.append)
    bot._register_commands(app)
    slash = next(h.callback for h in handlers if isinstance(h, CommandHandler) and command in h.commands)
    msg = SimpleNamespace(reply_text=AsyncMock())
    update = SimpleNamespace(message=msg, effective_message=msg, effective_user=SimpleNamespace(id=7),
                             effective_chat=SimpleNamespace(type="supergroup", id=-50))
    for args in ([], ["legacy"]):
        msg.text = " ".join([command, *args])
        context = SimpleNamespace(application=app, args=args)
        for handler in (slash, bot._dispatch_bare_command):
            asyncio.run(handler(update, context))
            msg.reply_text.assert_awaited_once_with("Unauthorized.")
            msg.reply_text.reset_mock()
    if command != "today":
        update.effective_chat.type = "private"
        assert tg._is_authorized(update, sensitive_account=True)


def test_polling_holds_lock_until_shutdown(tmp_path, monkeypatch, caplog):
    from momo_bot.process_lock import producer_lock

    monkeypatch.setattr(bot, "settings", replace(bot.settings, telegram_bot_token="dummy", data_dir=tmp_path,
                                                telegram_allowed_user_ids=(), telegram_allowed_chat_ids=()))
    path = tmp_path / "mom_break_bot.lock"
    def poll():
        with pytest.raises(RuntimeError, match="Another mom_break_bot instance is already running"):
            bot.main()
        raise RuntimeError("shutdown")
    monkeypatch.setattr(bot, "_run_polling", poll)
    with pytest.raises(RuntimeError, match="shutdown"):
        bot.main()
    assert caplog.text.count("MOMO_TELEGRAM_ALLOWED_USER_IDS") == 1
    with producer_lock(path):
        pass


def test_callback_authorization_and_double_taps(monkeypatch):
    now = [10.]
    monkeypatch.setattr(tg, "monotonic", lambda: now[0])
    monkeypatch.setattr(tg, "_CALLBACK_EXPIRY", {})
    monkeypatch.setattr(tg, "settings", SimpleNamespace(telegram_allowed_chat_ids=(-3,)))
    handler = AsyncMock()
    monkeypatch.setattr(tg, "today_command", handler)
    msg = SimpleNamespace(message_id=42, reply_text=AsyncMock())
    query = SimpleNamespace(message=msg, data=ui.encode_cb("today"), answer=AsyncMock())
    update = SimpleNamespace(callback_query=query, effective_user=SimpleNamespace(id=2))
    def tap():
        asyncio.run(tg.callback_handler(update, None))
    tap()
    query.answer.assert_awaited_once_with("Unauthorized.")
    handler.assert_not_awaited()
    update.effective_chat = SimpleNamespace(id=-3)
    tap()
    tap()
    handler.assert_awaited_once()
    now[0] += 2
    tap()
    update.effective_user.id = 3
    tap()
    assert handler.await_count == 3 and query.answer.await_count == 5


def test_warm_ticker_skips_builder_and_cache_is_snapshot_specific(snapshot, monkeypatch):
    from momo_bot import chart_theme as charts

    key = tg._chart_cache_key(snapshot, "ticker_ETHUSDT_all")
    other = replace(snapshot, portfolio=snapshot.portfolio.copy())
    assert key != tg._chart_cache_key(other, "ticker_ETHUSDT_all")
    assert key != tg._chart_cache_key(replace(snapshot, ticker_history=snapshot.ticker_history.copy()),
                                      "ticker_ETHUSDT_all")
    monkeypatch.setattr(charts, "_CHART_BYTES_CACHE", charts.OrderedDict())
    charts.set_cached_figures_bytes(key, [b"cached"])
    charts.get_cached_figures_bytes(key).clear()
    monkeypatch.setattr(tg, "_snapshot", AsyncMock(return_value=snapshot))
    monkeypatch.setattr(tg, "ticker_figures", lambda *a, **kw: pytest.fail("Plotly built on hit"))
    monkeypatch.setattr(tg, "render_figures_bytes", lambda *a, **kw: pytest.fail("PNG rendered on hit"))
    msg = SimpleNamespace(reply_text=AsyncMock(), reply_photo=AsyncMock())
    update = SimpleNamespace(message=msg)
    asyncio.run(tg.ticker_chart_command(update, SimpleNamespace(args=["ETH"])))
    assert msg.reply_photo.await_args.kwargs["photo"].read() == b"cached"
    sender = AsyncMock()
    monkeypatch.setattr(tg, "_send_figures", sender)
    asyncio.run(tg._send_cached_figures(update, stem="test", cache_key=key, build_figures=lambda: [1]))
    sender.assert_awaited_once_with(update, [1], "test", cache_key=key)


@pytest.mark.parametrize("failure", ["empty", "offline"])
def test_exchange_failure_retries_after_one_minute(monkeypatch, failure):
    calls, now = [], [0.]
    def metadata(exchange):
        calls.append(exchange)
        if len(calls) == 1:
            if failure == "offline":
                raise OSError
            return {"symbols": []}
        return {"symbols": [dict(symbol="ETHUSDT", filters=[dict(filterType="LOT_SIZE", stepSize="2")])]}
    monkeypatch.setattr(tg.BinanceFuturesExchange, "_exchange_info", metadata)
    monkeypatch.setattr(tg, "_exchange", None)
    monkeypatch.setattr(tg, "_rules", {})
    monkeypatch.setattr(tg, "_expiry", 0.)
    monkeypatch.setattr(tg, "monotonic", lambda: now[0])
    for now[0] in (0., 59.99):
        assert tg._symbol_rules(["ETHUSDT"])[0].step_size is None
    assert len(calls) == 1
    now[0] = 60.
    assert tg._symbol_rules(["ETHUSDT"])[0].step_size == 2.
    assert len(calls) == 2 and tg._expiry == 60 + 6 * 3600


def test_execution_mixed_iso_formats(chat, monkeypatch):
    rows = [dict(benchmark_open_ts=stamp, midnight_open_ts=stamp.replace("T01:", "T00:"),
                 execution_basis="0100utc", adv_tier="liquid", benchmark_shortfall_bps=4., fee_bps=5.)
            for stamp in ("2026-01-01T01:00:00Z", "2026-01-02T01:00:00.000+00:00", "2026-01-03T01:00Z")]
    monkeypatch.setattr(tg, "ExecutionTelemetryStore", lambda *a, **kw: SimpleNamespace(load_records=lambda: rows))
    assert "Overall · Benchmark · n=3" in chat("execution")
