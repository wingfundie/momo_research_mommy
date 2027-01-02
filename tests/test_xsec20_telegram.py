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
from telegram.error import TelegramError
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


def check_keyboard(markup):
    if markup is None:
        return []
    buttons = [b for row in markup.inline_keyboard for b in row]
    assert len(buttons) <= 4
    styles = [b.to_dict().get("style") for b in buttons]
    assert styles.count("primary") <= 1 and "danger" not in styles
    assert all(len(b.callback_data.encode()) <= 64 for b in buttons)
    return buttons


def checked_replies(msg, *, expanded=False, legacy=False):
    replies = []
    for call in msg.reply_text.await_args_list:
        text = call.args[0] if call.args else call.kwargs["text"]
        assert 0 < len(text) <= 4096
        assert "Loading Strategy A" not in text
        if not legacy:
            assert re.match(r"^<b>[^\n]*</b>(?:\n|$)", text), text
            assert text.count("<b>") == 1 and "<i>" not in text
        msg.buttons = check_keyboard(call.kwargs.get("reply_markup"))
        stack = []
        for close, tag in re.findall(r"<(/?)(\w+)>", text):
            if close:
                assert stack.pop() == tag
            else:
                stack.append(tag)
        assert not stack
        for block in re.findall(r"<pre>(.*?)</pre>", text, flags=re.S):
            lines = html.unescape(block).splitlines()
            assert expanded or len(lines) <= 14
            assert all(len(line) <= 34 and line.isascii() and line.isprintable() for line in lines), block
        replies.append(text)
    assert replies
    return "\n".join(replies)


def checked_rich(msg, *, expanded=False):
    msg.reply_text.assert_not_awaited()
    replies = []
    for call in msg.get_bot().do_api_request.await_args_list:
        assert call.args == ("sendRichMessage",)
        data = call.kwargs["api_kwargs"]
        assert data["chat_id"] == 42
        msg.buttons = check_keyboard(data["reply_markup"])
        text = data["rich_message"]["html"]
        assert text.startswith("<h3>") and text.endswith("</footer>") and "<i>" not in text
        assert len(text.encode()) <= 32768
        assert len(re.findall(r"<(?:h3|p|footer|details|summary|table|tr)\b", text)) <= 420
        for table in re.findall(r"<table[^>]*>(.*?)</table>", text, re.S):
            assert 1 <= table.count("<th") <= 5
            highlights = [row for row in re.findall(r"<tr>(.*?)</tr>", table) if "<b>" in row]
            assert len(highlights) <= 1
            if highlights:
                assert highlights[0].count("<b>") in (1, table.count("<th"))
        if not expanded:
            visible = re.sub(r"<details>.*?</details>", "", text, flags=re.S)
            for table in re.findall(r"<table[^>]*>(.*?)</table>", visible, re.S):
                assert table.count("<tr>") <= 13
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
    # Registry and keyboard sweeps must never launch the real producer.
    refresh = SimpleNamespace(request_refresh=lambda trigger: None, status=lambda: dict(
        enabled=True, last_trigger="scheduled", last_run_utc=pd.Timestamp("2027-01-02 00:03Z"),
        next_run_utc=pd.Timestamp("2027-01-02 01:06Z"), last_error=None))
    monkeypatch.setattr(tg, "get_refresh_manager", lambda: refresh)
    monkeypatch.setattr(tg, "settings", SimpleNamespace(telemetry_db_path=tmp_path / "fills.sqlite"))
    monkeypatch.setattr(bot, "settings", SimpleNamespace(
        momentum_price_data_path=tmp_path / "mom.pkl", breakout_price_data_path=tmp_path / "bo.pkl",
        breakout_pairs_params_path=tmp_path / "pairs.pkl", market_data_mode="websocket_closed_candles",
        auto_refresh_enabled=False,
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

    monkeypatch.setattr(ui, "settings", SimpleNamespace(telegram_rich_messages=False))
    room = SimpleNamespace(id=42, type="private", send_action=AsyncMock())

    def message(command=""):
        ui.settings.telegram_rich_messages = send.mode != "fallback"
        api = AsyncMock(side_effect=TelegramError("unsupported") if send.mode == "error" else None)
        client = SimpleNamespace(do_api_request=api)
        return SimpleNamespace(text=command, reply_text=AsyncMock(), get_bot=lambda: client)

    def output(msg, expanded=False):
        send.msg = msg
        if send.mode == "rich":
            return checked_rich(msg, expanded=expanded)
        if send.mode == "error":
            msg.get_bot().do_api_request.assert_awaited()
        else:
            msg.get_bot().do_api_request.assert_not_awaited()
        return checked_replies(msg, expanded=expanded, legacy="legacy" in msg.text)

    def send(command):
        msg = message(command)
        update = SimpleNamespace(message=msg, effective_message=msg, effective_chat=room)
        context = SimpleNamespace(application=app, args=None)
        if command.startswith("/"):
            name, *context.args = command[1:].split()
            asyncio.run(handlers[name](update, context))
        else:
            asyncio.run(bot._dispatch_bare_command(update, context))
        return output(msg)

    callback, = [h.callback for h in registered if isinstance(h, CallbackQueryHandler)]
    assert callback == tg.callback_handler

    def tap(data, *, expired=False):
        msg = message()
        query = SimpleNamespace(data=data, message=msg, answer=AsyncMock())
        context = SimpleNamespace(application=app, args=None)
        asyncio.run(callback(SimpleNamespace(callback_query=query, effective_chat=room), context))
        if expired:
            query.answer.assert_awaited_once_with("Button expired — re-run the command.", show_alert=False)
            msg.reply_text.assert_not_awaited()
            return
        query.answer.assert_awaited_once_with()
        assert context.args is None
        return output(msg, expanded=data.startswith("all:"))

    send.mode = "fallback"
    send.tap = tap
    send.app = app
    send.service = service
    return send


@pytest.mark.parametrize("mode", ["fallback", "rich", "error"])
def test_registry_and_bare_dispatch(chat, monkeypatch, mode):
    chat.mode = mode
    commands = set("model portfolio rebalance sleeves pairs execution risk performance perf distribution changes "
                   "health refresh manual help mc bc chart_breakout portfolio_momo portfolio_breakout breakout_pairs".split())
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
    assert next(x.description for x in menu if x.command == "performance") == "Historical returns, drawdown & benchmark"
    assert len(menu) <= 100 and all(re.fullmatch("[a-z0-9_]{1,32}", x.command) and len(x.description) <= 256 for x in menu)
    assert {"why", "today", "learn", "speeds", "attribution", "pairs", "breakout_pairs", "execution", "sleeves", "bc"} <= {entry.command for entry in menu}


@pytest.mark.parametrize("name", ["mom_sig_str", "mom_sig_sr", "breakout_sig_str", "breakout_sig_sr", "mc ETH", "bc ETH"])
def test_strategy_a_ticker_sr(chat, name, snapshot):
    computed = tg._standalone_sharpe(snapshot, None)["ETHUSDT"]
    assert np.isfinite(computed) and computed != 1.75
    output = chat("/" + name)
    assert all(word in output for word in ("Strategy A", "SR", f"{computed:.2f}"))
    short = chat(name + " 7d")
    assert "– standalone SR" in short or re.search(r"ETH .* -\s*</pre>", short)
    assert "45d" in chat(name + " 45d")


@pytest.mark.parametrize("mode", ["fallback", "rich", "error"])
def test_performance_alias(chat, mode):
    chat.mode = mode
    for args in ("", " 90d", " 1y BTC"):
        text = chat("/performance" + args)
        assert text == chat("/perf" + args) == chat("perf" + args)
        assert ("Beat BTC" in text or "Trailed BTC" in text) if "BTC" in args else "max DD" in text


def test_account_uses_net_alignment(chat, monkeypatch):
    output = chat("/portfolio_breakout")
    assert "All 1 positions aligned with the model" in output
    assert "ETH +1.0 +20.0 +19.0" in " ".join(output.split())
    positions = [
        dict(symbol="ETHUSDT", positionSide="LONG", notional=1000.),
        dict(symbol="ETHUSDT", positionSide="SHORT", notional=3000.),
        dict(symbol="BTCUSDT", positionSide="BOTH", notional=5000.),
        dict(symbol="EXTRAUSDT", positionSide="BOTH", notional=300.),
    ]
    monkeypatch.setattr(tg.positions_api, "get_futures_positions", lambda: positions)
    output = chat("/portfolio_momo")
    assert "2 of 2 positions against the model" in output
    assert "ETH -2.0 +20.0 +22.0 BTC +5.0 -10.0 -15.0" in " ".join(output.split())
    assert chat.tap("account") == output
    chat.mode = "rich"
    rich = chat("portfolio_breakout")
    for phrase in ("<b>+22.0</b>", "TS / XS signals", "BTC: TS short, XS long", "Unsupported positions", "EXTRA"):
        assert phrase in rich
    positions.clear()
    assert "No open Binance futures positions" in chat("portfolio_momo")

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
    assert "isolated BTC crosses" in chat("pairs legacy")
    pd.to_pickle({}, bot.settings.breakout_pairs_params_path)
    assert "old engine" in chat("breakout_pairs legacy")


def test_isolated_pairs_and_primary_book(chat, snapshot):
    output = chat("/pairs")
    assert output == chat("breakout_pairs") == chat("/breakout_pairs")
    for name in ("ETHBTC", "SOLBTC", "XRPBTC", "HYPEBTC", "ZECBTC"):
        assert output.count(name) >= 2
    assert "ETHBTC +10.0 -12.0 20.0 +8.5" in " ".join(output.split())
    assert "Strategy 28 · separate from primary portfolio" in output
    primary = [chat("/portfolio"), chat("/rebalance")]
    assert "1 longs, 1 shorts · 30.0% gross · +10.0% net" in primary[0]
    assert "TS 40.0% · XS 10.0%" in primary[0]
    assert "FLIP" in primary[1] and "-20000" in primary[1] and "INCREASE" in primary[1]
    chat.service.get_snapshot = lambda: replace(snapshot, isolated_pairs=None)
    assert "No isolated pairs" in chat("pairs")
    assert primary == [chat("portfolio"), chat("rebalance")]


def test_pairs_use_lagged_gross_legs_and_only_settled_returns(chat, snapshot):
    ledger = snapshot.isolated_pairs.assign(alt_return=0., btc_return=0., net_return=-.01)
    eth = ledger.pair.eq("ETHBTC")
    ledger.loc[eth & ledger.timestamp.eq(snapshot.portfolio.index[-3]), "alt_weight"] = .25
    ledger.loc[eth & ledger.timestamp.ge(snapshot.portfolio.index[-2]), "alt_return"] = .1
    current = replace(snapshot, isolated_pairs=ledger)
    chat.service.get_snapshot = lambda: current
    assert "ETHBTC 2.5" in " ".join(chat("pairs").split())
    chart, = tg._send_figures.await_args.args[1]
    line = next(t for t in chart.data if t.name == "ETHBTC")
    assert line.y[-2] == pytest.approx(.025)
    assert np.isnan(line.y[-1])
    assert analytics.get_analytics(current).pairs_diagnostics()["returns"].ETHBTC.iloc[-2] == -.01


def test_model_health_and_dynamic_sizing(chat, snapshot):
    chat.mode = "rich"
    model = chat("/model")
    for word in (MODEL, CONFIG_ID, "20-320d", "25%", "3x", "01:00 UTC", "10%", "$100k", "display-only",
                 "Design 22-24", "OOS 2025", "OOS 2026", "Full 22+", "365", "aggregates"):
        assert word in model
    assert "PENDING · 01:00 UTC settles after 01:05" in chat("health")
    assert "PENDING · Net long" in chat("today")
    snapshot.manifest.update(portfolio_value=50000., execution_basis="0000utc", target_vol=.18,
                             gross_cap=1.5, incomplete_final_open=False, config_id="test-config")
    chat.service.is_stale = lambda _: True
    chat.service.get_snapshot = lambda: replace(snapshot)
    for cmd in ("portfolio", "rebalance", "model", "health", "bc ETH 1y", "today"):
        output = chat(cmd)
        assert "STALE" in output and "00:00 UTC" in output
        if cmd in ("portfolio", "model"):
            assert "$50k" in output
    assert "test-config" in chat("model") and "18% vol target · 1.5x cap" in chat("model")
    assert "-10000" in chat("rebalance")
    assert "$15k gross · +$5k net" in chat("portfolio usd")


@pytest.mark.parametrize("mode", ["fallback", "rich"])
def test_healthy_reports_omit_normal_status_noise(chat, snapshot, mode):
    chat.mode = mode
    snapshot.manifest.update(incomplete_final_open=False, exec_0100utc_coverage={"exact_fraction": .99})
    for cmd in ("today", "health", "forward"):
        text = chat(cmd)
        for unwanted in ("FRESH", "STALE", "PENDING", "0 days", "Missing final", "Refresh fallback"):
            assert unwanted not in text
    assert "99.0% exact" in chat("health")
    assert "Forward" not in chat("today")
    assert [b.text for b in chat.msg.buttons] == ["Rebalance 2", "Conflicts 2", "Portfolio", "Perf 1y"]


def test_sleeves_and_execution_alignment(chat, snapshot):
    chat.mode = "rich"
    text = chat("sleeves")
    assert all(name in text for name in ("History · all", "TS/XS before costs", "Netted after costs",
                                          "Exposure now (%)", "30d", "90d", "1y", "60d corr"))
    assert text.count("<b>Netted</b>") == 2
    assert "6m" in chat("sleeves 6m")
    chat.mode = "fallback"
    # Seven calendar days ending on an unsettled open contain six settled returns.
    assert "Pairs 0.6" in " ".join(chat("/sleeves 7d").split())
    pairs = snapshot.isolated_pairs.copy()
    pairs.loc[pairs.timestamp == snapshot.data_cutoff, "alt_weight"] = 10.
    chat.service.get_snapshot = lambda: replace(snapshot, isolated_pairs=pairs)
    assert "Pairs 0.6" in " ".join(chat("sleeves 7d").split())
    missing = snapshot.ticker_history.copy()
    missing.loc[(snapshot.data_cutoff, "ETHUSDT"), "exec_price_0100"] = np.nan
    chat.service.get_snapshot = lambda: replace(snapshot, ticker_history=missing)
    assert "Pairs 0.5" in " ".join(chat("sleeves 7d").split())


def test_execution_is_read_only(chat):
    path = tg.settings.telemetry_db_path
    empty = chat("/execution")
    assert "No execution fills" in empty and str(path) not in empty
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
    for key in ("Mean", "Med", "P95", "Execution", "Total"):
        assert key in result
    assert (path.read_bytes(), path.stat().st_mtime_ns) == original
    chat.mode = "rich"
    assert "thin" in chat("execution") and "liquid" in chat("execution")
    store = ExecutionTelemetryStore(path)
    store.log_execution(strategy_id=MODEL, symbol="ETHUSDT", side=1, target_qty=1, filled_qty=1,
                        signal_close_ts=stamp, signal_close_price=100., midnight_open_ts=stamp,
                        midnight_open_price=100., submit_ts=stamp, submit_mid_price=101.1, fill_ts=stamp,
                        vwap_fill_price=101.2, fee_bps=5., adv_tier="A&B", benchmark_open_price=101.,
                        benchmark_open_ts="2026-01-01T01:00:00Z")
    original = path.read_bytes(), path.stat().st_mtime_ns
    result = chat("/execution")
    for item in ("01:00 shortfall +19.80 bps", "overnight +100.00 bps", "Submit", "+9.90", "Shortfall",
                 "A&amp;B", "Legacy midnight · 3 fills"):
        assert item in result
    assert (path.read_bytes(), path.stat().st_mtime_ns) == original
    path.write_bytes(b"invalid")
    assert "unavailable" in chat("execution")


@pytest.mark.parametrize("mode", ["fallback", "rich", "error"])
@pytest.mark.parametrize("command, action", [
    ("portfolio", "all:portfolio:share"), ("portfolio usd", "all:portfolio:usd"),
    ("rebalance", "all:rebalance"), ("conflicts", "all:conflicts")])
def test_large_portfolio_keeps_every_row(chat, snapshot, mode, command, action):
    chat.mode = mode
    ticker = pd.concat([snapshot.latest.loc[["ETHUSDT"]]] * 325)
    names = [f"COIN{i}" for i in range(len(ticker))]
    ticker.index = pd.MultiIndex.from_product([[snapshot.data_cutoff], [f"{s}USDT" for s in names]],
                                             names=["timestamp", "symbol"])
    chat.service.get_snapshot = lambda: replace(snapshot, ticker_history=ticker)
    output = chat(command)
    if mode != "rich":
        assert output.count("COIN") == 12
    button, = [b for b in chat.msg.buttons if b.callback_data == action]
    assert button.text == "Show all 325"
    output = chat.tap(button.callback_data)
    assert sorted(re.findall(r"COIN\d+", output)) == sorted(names)
    assert "Showing " not in output and "…and " not in output
    assert not any(b.callback_data.startswith("all:") for b in chat.msg.buttons)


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
    ("why ETH full", ["ETH LONG +20.0%", "Universe mean", "Final target", "Drifted held", "Band"], 1),
    ("speeds ETH", ["120d", "Hor", "Fcast", "Gate", "FDM"], 1),
    ("speeds perf 6m", ["6m before XS", "DD%", "Turn", "dSR"], 2),
    ("speeds performance 1y", ["1y before XS", "after costs"], 2),
    ("attribution", ["30d net", "leads", "lags"], 1),
    ("attr ticker 7d 2", ["7d net", "P&amp;L%", "Cost", "Risk%"], 1),
    ("attr sector", ["sector", "Other", "Avg%"], 1),
    ("attribution strategy", ["TS gross", "XS gross", "Costs", "Netted"], 1),
    ("attr ETH 6m", ["ETH 6m contribution", "standalone SR", "Risk%", "Cost"], 1),
    ("conflicts 2", ["2 sleeve conflicts", "negative trends held long", "ETH"], 1),
    ("regime", ["90d", "Observational", "Direction", "Breadth", "Dispersion", "Corr 30d", "Vol%", "Dir"], 2),
    ("eligibility", ["pass all 5 speeds", "avg FDM", "Cost", "Hist"], 0),
    ("elig ETH", ["Days", "Cost", "0.13", "FDM", "/5 speeds"], 0),
    ("div", ["1y", "risk bets", "Vol cut", "Top coin risk", "60d"], 1),
    ("replay ETH 2025-10-10", ["10 Oct", "11 Oct 25", "Next-day %", "Contrib %", "Final target"], 1),
    ("forward", ["awaiting first settled", CONFIG_ID, "OOS 2026"], 0),
    ("today", ["01:00 UTC", "PENDING", "TS / XS", "Rebalance", "conflicts", "7d best / worst"], 0),
    ("risk usd 30d", ["forecast vol", "realized", "BTC beta", "Sector exposure", "Top risk"], 1),
    ("changes 2 7d", ["Largest 7d move", "dTgt%", "dFct", "Why"], 1),
    ("rebalance", ["turnover", "est. cost", "bps", "10% buffer", "FLIP"], 0),
    ("pairs", ["DD%", "Ret%", "Hdg%", "Share", "Positions now"], 1),
    ("bc ETH 90d", ["Standalone SR", "Target %", "TS forecast", "XS pct", "Contrib %"], 4),
    ("manual", ["Daily", "Explain", "Portfolio", "Performance", "Research", "learn"], 0),
])
def test_command_reports(chat, command, phrases, charts):
    output = chat("/" + command)
    assert all(s.casefold() in output.casefold() for s in phrases), output
    if command.startswith(("speeds", "elig", "why")):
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
    assert "13 Dec: ETH" in chat.tap("replay:ETHUSDT")
    history.loc[("2025-12-12", "ETHUSDT"), "target_weight"] = .4
    chat.service.get_snapshot = lambda: replace(snapshot, ticker_history=history)
    assert "13 Dec: ETH" in chat("replay ETH")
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
    assert all(s in output for s in ("Active drawdown", "1 Feb to 3 Feb", "ETH", "-5.00")), output
    assert "XS outweighs negative TS" in chat("why BTC")
    assert "1 negative trends held long" in chat("conflicts")
    assert "over 3d" in chat("forward")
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
    assert value in text and "Snapshot example · 4 Feb" in text
    assert [b.text for b in chat.msg.buttons] == ["TS", "XS", "Buffer", "Speeds"]


def test_every_keyboard_button(chat):
    for command in ("why ETH", "today", "help", "learn", "portfolio usd 90d", "attr 90d", "speeds ETH",
                    "speeds perf", "perf", "sleeves", "rebalance", "bc ETH", "replay ETH", "conflicts",
                    "health", "model", "forward", "div", "risk", "elig", "elig ETH", "pairs", "regime"):
        chat(command)
        for button in chat.msg.buttons:
            output = chat.tap(button.callback_data)
            action, args = ui.decode_cb(button.callback_data)
            assert "Use /" not in output and "unavailable for this period" not in output
            if command == "why ETH":
                assert "ETH" in output
            if action == "attr" and len(args) == 2:
                assert "90d" in output or "No settled" in output
            if action == "portfolio":
                assert "gross" in output
    for invalid in ("~expired", "unknown:ETH", "", None, "why", "portfolio:bogus", "attr:strategy:invalid",
                    "all:portfolio", "all:account", "all:portfolio:other", "all:rebalance:extra", "account:foo"):
        chat.tap(invalid, expired=True)


def test_account_callback_checks_chat_and_user(chat, monkeypatch):
    query = SimpleNamespace(message=SimpleNamespace(reply_text=AsyncMock()), data="account", answer=AsyncMock())
    update = SimpleNamespace(callback_query=query, effective_user=SimpleNamespace(id=9),
                             effective_chat=SimpleNamespace(id=-50, type="group"))
    with monkeypatch.context() as patch:
        patch.setattr(tg, "get_xsec20_service", lambda: pytest.fail("snapshot access"))
        asyncio.run(tg.callback_handler(update, None))
        query.answer.assert_awaited_once_with("Unauthorized.")
    tg.settings.telegram_allowed_user_ids = (9,)
    asyncio.run(tg.callback_handler(update, None))
    assert "aligned with the model" in checked_replies(query.message)


@pytest.mark.parametrize("mode", ["rich", "fallback", "error"])
def test_mobile_unicode_and_large_values(chat, snapshot, monkeypatch, mode):
    chat.mode = mode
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
        assert ("币安人生" if mode == "rich" else "SYM-") in output, output
        assert ("1000PEPE" if mode == "rich" else "1000P") in output, output
    for name in names.values():
        assert "320d" in chat(f"speeds {name}")
    for column in ("absolute_forecast", "rank", "standalone_sr", "price"):
        history[column] = snapshot.ticker_history[column].to_numpy()
    chat.service.get_snapshot = lambda: replace(snapshot, ticker_history=history, isolated_pairs=None)
    text = chat("portfolio")
    assert ("币安人生" if mode == "rich" else ui.ascii_coin("币安人生USDT")) in text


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


@pytest.mark.parametrize("command", ["portfolio_momo", "portfolio_breakout", "refresh", "today"])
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
    assert "(3 fills)" in chat("execution")
