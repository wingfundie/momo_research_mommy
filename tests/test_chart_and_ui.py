import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from html import unescape
from io import BytesIO
import re
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import AsyncMock
from xml.etree import ElementTree

import numpy as np
import pandas as pd
from PIL import Image
import plotly.graph_objects as go
import pytest
from telegram.constants import ParseMode
from telegram.error import TelegramError

from momo_bot import chart_theme as charts
from momo_bot import config
from momo_bot import telegram_ui as ui


HORIZONS = [20, 40, 80, 160, 320]


@pytest.fixture
def history():
    index = pd.date_range("2025-01-01", periods=130, tz="UTC")
    t = np.arange(len(index)) / 11
    return pd.DataFrame(dict(price=1400 + 20 * t + 10 * np.cos(t), ts_forecast=8 * np.sin(t),
                             rank=.5 + np.sin(t) / 2, held_weight=.05 * np.sin(t),
                             ts_weight=.08 * np.sin(t), xs_weight=.03 * np.cos(t),
                             target_weight=.05 * np.sin(t + .1), standalone_return=.005 * np.cos(t),
                             contribution=.0003 * np.sin(t + 1)), index=index)


def check_png(data):
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    with Image.open(BytesIO(data)) as im:
        assert im.size == (1600, 900)
        assert im.getpixel((0, 0))[:3] == (16, 19, 28)
        assert im.getpixel((800, 9))[:3] == (38, 49, 61)


def check_charts(figures):
    assert all(isinstance(fig, go.Figure) and fig.layout.paper_bgcolor == charts.CANVAS for fig in figures)
    images = charts.render_figures_bytes(figures)
    assert len(images) == len(figures)
    for data in images:
        check_png(data)


def test_cold_and_cached_ticker_render(history):
    charts._CHART_BYTES_CACHE.clear()
    figures = charts.ticker_figures(history, "ETHUSDT")
    assert len(figures) == 3
    assert figures[0].data[-1].name == "Cumulative contribution"
    key = "test/ETH/130d"
    start = perf_counter()
    images = charts.render_figures_bytes(figures, cache_key=key)
    cold = perf_counter() - start
    start = perf_counter()
    again = charts.render_figures_bytes(figures, cache_key=key)
    warm = perf_counter() - start
    assert cold < 2.5 and warm < .02
    assert again == images and again is not images
    print(f"3 ticker PNGs: {cold:.4f}s cold, {warm * 1e6:.1f}us cached")
    for image in images:
        check_png(image)


def test_original_charts_and_file_export(history, tmp_path):
    portfolio = history.assign(long_exposure=.5, short_exposure=-.3, gross_exposure=.8, net_exposure=.2)
    positions = pd.DataFrame(dict(symbol=["ETHUSDT", "币安人生USDT"], target_weight=[.05, -.1],
                                  target_change=[.001, -.01], target_notional=[5000, -10000]))
    figs = [charts.portfolio_figure(positions, unit="usd"), charts.changes_figure(positions),
            charts.risk_figure(portfolio), charts.signal_distribution_figure(
                history[["ts_forecast", "rank"]], period_label="130d"),
            *charts.performance_figures(history.standalone_return, benchmark_returns=history.contribution,
                                        benchmark_name="ETH")]
    check_charts(figs)
    files = charts.export_figures(figs[:2], tmp_path / "nested", "out")
    assert [p.name for p in files] == ["out_1.png", "out_2.png"]
    for path in files:
        check_png(path.read_bytes())


def test_position_and_horizon_charts(history):
    horizons = pd.DataFrame({h: history.ts_forecast.shift(i) for i, h in enumerate(HORIZONS)})
    ticker = charts.ticker_figures(history.assign(contribution=0), "ETHUSDT", horizons=horizons)
    assert len(ticker) == 4 and len(ticker[0].data) == 2
    assert len(ticker[-1].data[-1].x) == 3
    assert [t.name for t in ticker[-1].data[:5]] == [f"{h}d" for h in HORIZONS]
    why = charts.why_figure(dict(symbol="ETHUSDT", ts_weight=.09, xs_weight=-.02,
                                unbuffered_target_weight=.07, target_weight=.06, prev_held_weight=.05,
                                ts_forecast=5, universe_forecasts=pd.Series([-4, -2, 0, 4, 7])))
    rows = [dict(horizon=h, eligible=h != 320, annual_turnover=h / 10,
                 standalone_sharpe=1.2, marginal_sharpe_delta=-.2) for h in HORIZONS]
    speeds = charts.speeds_figure(dict(symbol="ETHUSDT", horizons=rows,
                                       history_df=horizons.add_prefix("fc_").assign(combined=history.ts_forecast)))
    assert speeds.data[0].marker.color[-1] == charts.SLATE
    performance = charts.speeds_performance_figure(dict(horizons=rows, correlation_matrix=horizons.corr()))
    assert performance[1].data[0].z.shape == (5, 5)
    scatter = pd.DataFrame(dict(symbol=["BTCUSDT", "ETHUSDT"], ts_forecast=[-6., 12.], xs_weight=[.1, .02]))
    conflicts = charts.conflicts_figure(dict(scatter=scatter, top=scatter.iloc[:1]))
    check_charts([ticker[-1], why, speeds, *performance, conflicts])


def test_attribution_and_regimes(history):
    table = pd.DataFrame(dict(contribution_usd=[150, -13]), index=["ETHUSDT", "BTCUSDT"])
    series = pd.DataFrame(dict(portfolio_contribution=history.contribution.cumsum(),
                               standalone_return=(1 + history.standalone_return).cumprod() - 1))
    attrs = dict(tickers=table, sectors=table, series=series, symbol="ETHUSDT",
                 strategy={"TS gross": .1, "XS gross": -.04, "Costs & Slippage": -.01,
                           "Funding": .001, "Netted Total": .051})
    figs = [charts.attribution_figure(dict(attrs, mode=mode), manifest={"portfolio_value": 20000})
            for mode in ("summary", "ticker", "sector", "drawdown", "strategy", "single_ticker")]
    assert figs[-1].data[0].y[-1] == pytest.approx(series.portfolio_contribution.iloc[-1] * 20000)
    buckets = pd.DataFrame(dict(bucket=["High volatility", "Low volatility"], ts_sharpe=[1, .5],
                                xs_sharpe=[1.3, -.2], net_sharpe=[1.4, .7]))
    frame = history.assign(direction=history.ts_forecast, breadth=history["rank"] * 100,
                           dispersion=history.ts_forecast.abs(), correlation=history["rank"])
    figs.extend(charts.regime_figure(dict(history=frame, bucket_performance=buckets)))
    check_charts(figs)


def test_sleeves_pairs_risk_and_replay(history):
    equity = pd.DataFrame({key: 1 + history.ts_weight * i for i, key in enumerate(
        ["TS", "XS", "Netted Total", "Isolated Pairs"], 1)})
    rolling = history.ts_weight.rolling(60).corr(history.xs_weight)
    sleeves = charts.sleeves_figure(dict(equity=equity, rolling_corr_60d=rolling))
    crosses = ["ETHBTC", "SOLBTC", "XRPBTC", "HYPEBTC", "ZECBTC"]
    levels = pd.DataFrame({pair: 1 + history.xs_weight * i for i, pair in enumerate(crosses, 1)})
    pairs = pd.DataFrame(dict(pair=crosses, alt_weight=.05, btc_weight=-.08, concentration_share=.2))
    crosses_fig = charts.pairs_figure(dict(pairs=pairs, equity=levels))
    assert len(crosses_fig.data) == 7
    assert crosses_fig.data[0].y[-1] == pytest.approx(levels.ETHBTC.iloc[-1] - 1)
    panel = pd.DataFrame(dict(correlation=rolling, benefit=history["rank"]))
    risk = charts.diversification_figure(dict(history=panel, risk_share={"ETH": .42, "BTC": .58}))
    assert risk.data[-1].name == "Diversification benefit"
    replay = charts.replay_figure(dict(context=history, symbol="ETHUSDT", date=history.index[61]))
    assert len(replay.data[0].x) == 91
    assert len(replay.layout.shapes) == 2
    assert all(s.x0 == history.index[61].isoformat() for s in replay.layout.shapes)
    check_charts([sleeves, crosses_fig, risk, replay])


def test_threaded_rendering_and_lru(history, monkeypatch):
    monkeypatch.setattr(charts, "_CACHE_SIZE", 2)
    monkeypatch.setattr(charts, "_CHART_BYTES_CACHE", charts.OrderedDict())
    fig = charts.ticker_figures(history, "ETHUSDT")[1]
    render = charts._render_plotly_to_png_bytes
    calls = []

    def counted(figure):
        calls.append(figure)
        return render(figure)

    monkeypatch.setattr(charts, "_render_plotly_to_png_bytes", counted)
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda key: charts.render_chart_bytes(fig, cache_key=key), ["a", "b", "a"]))
    assert results[0] == results[1] == results[2]
    assert len(calls) == 2
    charts.render_chart_bytes(fig, cache_key="a")
    charts.render_chart_bytes(fig, cache_key="c")
    assert list(charts._CHART_BYTES_CACHE) == ["a", "c"]


def test_stack_reference_bands_and_markers(history):
    bars = go.Figure([go.Bar(x=["A", "B"], y=[4, 3]), go.Bar(x=["B", "C"], y=[3, 2])])
    bars.update_layout(barmode="stack")
    charts.apply_chart_theme(bars, title="Components", eyebrow="Allocation")
    scatter = go.Figure(go.Scatter(x=history.index, y=history.price, mode="lines+markers",
                                   marker_size=4, line_dash="dot"))
    scatter.add_hrect(y0=1450, y1=1500, fillcolor=charts.BLUE, opacity=.25)
    scatter.add_vrect(x0=history.index[30], x1=history.index[50], fillcolor=charts.GOLD, opacity=.12)
    scatter.add_annotation(x=history.index[20], y=1450, text="Signal")
    charts.apply_chart_theme(scatter, title="Price", eyebrow="Replay", date_axis=True)
    check_charts([bars, scatter])


def test_mobile_width():
    assert ui.display_width("币安人生") == 8
    assert ui.display_width("e\u0301") == 1
    assert ui.clean_coin("币安人生USDT") == "币安人生"
    assert ui.clean_coin("FARTCOINUSDT", 5) == "FART…"
    assert ui.pad_display("币安", 6, "right") == "  币安"
    assert ui.truncate_display("币安", 2) == "…"
    rows = [[coin, "+10000.95%", "$9,234,567,890", "-12.89"] for coin in
            ["币安人生", "1000SHIB", "FARTCOIN", "a <b>&\n" * 8]]
    for limit in (12, 24, 34, 38):
        table = ui.mobile_table(["Coin", "Weight", "Notional", "SR"], rows, max_width=limit)
        assert table.startswith("<pre>") and table.endswith("</pre>")
        lines = unescape(table[5:-6]).splitlines()
        assert len(lines) == len(rows) + 2
        assert all(ui.display_width(line) <= limit for line in lines)
    assert ui.fmt_pct(.0152, decimals=2) == "+1.52%"
    assert ui.fmt_money(1520, compact=True) == "$1.52k"
    assert ui.fmt_money(2400, signed=True, compact=True) == "+$2.4k"
    assert ui.fmt_money(100000) == "$100,000"
    assert list(map(ui.fmt_qty, [30200, 685000, 56.9, .024])) == ["30.2k", "685k", "56.9", "0.024"]
    assert ui.bar_meter(.625) == "▓▓▓▓▓░░░"
    assert list(map(ui.side_dot, ["LONG", -1, 0])) == ["🟢", "🔴", "⚪"]
    assert ui.fmt_num(np.nan) == "—"


def test_mobile_pagination():
    header = ui.card_header("Positions & exposures", "Past <30d>", badge="Live")
    cards = ui.card_list([dict(symbol=f"币安{i}USDT", weight=.0152, notional=1520, ts=-4.1, xs=.79,
                               sr=1.4, badge="⚡") for i in range(275)])
    assert all(len(card.splitlines()) == 2 for card in cards)
    assert all(ui.display_width(line) <= 34 for card in cards for line in re.sub("<[^>]+>", "", card).splitlines())
    blocks = [ui.section_header("PnL"), ui.kv_lines([("Gross", "1 < 3")], quote=True),
              ui.callout("Long & short", "Summary"), *cards, "<blockquote><pre><code>" + "&amp;"*2100 +
              "</code></pre></blockquote>"]
    pages = ui.paginate_html(header, blocks, max_chars=5000)
    assert "".join(pages).count("币安") == len(cards)
    assert "".join(pages).count("&amp;") >= 2100
    sections = [("Top <coins>", ["Ticker  Weight", "─"*18] + [f"ASSET{i}  +12.3%" for i in range(290)])]
    pre = ui.paginate_pre_sections(header, sections, max_chars=400)
    assert all("Ticker  Weight" in page and "Top &lt;coins&gt;" in page and len(page) <= 400 for page in pre)
    assert "".join(pre).count("ASSET") == 290
    assert len(pages) > 1 and len(pre) > 1
    for page in pages + pre:
        assert page.startswith(header) and len(page) <= 4096
        ElementTree.fromstring(f"<root>{page}</root>")


def test_callback_limits_and_keyboards():
    for coin in ("ETHUSDT", "币安人生" * 40, "A:B", "x" * 60, "x" * 61):
        data = ui.encode_cb("why", coin)
        assert len(data.encode("utf-8")) <= 64
        assert ui.decode_cb(data) == ("why", [coin])
    with pytest.raises(ValueError):
        ui.decode_cb("界" * 22)
    ticker = ui.ticker_keyboard("ETHUSDT")
    assert [len(row) for row in ticker.inline_keyboard] == [2] * 4
    assert [ui.decode_cb(key.callback_data)[0] for row in ticker.inline_keyboard for key in row] == [
        "why", "speeds", "perf", "attr", "elig", "risk", "replay", "chart"]
    for keyboard in [ui.today_keyboard(), ui.help_keyboard(), ui.portfolio_keyboard(),
                     ui.learn_keyboard(), ui.attribution_keyboard()]:
        for row in keyboard.inline_keyboard:
            assert all(ui.decode_cb(key.callback_data)[0] for key in row)


def test_bridge_raw_values_drift_line_and_display_reconciliation():
    fig = charts.why_figure(dict(symbol="ETHUSDT", ts_raw_weight=-.00314, ts_weight=-.00465, xs_weight=.01986,
                                unbuffered_target_weight=.01672, target_weight=.01521, drifted_prior_weight=.013,
                                prev_held_weight=.012, ts_forecast=-4., universe_forecasts=[-4, 0, 1]))
    bridge = fig.data[0]
    assert list(bridge.x) == ["TS Raw", "XS", "Unbuffered Sum", "Buffer Δ", "Buffered Target"]
    assert bridge.y[0] == -.00314
    for values in (bridge.y, [float(s.rstrip("%")) for s in bridge.text]):
        ts, xs, raw, delta, target = values
        assert ts + xs == pytest.approx(raw) and raw + delta == pytest.approx(target)
    assert fig.layout.shapes[0].y0 == .013 and fig.layout.shapes[0].line.dash == "dash"


def test_dense_conflicts_avoid_all_markers_and_other_labels():
    names = ["AAVE", "UNI", "ETH", "ENA", "CAKE", "XMR", "CC", "TRX"]
    frame = pd.DataFrame(dict(symbol=[s + "USDT" for s in names], ts_forecast=-1., xs_weight=.01))
    fig = charts.conflicts_figure(dict(scatter=frame, top=frame))
    labels = [a for a in fig.layout.annotations if a.showarrow]
    assert {a.text for a in labels} == set(names)
    for i, a in enumerate(labels):
        assert abs(a.ay) >= 25 or abs(a.ax) >= 38
        for b in labels[:i]:
            assert abs(a.ay - b.ay) >= 29 or abs(a.ax - b.ax) >= 50
    assert charts.render_chart_bytes(fig).startswith(b"\x89PNG")


def test_report_number_formats():
    for formatter in (ui.fmt_signed, ui.fmt_plain, ui.fmt_dollars):
        for missing in (None, np.nan, np.inf, -np.inf, "bad"):
            assert formatter(missing) == "–"
            assert formatter(missing, ascii_only=True) == "-"
    for formatter in (ui.fmt_signed, ui.fmt_plain):
        for value in (-0., -.04, 0., .04):
            assert formatter(value) == "0.0"
            assert formatter(value, 0) == "0"
            assert formatter(value, 2) != "-0.00"
    assert ui.fmt_signed(17.6) == "+17.6"
    assert ui.fmt_signed(-17.6) == "-17.6"
    assert ui.fmt_plain(1.22, 2) == "1.22"
    assert ui.fmt_plain(-.42, 2) == "-0.42"
    assert ui.fmt_plain(991, 0) == "991"
    assert [ui.fmt_dollars(n) for n in (12600, 100000, 1500000, 519, 0)] == [
        "$12.6k", "$100k", "$1.5m", "$519", "$0"]
    assert [ui.fmt_dollars(n, signed=True) for n in (12600, -519, -.1, 0)] == [
        "+$12.6k", "-$519", "$0", "$0"]


def test_report_dates_and_tickers():
    assert ui.fmt_short_date("2026-12-31") == "31 Dec"
    assert ui.fmt_short_date(pd.Timestamp("2026-12-31", tz="UTC"), include_year=True) == "31 Dec 26"
    assert ui.fmt_short_date(pd.NaT) == "–"
    assert ui.ascii_coin("1000PEPEUSDT") == "1000PEPE"
    assert ui.ascii_coin("PIEVERSEUSDT", 5) == "PIEVE"
    assert ui.ascii_coin("ÉTHusdt") == "ETH"
    assert ui.clean_coin("币安人生USDT") == "币安人生"
    tag = ui.ascii_coin("币安人生USDT")
    assert re.fullmatch(r"SYM-[A-F0-9]{4}", tag)
    assert tag == ui.ascii_coin("币安人生")


@pytest.fixture
def report():
    return ui.Report(
        'Long <ETH> & "BTC"', context="Strategy A · 31 Dec", paragraphs=("A > B",),
        tables=(ui.TableBlock(("Coin", "Net %"), (("币安人生", "+17.6"), ("A&B", "–")),
                              caption="Exposure now", highlight_cell=(0, 1), max_rows=1,
                              overflow_summary="All 2 longs"),),
        details=(ui.DetailSection("TS / XS", ("Signal <1",),
                                  ui.TableBlock(("Speed",), (("20d",),), compact=False)),),
        footer="01:00 UTC · $100k sizing",
        buttons=(ui.ButtonSpec("Conflicts 36", "conflicts", style="primary"),),
    )


def test_rich_report_markup(report):
    rich = ui.render_rich_html(report)
    assert rich == (
        "<h3>Long &lt;ETH&gt; &amp; &quot;BTC&quot;</h3><p>Strategy A · 31 Dec</p><p>A &gt; B</p>"
        '<p>Exposure now</p><table striped compact><tr><th>Coin</th><th align="right">Net %</th></tr>'
        '<tr><td>币安人生</td><td align="right"><b>+17.6</b></td></tr></table>'
        "<details><summary>All 2 longs</summary><table striped compact>"
        '<tr><th>Coin</th><th align="right">Net %</th></tr>'
        '<tr><td>A&amp;B</td><td align="right">–</td></tr></table></details>'
        "<details><summary>TS / XS</summary><p>Signal &lt;1</p>"
        "<table striped><tr><th>Speed</th></tr><tr><td>20d</td></tr></table></details>"
        "<footer>01:00 UTC · $100k sizing</footer>"
    )
    assert rich.count("<b>") == 1 and "<i>" not in rich
    table = replace(report.tables[0], highlight_cell=None, highlight_row=1)
    rich = ui.render_rich_html(replace(report, tables=(table,)))
    assert "<b>A&amp;B</b>" in rich and "<b>–</b>" in rich and "<b>+17.6</b>" not in rich
    with pytest.raises(ValueError):
        replace(table, highlight_cell=(1, 0))
    with pytest.raises(ValueError):
        ui.TableBlock(("A",) * 6, ())


@pytest.mark.parametrize("count,cell", [(300, "币安人生&" * 6), (900, "x")])
def test_rich_report_limits_preserve_visible_content(report, count, cell):
    table = ui.TableBlock(("Coin", "Index"), tuple((cell, str(i)) for i in range(count)))
    rich = ui.render_rich_html(replace(report, tables=(table, *report.tables)))
    assert len(rich.encode()) <= 32768
    assert len(re.findall(r"<(?:tr|table|p|h3|footer|details|summary)\b", rich)) <= 450
    assert rich.endswith(f"<footer>{report.footer}</footer>")
    assert "<b>+17.6</b>" in rich
    assert f"<summary>Show all {count} rows</summary>" in rich
    omitted = int(re.search(r"<p>…and (\d+) more</p>", rich)[1])
    assert rich.count("<td>" + ui.esc(cell) + "</td>") + omitted == count
    ElementTree.fromstring("<root>" + re.sub(r"<table[^>]*>", "<table>", rich) + "</root>")


def test_fallback_report_markup_and_pagination(report):
    rows = (("币安人生", "–"), ("A<&B", "+3.2")) + (("L" * 50, "-1.2"),) * 34
    table = ui.TableBlock(("Coin", "Net %"), rows, caption="Longs")
    pages = ui.render_fallback_pages(replace(report, tables=(table,)))
    assert len(pages) == 1
    page = pages[0]
    assert page.startswith("<b>Long &lt;ETH&gt; &amp; &quot;BTC&quot;</b>\nStrategy A · 31 Dec\nA &gt; B\nLongs")
    assert page.count("<b>") == 1 and "<i>" not in page
    assert page.endswith(f"Showing 12 of 36\n{report.footer}") and "TS / XS" not in page
    lines = unescape(re.search(r"<pre>(.*?)</pre>", page, re.S)[1]).splitlines()
    assert len(lines) == 14 and set(lines[1]) == {"-"}
    assert all(len(line) <= 34 and line.isascii() and line.isprintable() for line in lines)
    assert lines[2].startswith(ui.ascii_coin("币安人生")) and lines[2].endswith(" -")
    assert lines[3].startswith("A<&B") and lines[3].endswith("+3.2")
    explicit = replace(report.tables[0], ascii_rows=(("ALIAS", "+17.6"), ("B", "-")))
    long_report = replace(report, tables=(explicit, table), paragraphs=("<&>" * 1500,))
    pages = ui.render_fallback_pages(long_report, include_details=True, max_chars=5000)
    assert len(pages) > 1
    assert "ALIAS" in "".join(pages) and "TS / XS\nSignal &lt;1" in "".join(pages)
    for page in pages:
        assert len(page) <= 4096 and "<i>" not in page
        ElementTree.fromstring(f"<root>{page}</root>")


def test_report_keyboard(report):
    assert ui.build_report_keyboard(()) is None
    keys = (*report.buttons, ui.ButtonSpec("Why", "why", ("ETHUSDT",)),
            ui.ButtonSpec("Done", "done", style="success"), ui.ButtonSpec("Help", "help"))
    rows = ui.build_report_keyboard(keys).to_dict()["inline_keyboard"]
    assert list(map(len, rows)) == [2, 2]
    assert rows[0][0]["style"] == "primary" and rows[1][0]["style"] == "success"
    assert "style" not in rows[0][1] and rows[0][1]["callback_data"] == "why:ETHUSDT"
    with pytest.raises(ValueError):
        ui.build_report_keyboard((*keys, keys[-1]))
    with pytest.raises(ValueError):
        ui.build_report_keyboard(report.buttons * 2)
    with pytest.raises(ValueError):
        ui.ButtonSpec("Bad", "bad", style="blue")
    with pytest.raises(ValueError):
        ui.Report("Read only", buttons=(ui.ButtonSpec("Delete", "delete", style="danger"),))


def test_send_rich_report(report, monkeypatch):
    monkeypatch.delenv("MOMO_TELEGRAM_RICH_MESSAGES", raising=False)
    monkeypatch.setattr(ui, "settings", config.load_settings())
    bot = SimpleNamespace(do_api_request=AsyncMock())
    msg = SimpleNamespace(reply_text=AsyncMock(), get_bot=lambda: bot)
    update = SimpleNamespace(message=msg, effective_chat=SimpleNamespace(id=123))
    assert asyncio.run(ui.send_report(update, report)) == "rich"
    bot.do_api_request.assert_awaited_once_with("sendRichMessage", api_kwargs={
        "chat_id": 123, "rich_message": {"html": ui.render_rich_html(report)},
        "reply_markup": ui.build_report_keyboard(report.buttons)})
    msg.reply_text.assert_not_awaited()


@pytest.mark.parametrize("enabled", [True, False])
def test_send_report_fallback(report, monkeypatch, enabled, caplog):
    monkeypatch.setenv("MOMO_TELEGRAM_RICH_MESSAGES", str(enabled))
    monkeypatch.setattr(ui, "settings", config.load_settings())
    bot = SimpleNamespace(do_api_request=AsyncMock(side_effect=TelegramError("unsupported")))
    msg = SimpleNamespace(reply_text=AsyncMock(), chat=SimpleNamespace(id=456))
    update = SimpleNamespace(message=msg, get_bot=lambda: bot)
    extra = ui.ButtonSpec("Show all", "all")
    keys = tuple(ui.ButtonSpec(str(i), str(i)) for i in range(3)) + report.buttons
    report = replace(report, buttons=keys, paragraphs=("A" * 4000,))
    assert asyncio.run(ui.send_report(update, report, show_all_button=extra)) == "fallback"
    assert bot.do_api_request.await_count == int(enabled)
    if enabled:
        assert bot.do_api_request.await_args.kwargs["api_kwargs"]["chat_id"] == 456
        assert "TelegramError" in caplog.text
    calls = msg.reply_text.await_args_list
    assert len(calls) > 1 and [c.args[0] for c in calls] == ui.render_fallback_pages(report)
    assert all(c.kwargs["parse_mode"] == ParseMode.HTML for c in calls)
    assert all(c.kwargs["reply_markup"] is None for c in calls[:-1])
    keyboard = calls[-1].kwargs["reply_markup"]
    assert [b.callback_data for row in keyboard.inline_keyboard for b in row] == ["0", "1", "conflicts", "all"]
