from __future__ import annotations

import html
import re
import struct
import zlib
from collections import OrderedDict, defaultdict
from concurrent.futures import Future
from pathlib import Path
from threading import Lock
from typing import Iterable

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib import font_manager, ticker
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Rectangle
from plotly.subplots import make_subplots


CANVAS = "#10131C"
CARD_BORDER = "#26313D"
TEXT = "#F3F5F7"
MUTED = "#7D899B"
GRID = "rgba(125,137,155,0.18)"
TEAL = "#57C9C9"
BLUE = "#5F86C8"
GOLD = "#D6A64F"
PURPLE = "#8C6BC6"
CORAL = "#DE7D83"
GREEN = "#6DBB92"
PINK = "#B96FA7"
SLATE = "#647584"
PALETTE = (TEAL, BLUE, GOLD, PURPLE, CORAL, GREEN, PINK, SLATE)
FONT = "Inter, Segoe UI, Arial, sans-serif"
WIDTH = 1600
HEIGHT = 900


def execution_label(basis: str) -> str:
    match = re.fullmatch(r"(\d{2}):?(\d{2})\s*utc", basis, re.I)
    return f"{match[1]}:{match[2]} UTC" if match else basis


def _eyebrow(section: str, manifest: dict | None) -> str:
    if not manifest:
        return section
    details = [section]
    if manifest.get("model") == "carver_v4_bo_two_cont_ex_fast5":
        details.append("Strategy A")
    if manifest.get("execution_basis"):
        details.append(execution_label(manifest["execution_basis"]))
    if "target_vol" in manifest and "gross_cap" in manifest:
        details.append(f"{100 * manifest['target_vol']:g}% vol / {manifest['gross_cap']:g}× cap")
    return " · ".join(details)


def _base(manifest: dict | None) -> float:
    return float((manifest or {}).get("portfolio_value", 100_000))


def _plot_dates(index: pd.Index) -> list[str]:
    """Serialize dates explicitly for stable Plotly output across pandas versions."""
    return [pd.Timestamp(value).isoformat() for value in index]


def _rgba(hex_color: str, alpha: float) -> str:
    value = hex_color.lstrip("#")
    r, g, b = (int(value[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def apply_chart_theme(
    fig: go.Figure,
    *,
    eyebrow: str,
    title: str,
    unit: str | None = None,
    range_slider: bool = False,
    date_axis: bool = False,
    height: int = HEIGHT,
) -> go.Figure:
    fig.update_layout(
        width=WIDTH,
        height=height,
        autosize=False,
        paper_bgcolor=CANVAS,
        plot_bgcolor=CANVAS,
        font=dict(family=FONT, color=MUTED, size=16),
        colorway=list(PALETTE),
        margin=dict(l=112, r=54, t=230, b=105 if range_slider else 75),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            x=0,
            xanchor="left",
            y=1.12,
            yanchor="bottom",
            font=dict(size=15, color="#9CA8B8"),
            bgcolor="rgba(0,0,0,0)",
            itemsizing="constant",
        ),
        annotations=list(fig.layout.annotations or ())
        + [
            dict(
                x=0,
                y=1.35,
                xref="paper",
                yref="paper",
                text=f"<b>{eyebrow.upper()}</b>",
                showarrow=False,
                xanchor="left",
                yanchor="top",
                font=dict(family=FONT, size=14, color="#62D2D0"),
            ),
            dict(
                x=0,
                y=1.275,
                xref="paper",
                yref="paper",
                text=f"<b>{title}</b>",
                showarrow=False,
                xanchor="left",
                yanchor="top",
                font=dict(family=FONT, size=28, color=TEXT),
            ),
        ],
    )
    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        showline=False,
        tickfont=dict(color=MUTED, size=15),
        title_font=dict(color=MUTED, size=15),
        automargin=True,
        rangeslider=(
            dict(
                visible=True,
                thickness=0.075,
                bgcolor="#1A2632",
                bordercolor="#2A3542",
                borderwidth=1,
            )
            if range_slider
            else dict(visible=False)
        ),
        type="date" if date_axis else None,
        tickformat="%Y-%m-%d" if date_axis else None,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=GRID,
        gridwidth=1,
        zeroline=False,
        showline=False,
        tickfont=dict(color=MUTED, size=15),
        title_font=dict(color=MUTED, size=15),
        automargin=True,
    )
    if unit:
        left_active = unit.lower() == "usd"
        fig.add_shape(
            type="rect",
            xref="paper",
            yref="paper",
            x0=0.855,
            x1=0.995,
            y0=1.255,
            y1=1.39,
            line=dict(color="#2A3542", width=1),
            fillcolor="#17212D",
            layer="above",
        )
        fig.add_shape(
            type="line",
            xref="paper",
            yref="paper",
            x0=0.92,
            x1=0.92,
            y0=1.255,
            y1=1.39,
            line=dict(color="#2A3542", width=1),
            layer="above",
        )
        fig.add_annotation(
            x=0.887,
            y=1.322,
            xref="paper",
            yref="paper",
            text="<b>USD</b>" if left_active else "USD",
            showarrow=False,
            font=dict(color=TEXT if left_active else MUTED, size=14),
        )
        fig.add_annotation(
            x=0.958,
            y=1.322,
            xref="paper",
            yref="paper",
            text="<b>Share</b>" if not left_active else "Share",
            showarrow=False,
            font=dict(color=TEXT if not left_active else MUTED, size=14),
        )
    return fig


def export_chart(fig: go.Figure, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(render_chart_bytes(fig))
    return target


def portfolio_figure(ticker_state: pd.DataFrame, *, unit: str = "share", manifest: dict | None = None) -> go.Figure:
    frame = ticker_state.copy()
    value_col = "target_notional" if unit.lower() == "usd" else "target_weight"
    frame = frame.loc[frame[value_col].abs().gt(1e-10)].copy()
    # Keep the Telegram card legible while the accompanying table retains the
    # complete portfolio. Select the largest exposures, then sort them for a
    # clean horizontal bar chart.
    frame = frame.reindex(frame[value_col].abs().nlargest(30).index)
    frame = frame.reindex(frame[value_col].sort_values().index)
    values = frame[value_col]
    colors = np.where(values.ge(0), TEAL, CORAL)
    fig = go.Figure(
        go.Bar(
            x=values,
            y=frame["symbol"].str.removesuffix("USDT"),
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            hovertemplate="%{y}<br>%{x}<extra></extra>",
            name="Target",
        )
    )
    title = "Current target"
    if {"ts_weight", "xs_weight"} <= set(ticker_state):
        ts = ticker_state.ts_weight.abs().sum()
        xs = ticker_state.xs_weight.abs().sum()
        title = f"Netted target · TS gross {ts:.1%} · XS gross {xs:.1%}"
    apply_chart_theme(fig, eyebrow=_eyebrow("Composition", manifest), title=title, unit=unit)
    fig.update_yaxes(tickfont_size=14, dtick=1, type="category")
    fig.update_layout(showlegend=False)
    fig.update_xaxes(tickformat="$,.0f" if unit.lower() == "usd" else ".1%")
    return fig


def risk_figure(portfolio: pd.DataFrame, *, unit: str = "share", manifest: dict | None = None) -> go.Figure:
    scale = _base(manifest) if unit.lower() == "usd" else 1.0
    fig = go.Figure()
    for name, column, color in (
        ("Long", "long_exposure", TEAL),
        ("Short", "short_exposure", CORAL),
        ("Gross", "gross_exposure", BLUE),
        ("Net", "net_exposure", GOLD),
    ):
        fig.add_trace(
            go.Scatter(
                x=_plot_dates(portfolio.index),
                y=portfolio[column] * scale,
                name=name,
                mode="lines",
                line=dict(color=color, width=2),
                fill="tozeroy" if name in {"Long", "Short"} else None,
                fillcolor=_rgba(color, 0.16),
            )
        )
    apply_chart_theme(
        fig,
        eyebrow=_eyebrow("Risk", manifest),
        title=("TS + XS · Netted exposure" if "sleeve_ts_return" in portfolio else "Portfolio exposure"),
        unit=unit,
        range_slider=True,
        date_axis=True,
    )
    fig.update_yaxes(tickformat="$,.0f" if unit.lower() == "usd" else ".0%")
    return fig


def performance_figures(
    portfolio_returns: pd.Series,
    *,
    benchmark_returns: pd.Series | None = None,
    benchmark_name: str | None = None,
    manifest: dict | None = None,
) -> list[go.Figure]:
    series = {"Model portfolio": portfolio_returns.dropna()}
    if benchmark_returns is not None:
        aligned = pd.concat([portfolio_returns.rename("portfolio"), benchmark_returns.rename("benchmark")], axis=1).dropna()
        series = {
            "Model portfolio": aligned["portfolio"],
            benchmark_name or "Benchmark": aligned["benchmark"],
        }
    growth = {name: _base(manifest) * (1.0 + values).cumprod() for name, values in series.items()}
    fig_growth = go.Figure()
    for (name, values), color in zip(growth.items(), (TEAL, BLUE)):
        fig_growth.add_trace(
            go.Scatter(
                x=_plot_dates(values.index),
                y=values,
                name=name,
                mode="lines",
                line=dict(color=color, width=2.2),
            )
        )
    apply_chart_theme(
        fig_growth,
        eyebrow=_eyebrow("Performance", manifest),
        title=f"Portfolio vs {benchmark_name}" if benchmark_name else "Model portfolio",
        range_slider=True,
        date_axis=True,
    )
    fig_growth.update_yaxes(tickprefix="$", tickformat=",.0f")

    fig_dd = go.Figure()
    for (name, values), color in zip(growth.items(), (TEAL, CORAL)):
        drawdown = values.div(values.cummax().clip(lower=_base(manifest))).sub(1.0)
        fig_dd.add_trace(
            go.Scatter(
                x=_plot_dates(drawdown.index),
                y=drawdown,
                name=name,
                mode="lines",
                line=dict(color=color, width=1.8),
                fill="tozeroy",
                fillcolor=_rgba(color, 0.28),
            )
        )
    apply_chart_theme(
        fig_dd,
        eyebrow=_eyebrow("Performance", manifest),
        title="Drawdown",
        range_slider=True,
        date_axis=True,
    )
    fig_dd.update_yaxes(tickformat=".0%")
    figures = [fig_growth, fig_dd]

    if len(growth) == 2:
        names = list(growth)
        relative = growth[names[0]].div(growth[names[1]]).dropna()
        fig_relative = go.Figure(
            go.Scatter(
                x=_plot_dates(relative.index),
                y=relative,
                name=f"{names[0]} / {names[1]}",
                mode="lines",
                line=dict(color=GOLD, width=2.2),
                fill="tozeroy",
                fillcolor=_rgba(GOLD, 0.12),
            )
        )
        apply_chart_theme(
            fig_relative,
            eyebrow=_eyebrow("Performance", manifest),
            title="Relative wealth",
            range_slider=True,
            date_axis=True,
        )
        figures.append(fig_relative)
    return figures


def changes_figure(changes: pd.DataFrame, *, manifest: dict | None = None) -> go.Figure:
    frame = changes.copy().sort_values("target_change", key=lambda s: s.abs())
    fig = go.Figure(
        go.Bar(
            x=frame["target_change"],
            y=frame["symbol"].str.removesuffix("USDT"),
            orientation="h",
            marker=dict(color=np.where(frame["target_change"].ge(0), TEAL, CORAL)),
            name="Target change",
        )
    )
    apply_chart_theme(fig, eyebrow=_eyebrow("Signals", manifest), title="Largest changes")
    fig.update_layout(showlegend=False)
    fig.update_xaxes(tickformat=".1%")
    return fig


def signal_distribution_figure(
    forecasts: pd.DataFrame,
    *,
    period_label: str,
    manifest: dict | None = None,
) -> go.Figure:
    panel = forecasts.replace([np.inf, -np.inf], np.nan).sort_index()
    panel = panel.loc[panel.notna().sum(axis=1).gt(0)]
    if panel.empty:
        raise ValueError("No cross-sectional forecast history is available")

    q25 = panel.quantile(0.25, axis=1)
    q75 = panel.quantile(0.75, axis=1)
    average = panel.mean(axis=1)
    dates = _plot_dates(panel.index)
    fig = go.Figure()

    for symbol in panel.columns:
        values = panel[symbol]
        if not values.notna().any():
            continue
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=values,
                mode="lines",
                line=dict(color="rgba(156,168,184,0.16)", width=0.8),
                showlegend=False,
                hoverinfo="skip",
                name=symbol.removesuffix("USDT"),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=q75,
            name="75th percentile",
            mode="lines",
            line=dict(color="#7898E8", width=2.4),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=q25,
            name="25th percentile",
            mode="lines",
            line=dict(color=BLUE, width=2.4),
            fill="tonexty",
            fillcolor=_rgba(BLUE, 0.08),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=average,
            name="Average signal",
            mode="lines",
            line=dict(color=CORAL, width=3.0),
        )
    )
    apply_chart_theme(
        fig,
        eyebrow=_eyebrow("Signals", manifest),
        title=f"Signal distribution · {period_label}",
        range_slider=True,
        date_axis=True,
    )
    fig.add_hline(
        y=0,
        line=dict(color="rgba(243,245,247,0.68)", width=1.4, dash="dash"),
    )
    fig.update_layout(legend_traceorder="normal")
    fig.update_yaxes(range=[-20.5, 20.5], dtick=5, title_text="Absolute forecast")
    return fig


def ticker_figures(history: pd.DataFrame, symbol: str, *, manifest: dict | None = None,
                   horizons: pd.DataFrame | None = None) -> list[go.Figure]:
    label = symbol.removesuffix("USDT")
    first_price = history["price"].first_valid_index()
    if first_price is None:
        raise ValueError(f"No price history is available for {symbol}")
    history = history.loc[first_price:].copy()
    standalone = _base(manifest) * (1.0 + history["standalone_return"].fillna(0.0)).cumprod()
    buy_hold = _base(manifest) * history["price"].div(history["price"].dropna().iloc[0])
    returns_fig = go.Figure()
    returns_fig.add_trace(
        go.Scatter(
            x=_plot_dates(standalone.index),
            y=standalone,
            name="Standalone breakout" if "ts_forecast" in history else "Standalone trend",
            line=dict(color=TEAL, width=2.2),
        )
    )
    returns_fig.add_trace(
        go.Scatter(
            x=_plot_dates(buy_hold.index),
            y=buy_hold,
            name=f"{label} buy-and-hold",
            line=dict(color=BLUE, width=2.0),
        )
    )
    if "contribution" in history and history.contribution.nunique() > 1:
        returns_fig.add_trace(go.Scatter(
            x=_plot_dates(history.index), y=history.contribution.fillna(0).cumsum() * _base(manifest),
            name="Cumulative contribution", line=dict(color=GOLD, width=2), yaxis="y2",
        ))
        returns_fig.update_layout(yaxis2=dict(overlaying="y", side="right", title="Contribution"))
    apply_chart_theme(
        returns_fig,
        eyebrow=_eyebrow("Ticker analytics", manifest),
        title=f"{label} returns",
        range_slider=True,
        date_axis=True,
    )
    returns_fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    if len(returns_fig.data) > 2:
        returns_fig.layout.yaxis2.showgrid = False

    signal_fig = make_subplots(specs=[[{"secondary_y": True}]])
    plot_dates = _plot_dates(history.index)
    forecast = "ts_forecast" if "ts_forecast" in history else "absolute_forecast"
    signal_fig.add_trace(go.Scatter(
        x=plot_dates, y=history[forecast],
        name="TS breakout" if forecast == "ts_forecast" else "Absolute forecast",
        line=dict(color=TEAL, width=2),
    ), secondary_y=False)
    signal_fig.add_trace(go.Scatter(x=plot_dates, y=history["price"], name="Price", line=dict(color=BLUE, width=1.8)), secondary_y=True)
    apply_chart_theme(
        signal_fig,
        eyebrow=_eyebrow("Ticker analytics", manifest),
        title=f"{label} price and forecast",
        range_slider=True,
        date_axis=True,
    )
    signal_fig.update_yaxes(title_text="Forecast", secondary_y=False)
    signal_fig.update_yaxes(title_text="Price", secondary_y=True, showgrid=False)

    rank_fig = go.Figure()
    rank_fig.add_trace(go.Scatter(x=plot_dates, y=history["rank"], name="XS percentile", line=dict(color=PURPLE, width=2)))
    rank_fig.add_trace(go.Scatter(x=plot_dates, y=history["held_weight"], name="Held weight", line=dict(color=GOLD, width=2), yaxis="y2"))
    if {"ts_weight", "xs_weight"} <= set(history):
        for column, name, color in (("ts_weight", "TS target", TEAL), ("xs_weight", "XS target", BLUE)):
            rank_fig.add_trace(go.Scatter(x=plot_dates, y=history[column], name=name,
                                          line=dict(color=color, width=1.8), yaxis="y2"))
    apply_chart_theme(
        rank_fig,
        eyebrow=_eyebrow("Ticker analytics", manifest),
        title=f"{label} rank and portfolio weight",
        range_slider=True,
        date_axis=True,
    )
    rank_fig.update_yaxes(range=[0, 1], tickformat=".0%")
    rank_fig.update_layout(yaxis2=dict(overlaying="y", side="right", tickformat=".1%", showgrid=False, color=MUTED))
    figures = [returns_fig, signal_fig, rank_fig]
    if horizons is not None:
        panel = _horizons(horizons).reindex(history.index)
        speeds = go.Figure()
        _horizon_lines(speeds, panel)
        direction = np.sign(history.held_weight).replace(0, np.nan)
        flips = history.loc[direction.mul(direction.ffill().shift()).lt(0)]
        speeds.add_trace(go.Scatter(x=_plot_dates(flips.index), y=flips[forecast], mode="markers",
                                    marker=dict(color=TEXT, size=10, symbol="diamond"), name="Position flip"))
        speeds.add_hline(y=0, line_color=MUTED, line_dash="dash")
        figures.append(apply_chart_theme(speeds, eyebrow=_eyebrow("Ticker analytics", manifest),
                                         title=f"{label} horizon forecasts", date_axis=True, range_slider=True))
    return figures


def export_figures(figures: Iterable[go.Figure], directory: Path, stem: str) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for number, fig in enumerate(figures, 1):
        paths.append(export_chart(fig, directory / f"{stem}_{number}.png"))
    return paths


# Static Telegram cards. Use canvas-local artists and serialize Agg access:
# even distinct figures share Matplotlib's font and text caches.
_RENDER_LOCK = Lock()
_CACHE_LOCK = Lock()
_CHART_BYTES_CACHE: OrderedDict[str, tuple[bytes, ...]] = OrderedDict()
_IN_FLIGHT: dict[str, Future] = {}
_CACHE_SIZE = 128
_FONT_NAMES = {font.name for font in font_manager.fontManager.ttflist}
_FONT = "Segoe UI" if "Segoe UI" in _FONT_NAMES else "DejaVu Sans"
_FONTS = [_FONT] + [name for name in ("Microsoft YaHei", "Noto Sans CJK SC") if name in _FONT_NAMES]
_DASH = {"dash": "--", "dot": ":", "dashdot": "-.", "longdash": (0, (8, 4)), "longdashdot": "-."}


def get_cached_figures_bytes(cache_key: str) -> list[bytes] | None:
    with _CACHE_LOCK:
        if cache_key not in _CHART_BYTES_CACHE:
            return None
        _CHART_BYTES_CACHE.move_to_end(cache_key)
        return list(_CHART_BYTES_CACHE[cache_key])


def set_cached_figures_bytes(cache_key: str, images: list[bytes]) -> None:
    with _CACHE_LOCK:
        _CHART_BYTES_CACHE[cache_key] = tuple(images)
        _CHART_BYTES_CACHE.move_to_end(cache_key)
        if len(_CHART_BYTES_CACHE) > _CACHE_SIZE:
            _CHART_BYTES_CACHE.popitem(last=False)


def render_figures_bytes(figures: Iterable[go.Figure], *, cache_key: str | None = None) -> list[bytes]:
    """Use a caller-supplied key including snapshot version and all display options."""
    if cache_key is None:
        return [_render_plotly_to_png_bytes(fig) for fig in figures]
    with _CACHE_LOCK:
        if cache_key in _CHART_BYTES_CACHE:
            _CHART_BYTES_CACHE.move_to_end(cache_key)
            return list(_CHART_BYTES_CACHE[cache_key])
        pending = _IN_FLIGHT.get(cache_key)
        if pending is None:
            future = _IN_FLIGHT[cache_key] = Future()
    if pending is not None:
        return list(pending.result())
    try:
        result = render_figures_bytes(figures)
        set_cached_figures_bytes(cache_key, result)
        future.set_result(tuple(result))
        return result
    except BaseException as exc:
        future.set_exception(exc)
        raise
    finally:
        with _CACHE_LOCK:
            _IN_FLIGHT.pop(cache_key)


def render_chart_bytes(fig: go.Figure, *, cache_key: str | None = None) -> bytes:
    return render_figures_bytes([fig], cache_key=cache_key)[0]


def _color(color):
    if isinstance(color, str) and color.startswith("rgb"):
        values = [float(v) for v in color.partition("(")[2].rstrip(")").split(",")]
        return (*(v / 255 for v in values[:3]), *values[3:])
    if isinstance(color, (list, tuple, np.ndarray)):
        return [_color(c) for c in color]
    return color


def _plain(label) -> str:
    return html.unescape(re.sub(r"<[^>]*>", "", str(label).replace("<br>", "\n")))


def _layout_key(ref):
    return ref[0] + "axis" + ref[1:]


def _date_value(value):
    return mdates.date2num(pd.Timestamp(value).to_datetime64())


def _style_axis(ax, axis, options, *, secondary=False, categories=False):
    dimension = getattr(ax, axis + "axis")
    if not dimension.get_visible():
        return
    ax.tick_params(axis=axis, length=0, pad=8, colors=MUTED, labelsize=12)
    if options.get("type") == "date":
        dimension.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=9))
        dimension.set_major_formatter(mdates.DateFormatter("%d %b %y"))
    elif not categories:
        interval = options.get("dtick")
        dimension.set_major_locator(ticker.MultipleLocator(interval) if interval else
                                    ticker.MaxNLocator(nbins=8 if axis == "x" else (4 if ax.get_position().height < .4 else 7)))
        fmt = options.get("tickformat", "")
        prefix = options.get("tickprefix", "") or ("$" if fmt.startswith("$") else "")
        if fmt or prefix:
            spec = fmt.lstrip("$") or ",g"
            dimension.set_major_formatter(lambda value, pos: prefix + format(value, spec))
    if "range" in options:
        getattr(ax, "set_" + axis + "lim")(options["range"])
    title = options.get("title", {}).get("text")
    if title:
        dimension.labelpad = 10
        dimension.set_label_text(title, color=MUTED, fontsize=12, family=_FONT)
    if options.get("showgrid", axis == "y" and not secondary) and not categories:
        dimension.grid(color=MUTED, alpha=.18, linewidth=.75)
    if categories:
        for label in dimension.get_ticklabels():
            label.set_fontfamily(_FONTS)


def _draw_header(canvas, annotations, height):
    def box(x, y, w, h, radius, fill, edge):
        canvas.add_artist(FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
            transform=None, edgecolor=edge, facecolor=fill, linewidth=1.45))
    box(9, 9, WIDTH - 18, height - 18, 24, "none", CARD_BORDER)
    for note in annotations:
        if note.get("xref") != "paper" or note.get("yref") != "paper" or note["y"] <= 1.2:
            continue
        text = _plain(note["text"])
        if text in ("USD", "Share"):
            usd = text == "USD"
            if usd:
                box(WIDTH - 318, height - 115, 252, 58, 20, "#17212D", "#2A3542")
            active = "<b>" in note["text"]
            x = WIDTH - (252 if usd else 132)
            if active:
                box(x - 57, height - 110, 114, 48, 16, "#294252", "#294252")
            canvas.text(x / WIDTH, 1 - 86 / height, text, va="center", ha="center",
                        fontsize=14, weight="bold", color=TEXT if active else MUTED, family=_FONT)
        else:
            eyebrow = note["y"] > 1.3
            canvas.text(.049, 1 - (52 if eyebrow else 100) / height, text, va="center",
                        fontsize=13 if eyebrow else 25, weight="bold", family=_FONTS,
                        color="#62D2D0" if eyebrow else TEXT, parse_math=False)


def _draw_heatmap(ax, trace):
    values = np.array(trace["z"], dtype=float)
    stops = trace.get("colorscale", [(0, CORAL), (.5, "#202B3B"), (1, TEAL)])
    palette = LinearSegmentedColormap.from_list("heat", [(s, _color(c)) for s, c in stops])
    ax.imshow(values, aspect="auto", interpolation="nearest", cmap=palette,
              vmin=trace.get("zmin"), vmax=trace.get("zmax"))
    ax.set_xticks(range(values.shape[1]), trace.get("x", range(values.shape[1])))
    ax.set_yticks(range(values.shape[0]), trace.get("y", range(values.shape[0])))
    for (row, col), val in np.ndenumerate(values):
        label = trace["text"][row][col] if "text" in trace else f"{val:.2f}" if np.isfinite(val) else "—"
        ax.text(col, row, label, ha="center", va="center", fontsize=16,
                color=CANVAS if abs(val) > .66 else TEXT, family=_FONTS, weight="bold")


def _draw_bars(ax, trace, peers, mode, stacks, color, name):
    horizontal = trace.get("orientation") == "h"
    labels, values = (trace["y"], trace["x"]) if horizontal else (trace["x"], trace["y"])
    values = np.asarray(values, dtype=float)
    grouped = mode == "group"
    width = .75 / len(peers) if grouped else .75
    label_axis = "y" if horizontal else "x"
    categories = dict.fromkeys(v for peer in peers for v in peer[label_axis])
    indices = {v: i for i, v in enumerate(categories)}
    position = np.array([indices[v] for v in labels], dtype=float)
    if grouped:
        position += (next(i for i, peer in enumerate(peers) if peer is trace) - (len(peers) - 1) / 2) * width
    base = np.zeros_like(values)
    if mode in ("stack", "relative"):
        for i, (key, value) in enumerate(zip(labels, values)):
            bucket = ax, key, mode == "relative" and value < 0
            base[i] = stacks[bucket]
            stacks[bucket] += value
    draw = ax.barh if horizontal else ax.bar
    bars = draw(position, values, width, base, color=color, label=name, linewidth=0,
                alpha=trace.get("opacity", 1))
    set_ticks = ax.set_yticks if horizontal else ax.set_xticks
    set_ticks(range(len(indices)), list(indices))
    if horizontal:
        ax.margins(y=.025)
        ax.xaxis.grid(color=MUTED, alpha=.18, linewidth=.75)
        if len(indices) > 22:
            ax.tick_params(axis="y", labelsize=10)
    if "text" in trace:
        ax.bar_label(bars, labels=trace["text"], color=TEXT, padding=5, fontsize=11, family=_FONTS)
        ax.margins(**{"x" if horizontal else "y": .15})


def _draw_scatter(ax, trace, x, previous, color, name):
    y = np.asarray(trace["y"], dtype=float)
    line, marker = trace.get("line", {}), trace.get("marker", {})
    mode = trace.get("mode", "lines")
    if trace.get("fill") in ("tozeroy", "tonexty"):
        base = previous.get(ax, 0) if trace["fill"] == "tonexty" else 0
        ax.fill_between(x, y, base, color=_color(trace.get("fillcolor", _rgba(TEAL, .15))), linewidth=0)
    previous[ax] = y
    if "lines" in mode:
        ax.plot(x, y, color=_color(line.get("color", color)), linewidth=line.get("width", 2) * .85,
                linestyle=_DASH.get(line.get("dash"), "-"), label=name, alpha=trace.get("opacity"))
    if "markers" in mode:
        ax.scatter(x, y, c=_color(marker.get("color", color)), s=np.asarray(marker.get("size", 8)) ** 2,
                   marker={"diamond": "D", "triangle-up": "^", "triangle-down": "v"}.get(marker.get("symbol"), "o"),
                   edgecolors=CANVAS, linewidths=.8, zorder=4, alpha=trace.get("opacity"),
                   label=name if "lines" not in mode else None)


def _draw_guides(canvas, axes, layout, bounds):
    def target(note):
        xref = note.get("xref", "x").split()[0]
        yref = note.get("yref", "y").split()[0]
        return axes.get((xref, yref)) or next((a for (x, y), a in axes.items()
                                               if y == yref or (yref == "paper" and x == xref)), None)

    def coord(ref, value):
        if ref != "paper" and layout.get(_layout_key(ref.split()[0]), {}).get("type") == "date":
            return _date_value(value)
        return value

    for shape in layout.get("shapes", []):
        ax = target(shape)
        if ax is None:
            continue
        line = shape.get("line", {})
        style = dict(color=_color(line.get("color", MUTED)), linewidth=line.get("width", 1.4),
                     linestyle=_DASH.get(line.get("dash"), "-"))
        x0, x1, y0, y1 = (shape[k] for k in ("x0", "x1", "y0", "y1"))
        xr, yr = shape.get("xref", "x"), shape.get("yref", "y")
        if shape["type"] == "rect":
            fill = dict(color=_color(shape.get("fillcolor", GRID)), linewidth=0,
                        alpha=shape.get("opacity"), zorder=0)
            if "domain" in xr or xr == "paper":
                ax.axhspan(y0, y1, **fill)
            elif "domain" in yr or yr == "paper":
                ax.axvspan(coord(xr, x0), coord(xr, x1), **fill)
            else:
                x0, x1 = coord(xr, x0), coord(xr, x1)
                ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, **fill))
        elif y0 == y1:
            ax.axhline(y0, **style)
        elif x0 == x1:
            ax.axvline(coord(xr, x0), **style)
        else:
            ax.plot([coord(xr, x0), coord(xr, x1)], [y0, y1], **style)
    for note in layout.get("annotations", []):
        xr, yr = note.get("xref", "x"), note.get("yref", "y")
        x, y = note["x"], note["y"]
        style = dict(color=_color(note.get("font", {}).get("color", TEXT)),
                     family=_FONTS, fontsize=12, weight="bold", parse_math=False)
        if xr == yr == "paper":
            if y <= 1.2:
                left, bottom, width, height = bounds
                canvas.text(left + width*x, bottom + height*y + .01, _plain(note["text"]), ha="center", **style)
            continue
        ax = target(note)
        if ax is not None:
            units = tuple("axes fraction" if "domain" in ref or ref == "paper" else "data"
                          for ref in (xr, yr))
            if units == ("axes fraction", "data"):
                style.update(color=GOLD, bbox=dict(boxstyle="round,pad=.25", fc=CANVAS, ec="none", alpha=.9))
            if note.get("showarrow") and "ax" in note and "ay" in note:
                ax.annotate(_plain(note["text"]), (x, y), xytext=(note["ax"], -note["ay"]),
                            textcoords="offset pixels", ha="center", va="center", fontsize=11,
                            family=_FONTS, color=TEXT, zorder=5,
                            bbox=dict(fc=CANVAS, ec="none", pad=1, alpha=.9),
                            arrowprops=dict(arrowstyle="-", color=MUTED, lw=.8, shrinkB=8))
                continue
            ax.annotate(_plain(note["text"]), (x if units[0] != "data" else coord(xr, x), y),
                        xycoords=units, xytext=(note.get("xshift", 0), note.get("yshift", 0)),
                        textcoords="offset points", ha=note.get("xanchor", "center"),
                        va=note.get("yanchor", "center"), **style)


def _encode_png(backend: FigureCanvasAgg) -> bytes:
    """Encode the Agg RGBA buffer directly, using PNG filter 0 for flat dark cards."""
    def chunk(kind, payload):
        crc = zlib.crc32(payload, zlib.crc32(kind))
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)

    width, height = backend.get_width_height()
    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    rows = np.empty((height, 1 + 4 * width), dtype=np.uint8)
    rows[:, 0] = 0
    rows[:, 1:] = np.asarray(backend.buffer_rgba()).reshape(height, -1)
    return b"".join((b"\x89PNG\r\n\x1a\n", chunk(b"IHDR", header),
                     chunk(b"IDAT", zlib.compress(rows, level=1)), chunk(b"IEND", b"")))


def _render_plotly_to_png_bytes(fig: go.Figure) -> bytes:
    traces = [t.to_plotly_json() for t in fig.data if t.visible not in (False, "legendonly")]
    layout = fig.layout.to_plotly_json()
    height = int(layout.get("height", HEIGHT))
    with _RENDER_LOCK:
        canvas = Figure(figsize=(WIDTH / 100, height / 100), dpi=100, facecolor=CANVAS)
        backend = FigureCanvasAgg(canvas)
        _draw_header(canvas, layout.get("annotations", []), height)
        axes, previous, date_cache = {}, {}, {}
        bars, stacks = defaultdict(list), defaultdict(float)
        for trace in traces:
            if trace["type"] == "bar":
                bars[trace.get("xaxis", "x"), trace.get("yaxis", "y")].append(trace)
        left = .15 if any(t.get("orientation") == "h" for t in traces) else .105
        bottom = 80 / height
        top = 1 - (220 if any(a.get("y") == 1 and a.get("yref") == "paper"
                              for a in layout.get("annotations", [])) else 195) / height
        right = .89 if any(isinstance(opt, dict) and opt.get("overlaying") for opt in layout.values()) else .95

        def get_axes(xref, yref):
            key = xref, yref
            if key not in axes:
                xo, yo = layout.get(_layout_key(xref), {}), layout.get(_layout_key(yref), {})
                if "overlaying" in yo:
                    ax = get_axes(xref, yo["overlaying"]).twinx()
                elif "overlaying" in xo:
                    ax = get_axes(xo["overlaying"], yref).twiny()
                else:
                    x0, x1 = xo.get("domain", (0, 1))
                    y0, y1 = yo.get("domain", (0, 1))
                    ax = canvas.add_axes((left + x0*(right-left), bottom + y0*(top-bottom),
                                          (x1-x0)*(right-left), (y1-y0)*(top-bottom)), facecolor=CANVAS)
                ax.spines[:].set_visible(False)
                ax.set_axisbelow(True)
                ax.margins(x=.025, y=.09)
                axes[key] = ax
            return axes[key]

        categorical = set()
        for i, trace in enumerate(traces):
            xr, yr = trace.get("xaxis", "x"), trace.get("yaxis", "y")
            ax = get_axes(xr, yr)
            name = trace.get("name") if trace.get("showlegend", True) else None
            color = _color(trace.get("marker", {}).get("color", PALETTE[i % len(PALETTE)]))
            if trace["type"] == "heatmap":
                _draw_heatmap(ax, trace)
                categorical.update([xr, yr])
            elif trace["type"] == "bar":
                _draw_bars(ax, trace, bars[xr, yr], layout.get("barmode", "group"), stacks, color, name)
                categorical.add(yr if trace.get("orientation") == "h" else xr)
            else:
                x = trace.get("x", range(len(trace["y"])))
                if layout.get(_layout_key(xr), {}).get("type") == "date":
                    dates = tuple(x)
                    if dates not in date_cache:
                        date_cache[dates] = mdates.date2num(pd.to_datetime(x, utc=True).tz_localize(None).values)
                    x = date_cache[dates]
                _draw_scatter(ax, trace, x, previous, color, name)
        _draw_guides(canvas, axes, layout, (left, bottom, right - left, top - bottom))
        legend = {}
        for (xr, yr), ax in axes.items():
            for ref in (xr, yr):
                opt = layout.get(_layout_key(ref), {})
                _style_axis(ax, ref[0], opt, secondary="overlaying" in opt, categories=ref in categorical)
            handles, names = ax.get_legend_handles_labels()
            legend.update(zip(names, handles))
        if layout.get("showlegend", True) and legend:
            canvas.legend(legend.values(), legend.keys(), ncols=len(legend), frameon=False,
                          loc="center left", bbox_to_anchor=(.043, 1 - 151 / height),
                          labelcolor="#AFBCCC", prop={"family": _FONTS, "size": 12}, columnspacing=1.3)
        try:
            backend.draw()
        finally:
            # Release the RGBA buffer without waiting for cyclic garbage collection.
            canvas.set_canvas(None)
    return _encode_png(backend)


_HORIZONS = (20, 40, 80, 160, 320)


def _horizons(frame):
    frame = pd.DataFrame(frame).copy()
    frame.columns = [str(col).removeprefix("fc_").removesuffix("d") for col in frame]
    return frame.reindex(columns=list(map(str, _HORIZONS)))


def _line(fig, series, name, color, *, row=None, secondary=False, width=2):
    trace = go.Scatter(x=_plot_dates(series.index), y=series, mode="lines", name=name,
                       line=dict(color=color, width=width))
    if row is None:
        fig.add_trace(trace)
    else:
        fig.add_trace(trace, row=row, col=1, secondary_y=secondary)


def _horizon_lines(fig, panel, row=None):
    for column, color in zip(panel, PALETTE):
        _line(fig, panel[column], f"{column}d", color, row=row, width=1.8)


def _panels(first, second, *, secondary=(False, False)):
    return make_subplots(rows=2, cols=1, vertical_spacing=.19, subplot_titles=(first, second),
                         specs=[[{"secondary_y": flag}] for flag in secondary])


def _bars(labels, values, name, *, horizontal=False, color=None, fmt=None):
    colors = color if color is not None else [TEAL if v >= 0 else CORAL for v in values]
    text = [format(v, fmt) if np.isfinite(v) else "—" for v in values] if fmt else None
    return go.Bar(x=values if horizontal else labels, y=labels if horizontal else values,
                  orientation="h" if horizontal else "v", name=name, text=text, marker_color=colors)


def _symbol(data):
    return str(data.get("symbol", "")).removesuffix("USDT")


def _finish(fig, section, title, manifest, *, dates=False, legend=True):
    apply_chart_theme(fig, eyebrow=_eyebrow(section, manifest), title=title, date_axis=dates)
    fig.update_layout(showlegend=legend)
    for axis in fig.select_yaxes():
        if axis.overlaying:
            axis.showgrid = False
    return fig


def weight_bridge_labels(ts, xs, raw, target):
    """Use extra decimals when rounding each leg independently would break a sum."""
    if not np.isfinite([ts, xs, raw, target]).all():
        return [f"{v:+.2%}" if np.isfinite(v) else "—" for v in (ts, xs, raw, target-raw, target)]
    for decimals in range(2, 7):
        scale = 10 ** (decimals + 2)
        a, b, total, delta, final = (round(v * scale) for v in (ts, xs, raw, target - raw, target))
        if a + b == total and total + delta == final:
            break
    return [f"{v / 10**decimals:+.{decimals}f}%" for v in (total-b, b, total, final-total, final)]


def why_figure(why_data: dict, *, manifest: dict | None = None) -> go.Figure:
    """Ticker weights are fractions. Forecast quantiles use the same units as ts_forecast."""
    data = why_data
    coin = _symbol(data)
    xs, raw, target = data["xs_weight"], data["unbuffered_target_weight"], data["target_weight"]
    ts = data.get("ts_raw_weight", raw - xs)
    fig = _panels("Weight bridge", "Cross-sectional context")
    fig.add_trace(_bars(["TS Raw", "XS", "Unbuffered Sum", "Buffer Δ", "Buffered Target"],
                        [ts, xs, raw, target - raw, target],
                        "Weight", fmt="+.2%"), row=1, col=1)
    fig.data[0].text = weight_bridge_labels(ts, xs, raw, target)
    fig.add_hline(y=data.get("drifted_prior_weight", data.get("prev_held_weight", 0.)),
                  line_color=GOLD, line_dash="dash", annotation_text="Drifted Held", row=1, col=1)
    universe = pd.Series(data["universe_forecasts"])
    values = [universe.quantile(.25), universe.mean(), universe.quantile(.75), data["ts_forecast"]]
    fig.add_trace(_bars(["P25", "Mean", "P75", coin], values, "Forecast",
                        color=[SLATE, BLUE, SLATE, GOLD], fmt="+.1f"), row=2, col=1)
    fig.update_yaxes(tickformat=".1%", row=1, col=1)
    return _finish(fig, "Position", f"{coin} · Why this position?", manifest, legend=False)


def speeds_figure(speeds_data: dict, *, manifest: dict | None = None) -> go.Figure:
    """Plot the five forecast paths and their combined signal from speeds_ticker."""
    panel = _horizons(speeds_data["history_df"])
    combined = speeds_data["history_df"]["combined"]
    current = panel.iloc[-1]
    eligible = {item["horizon"]: item["eligible"] for item in speeds_data["horizons"]}
    colors = [SLATE if pd.isna(v) or not eligible[int(k)]
              else TEAL if v >= 0 else CORAL for k, v in current.items()]
    fig = _panels("Current forecasts", "Recent trajectory")
    bars = _bars([f"{h}d" for h in current.index], current, "Current", color=colors, fmt="+.1f")
    bars.showlegend = False
    fig.add_trace(bars, row=1, col=1)
    if np.isfinite(combined.iloc[-1]):
        fig.add_hline(y=combined.iloc[-1], line_color=GOLD, line_dash="dash",
                      annotation_text="Combined", row=1, col=1)
    _horizon_lines(fig, panel, 2)
    _line(fig, combined, "Combined", TEXT, row=2, width=3.4)
    fig.add_hline(y=0, line_color=MUTED, line_dash="dash", row=2, col=1)
    _finish(fig, "Speeds", f"{_symbol(speeds_data)} · Breakout forecasts", manifest)
    fig.update_xaxes(type="date", row=2, col=1)
    return fig


def speeds_performance_figure(perf_data: dict, *, manifest: dict | None = None) -> list[go.Figure]:
    """Metrics indexed by horizon, plus the square correlation matrix in matching order."""
    metrics = pd.DataFrame(perf_data["horizons"]).set_index("horizon")
    labels = [str(h).removesuffix("d") + "d" for h in metrics.index]
    fig = go.Figure()
    for key, name, color in (("standalone_sharpe", "Standalone Sharpe", TEAL),
                             ("marginal_sharpe_delta", "Leave-one-out Δ Sharpe", GOLD)):
        fig.add_trace(_bars(labels, metrics[key], name, color=color, fmt="+.2f"))
    fig.update_layout(barmode="group")
    turns = "  ·  ".join(f"{h} {v:.1f}×" for h, v in zip(labels, metrics["annual_turnover"]))
    fig.add_annotation(x=.5, y=1.01, xref="paper", yref="paper", text=f"Turnover   {turns}", showarrow=False)
    _finish(fig, "Speeds", "Standalone and marginal performance", manifest)
    corr = np.asarray(perf_data["correlation_matrix"], dtype=float)
    matrix = go.Figure(go.Heatmap(x=labels, y=labels, z=corr, zmin=-1, zmax=1,
                                 colorscale=[[0, CORAL], [.5, "#202B3B"], [1, TEAL]],
                                 texttemplate="%{z:.2f}", showscale=False))
    matrix.update_yaxes(autorange="reversed")
    _finish(matrix, "Speeds", "Horizon return correlation", manifest, legend=False)
    return [fig, matrix]


def _ranked_bars(values, name, *, count=16, fmt="+.2%"):
    values = pd.Series(values, dtype=float).dropna()
    values = values.reindex(values.abs().nlargest(count).index).sort_values()
    labels = [str(symbol).removesuffix("USDT") for symbol in values.index]
    return _bars(labels, values, name, horizontal=True, fmt=fmt)


def attribution_figure(attr_data: dict, *, manifest: dict | None = None) -> go.Figure:
    """Convert cumulative return contributions to P&L on the manifest's initial capital."""
    mode = attr_data.get("mode", "summary")
    if mode == "single_ticker":
        hist = attr_data["series"]
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        _line(fig, hist.portfolio_contribution * _base(manifest), "Contribution", TEAL, row=1)
        _line(fig, hist.standalone_return, "Standalone return", GOLD, row=1, secondary=True)
        fig.update_yaxes(tickformat="$,.0f", secondary_y=False)
        fig.update_yaxes(tickformat=".1%", secondary_y=True)
        return _finish(fig, "Attribution", f"{_symbol(attr_data)} · Contribution and return", manifest, dates=True)
    if mode == "strategy":
        labels = ["TS Gross", "XS Gross", "Costs", "Funding", "Net Total"]
        values = [attr_data["strategy"][key] * _base(manifest)
                  for key in ("TS gross", "XS gross", "Costs & Slippage", "Funding", "Netted Total")]
        fig = go.Figure(_bars(labels, values, "P&L", fmt="+,.0f"))
        fig.update_yaxes(tickformat="$,.0f")
        title = "Sleeve P&L"
    else:
        title = {"sector": "Sector P&L", "drawdown": "Drawdown attribution"}.get(mode, "Contributors and detractors")
        values = attr_data["sectors" if mode == "sector" else "tickers"]["contribution_usd"]
        if mode != "sector":
            values = pd.concat([values[values < 0].nsmallest(8), values[values > 0].nlargest(8)])
        fig = go.Figure(_ranked_bars(values, "P&L", fmt="+,.0f"))
    _finish(fig, "Attribution", title, manifest, legend=False)
    if mode != "strategy":
        fig.update_xaxes(tickformat="$,.0f")
    return fig


def _conflict_labels(x, y, top, limit):
    """Fit label rectangles around all markers in the smaller of the two render areas."""
    width, height = 1340, 590
    points = np.column_stack(((x + 20) * width / 40, (y + limit) * height / (2 * limit)))
    placed = []
    # Prefer short leaders. Search horizontally as well as vertically in dense clusters.
    offsets = sorted(((dx, dy) for dx in range(-336, 337, 24) for dy in range(-252, 253, 28)),
                     key=lambda p: p[0]**2 + p[1]**2)
    for symbol in top:
        px, py = points[x.index.get_loc(symbol)]
        if not np.isfinite([px, py]).all():
            continue
        label = str(symbol).removesuffix("USDT")
        half = max(25, 7 * len(label) + 5)
        for dx, dy in offsets:
            cx, cy = px + dx, py + dy
            if not (half < cx < width - half and 55 < cy < height - 55):
                continue
            if any(abs(cx-u) < half+w and abs(cy-v) < 29 for u, v, w in placed):
                continue
            if ((abs(points[:, 0]-cx) < half+13) & (abs(points[:, 1]-cy) < 25)).any():
                continue
            placed.append((cx, cy, half))
            yield symbol, label, dx, -dy
            break


def conflicts_figure(conflicts_data: dict, *, manifest: dict | None = None) -> go.Figure:
    frame = pd.DataFrame(conflicts_data["scatter"]).copy()
    if "symbol" in frame:
        frame = frame.set_index("symbol")
    x, y = frame.ts_forecast, frame.xs_weight
    conflict = x * y < 0
    top = conflicts_data["top"]["symbol"].head(8)
    fig = go.Figure(go.Scatter(
        x=x, y=y, mode="markers", hovertext=x.index,
        marker=dict(color=np.where(conflict, CORAL, TEAL), size=np.where(conflict, 11, 7)),
    ))
    fig.add_hline(y=0, line_dash="dash", line_color=MUTED)
    fig.add_vline(x=0, line_dash="dash", line_color=MUTED)
    for px, py, label in ((.16, .95, "TS− / XS+ Conflict"), (.84, .95, "Aligned Long"),
                          (.16, .05, "Aligned Short"), (.84, .05, "TS+ / XS− Conflict")):
        fig.add_annotation(x=px, y=py, xref="x domain", yref="y domain", text=label, showarrow=False,
                           font_color=CORAL if "Conflict" in label else TEAL)
    limit = max(.001, y.abs().max() * 1.32)
    for symbol, label, dx, dy in _conflict_labels(x, y, top, limit):
        fig.add_annotation(x=x[symbol], y=y[symbol], text=label, ax=dx, ay=dy,
                           showarrow=True, arrowhead=0, arrowwidth=1, arrowcolor=MUTED,
                           standoff=7, bgcolor=CANVAS, font=dict(color=TEXT, size=15))
    fig.update_xaxes(range=[-20, 20], title_text="TS directional forecast")
    fig.update_yaxes(range=[-limit, limit], tickformat=".2%", title_text="XS relative weight")
    return _finish(fig, "Conflicts", "Directional and relative positioning", manifest, legend=False)


def regime_figure(regime_data: dict, *, manifest: dict | None = None) -> list[go.Figure]:
    history = regime_data["history"]
    fig = _panels("Direction and breadth", "Dispersion and correlation", secondary=(True, True))
    _line(fig, history.direction, "Average forecast", TEAL, row=1)
    _line(fig, history.breadth / 100, "Breadth", GOLD, row=1, secondary=True)
    _line(fig, history.dispersion, "Dispersion", BLUE, row=2)
    _line(fig, history.correlation, "Average correlation", PURPLE, row=2, secondary=True)
    fig.update_yaxes(tickformat=".0%", row=1, col=1, secondary_y=True)
    _finish(fig, "Regime", "Market regime timeline", manifest, dates=True)
    scores = regime_data["bucket_performance"].set_index("bucket")
    bars = go.Figure()
    for key, name, color in (("ts_sharpe", "TS", TEAL), ("xs_sharpe", "XS", BLUE), ("net_sharpe", "Combined", GOLD)):
        bars.add_trace(_bars(scores.index, scores[key], name, color=color, horizontal=True))
    bars.update_layout(barmode="group")
    _finish(bars, "Regime", "Historical sleeve Sharpe by regime", manifest)
    return [fig, bars]


def diversification_figure(div_data: dict, *, manifest: dict | None = None) -> go.Figure:
    history = div_data["history"]
    fig = _panels("Top risk contributors", "Rolling 60-day estimates", secondary=(False, True))
    bars = _ranked_bars(div_data["risk_share"], "Risk share", count=8, fmt=".1%")
    bars.showlegend = False
    fig.add_trace(bars, row=1, col=1)
    _line(fig, history.correlation, "TS / XS correlation", TEAL, row=2)
    _line(fig, history.benefit, "Diversification benefit", GOLD, row=2, secondary=True)
    fig.add_hline(y=0, line_color=MUTED, line_dash="dash", row=2, col=1)
    fig.update_yaxes(tickformat=".0%", row=2, col=1, secondary_y=True)
    _finish(fig, "Risk", "Diversification", manifest)
    fig.update_xaxes(tickformat=".0%", row=1, col=1)
    fig.update_xaxes(type="date", row=2, col=1)
    return fig


def replay_figure(replay_data: dict, *, manifest: dict | None = None) -> go.Figure:
    history = replay_data["context"]
    date = pd.Timestamp(replay_data["date"])
    if date.tzinfo is None:
        date = date.tz_localize(history.index.tz)
    elif history.index.tz is None:
        date = date.tz_convert(None)
    window = pd.Timedelta(days=45)
    history = history.loc[date - window:date + window]
    fig = _panels("Price and forecast", "Held and target weights", secondary=(True, False))
    _line(fig, history.price, "Price", BLUE, row=1)
    _line(fig, history.ts_forecast, "TS forecast", TEAL, row=1, secondary=True)
    _line(fig, history.held_weight, "Held", PURPLE, row=2)
    _line(fig, history.target_weight, "Target", CORAL, row=2)
    fig.add_vline(x=date.isoformat(), line_color=GOLD, line_dash="dash", line_width=2)
    fig.update_yaxes(tickformat=".1%", row=2, col=1)
    return _finish(fig, "Replay", f"{_symbol(replay_data)} · {date:%d %b %Y}", manifest, dates=True)


def sleeves_figure(sleeves_data: dict, *, manifest: dict | None = None) -> go.Figure:
    equity = sleeves_data["equity"]
    fig = _panels("Cumulative growth · base 1", "Rolling 60-day correlation")
    for name, color in zip(("TS", "XS", "Netted Total", "Isolated Pairs"), PALETTE):
        if name in equity and equity[name].notna().any():
            _line(fig, equity[name], name, color, row=1)
    _line(fig, sleeves_data["rolling_corr_60d"], "TS / XS", GREEN, row=2)
    fig.add_hline(y=0, line_color=MUTED, line_dash="dash", row=2, col=1)
    return _finish(fig, "Portfolio", "Sleeve performance", manifest, dates=True)


def pairs_figure(pairs_data: dict, *, manifest: dict | None = None) -> go.Figure:
    returns = pairs_data["equity"] - 1
    if pairs_data["pairs"].empty:
        raise ValueError("No isolated pair positions available")
    weights = pairs_data["pairs"].set_index("pair").reindex(returns.columns)
    gross = weights.alt_weight.abs() + weights.btc_weight.abs()
    share = weights.concentration_share
    fig = _panels("Cumulative returns", "Gross allocation and concentration")
    for pair, color in zip(returns, PALETTE):
        _line(fig, returns[pair], pair, color, row=1)
    for values, label, color in ((gross, "Gross allocation", TEAL), (share, "Concentration", GOLD)):
        fig.add_trace(_bars(returns.columns, values, label, horizontal=True, color=color), row=2, col=1)
    fig.update_layout(barmode="group")
    fig.update_yaxes(tickformat=".0%", row=1, col=1)
    _finish(fig, "Isolated pairs", "BTC crosses", manifest)
    fig.update_xaxes(tickformat=".0%", row=2, col=1)
    fig.update_xaxes(type="date", row=1, col=1)
    return fig
