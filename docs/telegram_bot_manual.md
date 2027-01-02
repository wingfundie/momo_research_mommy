# Strategy A Telegram manual

Type a command with a slash or use plain text in private chat. For example, `/bc ETH 6m` and `bc ETH 6m` open the same charts. The bot never sends orders. The `/refresh` command updates stored market data and the Strategy A snapshot.

Start with `/today` for net direction, estimated trading cost, conflicts and seven-day leaders. Tap Rebalance or Conflicts to see the rows behind each count. Portfolio and Perf 1y open the book and historical results. Stale data and pending settlement appear in the first line.

Try `/why ETH` for the weight calculation, then choose Speeds, Chart, Replay or Contrib. Styled keyboards have up to four buttons and one primary action at most. Portfolio switches between percentages and USD. Attribution keeps the selected lookback across views.

Native Bot API 10.1+ Rich Messages are enabled by default. Expand details for legends and longer tables. If Telegram rejects the rich request, the bot automatically sends ASCII monospace tables up to 34 columns wide. Set `MOMO_TELEGRAM_RICH_MESSAGES=false` to always use this fallback. Use **Show all** for the full portfolio, rebalance or conflicts list in pages of up to 4,096 characters. Non-ASCII symbols use short identifiers in fallback tables.

## What the numbers mean

Strategy A combines two continuous breakout sleeves over 20, 40, 80, 160 and 320 days. TS follows each asset’s own trend. XS measures its strength relative to the universe and is dollar neutral. Their buffered sum is the model target, which can have net exposure. A positive TS trend, negative XS signal and positive target can all occur for one coin.

The default model uses a $100,000 base, 25% annual volatility target, 3.0× gross cap and 10% final buffer. Signals use the completed daily candle. Targets apply at the next 01:00 UTC open. When the open is pending, sizing is provisional and the unsettled return is missing.

## Daily updates

While the bot runs, it starts two updates by default.

- **00:03 UTC (08:03 SGT)** pulls the completed daily candles and funding to prepare targets before the 01:00 UTC execution open. Check the cutoff in `/health` before using the targets.
- **01:06 UTC (09:06 SGT)** collects the execution opens after the 01:05 UTC settlement threshold. Wait for `/health` to show the new cutoff and settled status before reading the final return.

On startup the bot checks for missing or stale data and overdue settlements. Automatic runs retry twice at five-minute intervals. To request one immediate attempt, send `/refresh` in an authorized private chat or tap **Refresh** on a stale or pending health report. The bot acknowledges the request and sends the result when it finishes. If a run is already active, it shows the trigger and start time.

**SR** is the individual coin’s annualized standalone breakout Sharpe. It is a display diagnostic and never controls sizing. The signal tables and ticker charts use the requested window, defaulting to all history. SR shows a dash with fewer than 30 valid returns or zero volatility. Portfolio rows use the snapshot’s full-history SR. Str is the breakout forecast and Rk is the XS percentile.

## Signals and charts

| Command | What to look for |
|---|---|
| `why ETH [full]` | TS forecast, universe mean, XS percentile, sleeve weights, held and target size, volatility sizing, buffer and gross cap. Add `full` for the raw target, band and individual speeds. |
| `speeds ETH [lookback]` | Five forecasts, directions, eligibility, forecast diversification multiplier (FDM), agreement and recent flips. Defaults to 120d. |
| `eligibility [ETH]` or `elig [ETH]` | With a coin, check available days and quarterly cost drag against the 0.13 SR cap. Without a coin, compare pass, cost and maturity counts across speeds. |
| `conflicts [N]` | Opposing sleeves and target reversals ordered by the absolute weight gap. The preview shows up to 12 rows. |
| `replay ETH [YYYY-MM-DD]` | Reconstruct the decision, five speeds, next open and settled contribution. Without a date, use the latest sign flip, then the largest weight change, then a recent day. |
| `changes [N] [lookback]` | Largest target moves and their forecast changes. The estimated driver can be forecast, relative strength, volatility, buffer or entry/exit. Defaults to 1d. |
| `distribution [lookback]` | Forecast paths, interquartile band, mean and positive breadth. Defaults to 180d. |

Both naming families use the same snapshot. For signal tables, add `[N] [lookback]`. N defaults to 10 per side and is limited to 1–25. Lookbacks cover 1–3650 days using `d` for days, `w` for weeks, `m` for 30-day months or `y` for 365-day years. Use `all` for full available history. Examples include `7d`, `45d`, `12w`, `6m` and `1y`. These windows change reporting only.

| Momentum | Breakout | Output |
|---|---|---|
| `mom_sig_str` | `breakout_sig_str` | Positive and negative XS signals by relative strength |
| `mom_sig_sr` | `breakout_sig_sr` | Positive and negative TS trends by standalone SR |
| `mom_l1` | `breakout_l1` | Layer 1 strength |
| `mom_eth_beta` | `breakout_eth_beta` | Ethereum ecosystem strength |
| `mom_sol_beta` | `breakout_sol_beta` | Solana ecosystem strength |
| `mom_meme` | `breakout_meme` | Meme coin strength |
| `mom_sr_100` | `breakout_sr_100` | Broad-universe SR ranking |
| `mom_str_100` | `breakout_str_100` | Broad-universe strength |
| `mc TICKER [lookback]` | `bc TICKER [lookback]` or `chart_breakout TICKER [lookback]` | SR, standalone returns vs buy-and-hold, price and forecast, XS rank, portfolio weights, contribution and all five speeds |
| `portfolio_momo` | `portfolio_breakout` | Binance account side, TS trend, XS sleeve direction and net target. Aligned compares the account side with the target sign. Actual weight uses signed position notional divided by model sizing capital. **Trade = Model − Acct**, in percentage points of sizing capital. Positive means buy and negative means sell. The largest absolute trade appears first. Hedge-mode legs are netted per coin. Requires account read access. |

## Portfolio

| Command | Output |
|---|---|
| `portfolio [share\|usd] [lookback]` | Netted long, short, gross and net targets, TS and XS exposure, position sizes, ticker SR and composition. A lookback adds exposure history. |
| `rebalance` | Model held weights to buffered targets. OPEN, CLOSE, FLIP, REDUCE or INCREASE with signed dollar trades and target weights. Includes one-way traded notional, fee plus slippage in dollars and basis points of capital, and trades suppressed by the buffer. |
| `sleeves [lookback]` | Exposure, compounded returns, Sharpe, drawdown and annual volatility for TS, XS, netted total and separate pairs. Includes 60-day TS/XS correlation and diversification benefit. Defaults to all history with 30d, 90d and 1y returns. |
| `pairs` or `breakout_pairs` | Strategy 28 alt and BTC hedge weights, forecasts and concentration. Pair returns, drawdown and Sharpe use gross leg returns before costs. Expand details for the combined BTC hedge. |
| `risk [share\|usd] [lookback]` | Exposure history, ex-ante and 60-day realized volatility, BTC beta, sector concentration and risk contributors. Defaults to 1y. |
| `diversification [lookback]` or `div` | Sleeve and net volatility, diversification benefit, rolling correlation, effective bets by weight and risk, and top coin and sector contributions. Defaults to 1y. |

The portfolio table shows absolute percentages or $k and quantities within each side. Rebalance uses model holdings, independent of your Binance account. Quantities use the snapshot price and Binance size and minimum rules when available. Exchange rules are cached for six hours. Compact quantities are rounded for display. The daily briefing uses an unrounded preview, so its estimate may differ from the executable model list. The composition chart shows up to 30 largest targets. The preview shows up to 12 targets per side.

TS and XS daily returns are gross contributions. Their daily sum is the gross primary return. The netted total includes fees, slippage and funding. Separately compounded sleeve returns need not sum to the compounded total.

**Pairs are isolated from the primary portfolio and rebalance.** ETHBTC, SOLBTC, XRPBTC, HYPEBTC and ZECBTC are hindsight-selected with high ZEC concentration. The BTC hedge is the negative alt weight multiplied by the alt/BTC volatility ratio Rₜ. The net BTC total counts the combined hedge once. Current snapshots report the separate pairs ledger. On older snapshots without that ledger the engine estimates gross returns using available execution prices. The signal on day t earns the open-to-open return from t+1 to t+2.

## Performance

| Command | Output |
|---|---|
| `performance [lookback] [ASSET]` or `/perf` | Net portfolio results and drawdown, with an optional asset comparison, beta and relative wealth. Defaults to 1y. |
| `attribution [mode or TICKER] [lookback] [N]` or `attr` | Defaults to a 30d summary. Try `attr ticker 7d 5`, `attr sector`, `attr strategy`, `attr drawdown 1y` or `attr ETH 6m`. |
| `speeds performance [lookback]` or `speeds perf` | Standalone directional results by horizon, annual turnover and costs, holding days and correlation. ΔSR is composite Sharpe minus Sharpe without that horizon on common dates. |

Attribution sums daily contributions. Dollar impact uses model capital. A coin’s risk share measures its contribution to portfolio variance and can be negative. Drawdown mode shows the current decline if deeper than 2%, otherwise the largest decline in the window. It lists the peak, trough and largest coin impacts. Missing observations appear as a dash or `n/a`.

Older snapshots may lack per-coin costs, funding and the original horizon diagnostics. The bot can reconstruct approximate horizon gates from available prices, but exact historical eligibility and buffer effects require a refreshed snapshot. A missing cost or funding value does not imply zero.

## Research

- `model` shows methodology, settings, observation counts and net Sharpe. Validation uses separate **Design 2022–2024**, **OOS Confirmation 2025** and **OOS Holdout 2026** samples through the freeze. **Forward Live** starts strictly after the freeze. **Full 2022–present** is a separate aggregate that includes the other samples.
- `forward` shows the configuration ID, freeze date, settled observations, return, Sharpe and drawdown. From two observations onward the equity chart compares forward model results with the compounded pre-freeze daily mean since 2022. With no prior sample it uses a flat reference. These are model results, independent of account fills.
- `regime [lookback]` shows direction, breadth, dispersion, correlation and volatility with historical percentiles. The chart defaults to 90d. Historical buckets group returns by the preceding regime and show sample sizes. These observations never modify the strategy.
- `learn [topic]` gives a snapshot example. Try `ts`, `xs`, `pairs`, `buffering` (or `buffer`), `fdm` (or `speeds`), `vol` or `regime`. The overview has quick topic buttons.

## Operations

| Command | Output |
|---|---|
| `execution` | Read-only SQLite metrics overall and by ADV tier. Mean, median and p95 are in basis points. Positive values are adverse. |
| `health` | Cutoff, open coverage, settlement, universe size, next scheduled refresh and any outstanding refresh error. |
| `refresh` | Refresh market inputs and rebuild Strategy A once. Private chat only. Configured user and chat allowlists apply. |
| `manual` or `help` | In-chat command guide. |

The benchmark report separates **00:00 → 01:00 UTC** overnight market drift, **01:00 UTC → submit** drift and **01:00 UTC → fill** shortfall. The legacy section reports midnight-to-submit latency, submit-to-fill execution, midnight-to-fill total slippage and fees for all fills. Records without a measured 01:00 UTC benchmark stay out of the benchmark sample. Reading this report never creates or migrates the database.

Append `legacy` to a signal, ticker, account or pair command to request its previous per-ticker engine. Examples include `mom_sig_str legacy`, `bc SOL 6m legacy` and `breakout_pairs legacy`. The old price and parameter files must exist. Legacy pairs also require pair parameters. Missing files produce a notice and the Strategy A view.

For the full interactive HTML operator guide (with diagrams, playbooks, searchable command directory, and visual examples), open [strategy_a_bot_documentation.html](strategy_a_bot_documentation.html). For configuration, refresh and dashboard publication, see the [repository guide](../readme.md).
