# momo_bot_local

The Telegram bot runs **Strategy A, Two-Sleeve Continuous Breakout (20–320d)**. The directional time-series sleeve (TS) and continuous demeaned cross-sectional sleeve (XS) combine into one buffered target. The bot updates market data and reports model positions. It never places orders.

### Setup

Create a virtual environment and install dependencies. On Windows PowerShell use

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Use `.env.example` to configure `.env`. Set `TELEGRAM_BOT_TOKEN` and configure `BINANCE_API_KEY` and `BINANCE_API_SECRET` for account access. Keep credentials out of version control.

| Setting | Default | Meaning |
|---|---|---|
| `MOMO_ENGINE` | `carver_v4_bo_two_cont_ex_fast5` | Breakout horizons of 20, 40, 80, 160 and 320 days |
| `MOMO_EXECUTION_BASIS` | `0100utc` | Next 01:00 UTC open |
| `MOMO_TARGET_VOL` | `0.25` | 25% annual volatility target |
| `MOMO_GROSS_CAP` | `3.0` | 3.0× gross cap on primary holdings |
| `MOMO_FINAL_BUFFER_FRAC` | `0.10` | 10% final trade buffer |
| `MOMO_PORTFOLIO_VALUE` | `100000` | USD sizing base |
| `MOMO_PAIRS_TARGET_VOL` | `0.10` | Separate pairs volatility target |
| `MOMO_TELEMETRY_DB_PATH` | `data_store/execution_telemetry.sqlite` | Local execution observations |

The default configuration ID is `0e6f40858ae684e9e218`. Changing the engine, execution basis, volatility target, gross cap or final buffer changes the configuration ID. Rebuild the runtime after changing settings and check `/model` and `/health`.

### Run and use the bot

With market inputs and a current snapshot in place, start the bot with `python mom_break_bot.py`. Commands work with or without a slash in private chat. Start with `/today` for a daily briefing and navigation. Try `/why ETH full`, then tap Speeds, Chart, Replay or Contrib. Lookbacks accept days, weeks, 30-day months, 365-day years and `all`.

- `/speeds ETH` shows the five forecasts. `/speeds perf 1y` compares horizon returns and leave-one-out Sharpe. `/eligibility` (`/elig`) checks rule gates. `/conflicts` highlights opposing signals. `/replay ETH` selects a flip or major change, or accepts a date.
- `/attribution` (`/attr`) switches between ticker, sector, strategy and drawdown views. Try `/attr ETH 6m` for one coin. `/diversification` (`/div`) reports effective bets. `/regime` is observational. `/learn` explains the methodology with current examples.
- `/forward` tracks settled post-freeze model results. `/model` separates Design 2022–2024, OOS Confirmation 2025, OOS Holdout 2026 and Forward Live. Research ends at the freeze. Full 2022–present is labeled separately as an aggregate.
- `/mom_sig_str` and `/breakout_sig_str` rank XS strength. `/mom_sig_sr` and `/breakout_sig_sr` rank by standalone breakout Sharpe. Both families support the suffixes `l1`, `eth_beta`, `sol_beta`, `meme`, `sr_100` and `str_100`.
- `/mc`, `/bc` and `/chart_breakout` show individual ticker SR and charts. SR is diagnostic only and never sets weights.
- `/portfolio` displays netted targets and sleeve exposure. `/rebalance` compares held model weights with buffered targets. `/portfolio_momo` and `/portfolio_breakout` compare live Binance positions with TS, XS and the net target.
- `/sleeves` reports TS and XS gross performance, netted total and the separate pairs sidecar. `/pairs` and `/breakout_pairs` show five hindsight-selected BTC crosses with high ZEC concentration. The pairs book stays out of primary sizing and trades.
- `/execution` reads SQLite without migration. It separates overnight drift (00:00 → 01:00 UTC), 01:00 UTC benchmark-to-submit drift and benchmark-to-fill shortfall from legacy midnight-based metrics by ADV tier.
- `/performance` (alias `/perf`, for example `/perf 1y BTC`), `/risk`, `/distribution` and `/changes` provide historical analytics. `/model` and `/health` report settings and freshness. Use `/manual`, `/help`, the [interactive HTML bot documentation](docs/strategy_a_bot_documentation.html), or the [Markdown command manual](docs/telegram_bot_manual.md).

All breakout commands register even without legacy files. Add `legacy` to a signal, account, pair or ticker command to request the previous engine. It needs the corresponding price and parameter files or a supported parameter bundle. Legacy pairs also need `MOMO_BREAKOUT_PAIRS_PARAMS_PATH`. Missing files produce a notice and a Strategy A response.

### Refresh and publish

While `mom_break_bot.py` runs, Strategy A starts a refresh at **00:03 UTC (08:03 SGT)** to prepare targets from the completed daily candle before the 01:00 UTC execution open. The **01:06 UTC (09:06 SGT)** refresh collects the execution opens after the five-minute settlement window. These are start times. Check `/health` for the cutoff, settlement, next run and any outstanding error. While `incomplete_final_open` is true, the final net and gross returns are unavailable.

On startup the bot catches up missing, unreadable or stale snapshots and pending opens past settlement. Automatic attempts time out after 30 minutes each and retry twice, five minutes apart. Send `/refresh` or `refresh` for a single immediate attempt, even with scheduling disabled. The bot replies when it starts and finishes. Overlapping requests report the active run. Only private chats can request a refresh. Set `MOMO_TELEGRAM_ALLOWED_USER_IDS` to restrict access. Without allowlists any private user can trigger this work.

| Setting | Default | Meaning |
|---|---|---|
| `MOMO_AUTO_REFRESH_ENABLED` | `true` | Enable the scheduler and startup check |
| `MOMO_AUTO_REFRESH_TIMES_UTC` | `00:03,01:06` | Comma-separated daily UTC times in HH:MM format |
| `MOMO_AUTO_REFRESH_ON_STARTUP` | `true` | Catch up at startup when needed |
| `MOMO_AUTO_REFRESH_TIMEOUT_SECONDS` | `1800` | Timeout per child process |
| `MOMO_AUTO_REFRESH_RETRY_DELAY_SECONDS` | `300` | Delay between automatic attempts |
| `MOMO_AUTO_REFRESH_MAX_RETRIES` | `2` | Extra attempts per automatic run |
| `MOMO_AUTO_REFRESH_PUBLISH_DASHBOARD` | `false` | Attempt publication after local success |
| `MOMO_DASHBOARD_BASE_URL` | `https://acausal-cross-asset-dashboard.onrender.com` | Destination for optional publication |
| `MOMO_DASHBOARD_ENV_FILE` | unset | Private file containing `RENDER_DATA_UPLOAD_TOKEN` |

The bot shares `data_store/dashboard_publish.lock` with the combined dashboard runner. Automatic attempts retry if the lock is busy. Publication errors are logged separately and leave the local refresh successful. Keep optional publication disabled if another job handles delivery.

For a standalone rebuild with other producers idle, refresh completed candles, quote volume, funding and execution opens and rebuild the schema 3 runtime in `data_store/xsec20_runtime` with

```bash
python scripts/refresh_xsec20_snapshot.py
```

The refresh uses historical 01:00 UTC seed prices and new hourly observations. Check `/health` for exact open coverage and daily fallback counts.

Run `python scripts/refresh_xsec20_snapshot.py --refresh-universe` separately for monthly maintenance.
Daily refresh keeps the current universe pinned. The combined runner prints a warning when
`universe_as_of` precedes the current UTC month. It does not silently change the universe.
Successful per-symbol input updates are retained when another symbol fails, but the command
exits unsuccessfully and does not rebuild the model until required close, open, and funding
coverage passes. Explicit terminal exchange statuses exempt historical calibration symbols.
A nonmember contract absent from a successful complete exchange-info response is exempt only
when stored positive historical prices establish its prior existence. Unknown empty columns
remain required. Portfolio members are never exempt.

Funding coverage uses Binance's adjusted funding intervals and its default eight-hour interval.
The refresh refetches the target day to repair interior missing settlements and checks every
expected settlement with a finite rate. Millisecond settlement timestamp jitter is accepted.
`--skip-funding` skips acquisition, not coverage validation. Existing funding must still cover
the target day. A failed model rebuild cannot turn a cached fallback into producer success.

Publish the validated production snapshot and the lightweight research dashboard inputs to the
cross-asset dashboard after a successful refresh:

```bash
python scripts/publish_dashboard_snapshot.py \
  --publish \
  --base-url https://acausal-cross-asset-dashboard.onrender.com \
  --env-file "../../upd_dash_board/.env"
```

The publisher requires the pinned configuration and the latest complete daily UTC candle.
It checks cutoff coverage against the declared universe and standalone symbols. Delisted symbols can remain in ticker history. It validates portfolio and ticker consistency and rejects refresh failures before uploading. The optional isolated pairs table travels separately in the bundle.
It checks destination free space against missing upload bytes plus 256 MiB of headroom.
`REFRESH_MIN_FREE_BYTES` or `--headroom-bytes` sets this reserve.
Zero free bytes fail before any upload. Storage remediation and deletion require separate approval.

Exports are immutable. A retry reuses a validated existing export rather than rebuilding or deleting it.
Remote partial files must match the local byte prefix by SHA-256 before resumption.
A lost chunk response or offset conflict triggers HEAD reconciliation and a content check.
Conflicting content requires a new version. Active version files are never overwritten.
Activation occurs only after upload completion, and publication succeeds only after health readback
reports the exact manifest SHA-256, version, configuration, cutoff, and `fresh` status.
Activation and readback use at most five attempts. A lost activation response is resolved by readback.

After approved disk recovery, publish the existing bundle without running the model:

```bash
python scripts/publish_dashboard_snapshot.py \
  --publish \
  --bundle data_store/dashboard_exports/20261122T053619Z \
  --base-url https://acausal-cross-asset-dashboard.onrender.com \
  --env-file "../../upd_dash_board/.env"
```

Use an export for the latest complete UTC day. Yesterday's export becomes stale after the next UTC
midnight and the publisher rejects it. `--overwrite-existing` has been removed.

For the daily scheduled job, refresh and publish in one fail-fast command:

```bash
python scripts/refresh_and_publish_dashboard.py \
  --base-url https://acausal-cross-asset-dashboard.onrender.com \
  --env-file "../../upd_dash_board/.env"
```

The runner first reuses a current validated export or packages a current valid runtime.
It runs model production only when neither exists, unless `--refresh-universe` is explicit.
An OS-held process lock excludes concurrent daily, monthly, and manual runner writes.
Process exit releases the lock, so a remaining lock file does not need deletion.
`data_store/dashboard_publish_state.json` records the stage, bundle identity, attempts, and last error.
Only verified online readback records `confirmed`.

Defaults bound the refresh subprocess to 14,400 seconds and each publication attempt to 1,800 seconds.
The runner retries publication three times with a 60-second delay, always using the same export.
`--refresh-timeout`, `--publish-timeout`, `--publish-attempts`, and `--retry-delay` set these limits.
Refresh failure prevents publication. Exhausted publication attempts exit unsuccessfully.

For unattended hourly catch-up, run this command under your existing process supervisor:

```bash
python scripts/refresh_and_publish_dashboard.py \
  --base-url https://acausal-cross-asset-dashboard.onrender.com \
  --env-file "../../upd_dash_board/.env" \
  --watch --interval-seconds 3600 \
  --refresh-timeout 14400 --publish-timeout 1800 \
  --publish-attempts 3 --retry-delay 60
```

Watch mode starts immediately, logs each failed cycle to stderr, and tries again after the interval.
It does not imply that a failed cycle succeeded. Stop the supervisor to stop the loop.
Monthly `--refresh-universe` is a separate one-shot command and cannot be combined with `--watch`.
Alternatively, schedule the one-shot daily command hourly with missed-start catch-up and captured
stdout and stderr. No scheduler, supervisor, webhook destination, or alert delivery is installed
by these scripts. The producer machine must remain online. Use the dashboard's independent
freshness monitor to detect a stopped producer.

### Shadow crypto momentum research

The causal portfolio research pipeline is isolated from production. It supports time-series and
cross-sectional momentum, event-level funding, point-in-time universe snapshots, deterministic
manifests and a dedicated dashboard. See [docs/crypto_momentum_research.md](docs/crypto_momentum_research.md).

### Tests

```bash
python -m pytest -q
```

### Notes
- Do **not** commit `.env` (it contains secrets); `.gitignore` excludes it.
- Strategy A uses native Bot API 10.1+ Rich Messages by default, with expandable tables and styled keyboards of up to four buttons. If rich delivery fails, the bot automatically sends 34-column ASCII monospace tables. Set `MOMO_TELEGRAM_RICH_MESSAGES=false` to force fallback. Tap Show all for paginated portfolio, rebalance or conflict lists.
- Strategy A caches snapshot analytics and uses a six-hour exchange rules cache. Matplotlib Agg renders charts directly into a bounded in-memory PNG cache. Legacy commands may write to `./charts/` and `./momo_charts/`.
