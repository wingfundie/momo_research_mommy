## momo_bot_local

Telegram bot + strategy code for momentum/breakout style signals.

### Setup

1) Create a virtualenv and install deps:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2) Create a `.env` file (see `.env.example`) and set:
- `TELEGRAM_BOT_TOKEN`
- `BINANCE_API_KEY`
- `BINANCE_API_SECRET`

3) Data files
- Momentum reads from `./data_store/tickers_price_data_4h.pkl` and params from `./data_store/optimized_crypto_weights_carver.pkl` by default.
- Breakout is optional and only enabled if both files exist:
  - `MOMO_BREAKOUT_PRICE_DATA_PATH` (defaults to `./data_store/crypto_tickers_1d.pkl`)
  - `MOMO_BREAKOUT_PARAMS_PATH` (defaults to `./data_store/optimized_breakout_params.pkl`)

You can override paths via env vars in `.env`.

### Run

```bash
python3 mom_break_bot.py
```

### Corrected XSec20 momentum commands

Momentum commands use the pinned `xsm_ic20_dollar_neutral_vol60` model by default.
Append `legacy` to use the original per-ticker parameter engine, for example
`/mom_sig_str legacy` or `/mc SOL legacy`.

- `/mom_sig_str [N]` and `/mom_sig_sr [N]`: relative-strength and standalone-Sharpe rankings.
- `/portfolio [share|usd]`, `/rebalance`, `/risk [share|usd]`: the read-only $100k model portfolio.
- `/performance [30d|90d|1y|all] [asset]`: model performance, optionally against any Binance USDT asset.
- `/distribution [30d|90d|180d|1y|all]`: ticker paths, 25th/75th percentiles, mean signal and breadth.
- `/model`, `/changes [N]`, `/health`: model lineage, daily changes, and data freshness.
- `/portfolio_momo`: assess current Binance positions against momentum and XSec signals; it never drives model sizing.

Every registered bot command also accepts slash-free private-chat input. For example,
`portfolio usd`, `mc SOL`, `performance 1y BTC`, and `mom_sig_str 10` behave exactly like
their `/portfolio usd`, `/mc SOL`, `/performance 1y BTC`, and `/mom_sig_str 10` forms.

Historical commands accept flexible lookbacks such as `45d`, `12w`, `6m`, `2y`, and `all`.
Use `manual` or `help` in Telegram, or read [the complete command manual](docs/telegram_bot_manual.md).

All generated charts share the dark composition-card theme used by the Telegram analytics views.

Refresh completed daily candles, opens, funding and the immutable runtime snapshot before the
bot's reporting window:

```bash
python scripts/refresh_xsec20_snapshot.py
```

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
It validates portfolio and ticker consistency and rejects refresh failures before uploading.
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
pytest -q
```

### Notes
- Do **not** commit `.env` (it contains secrets); `.gitignore` excludes it.
- The bot writes chart images to `./charts/` and `./momo_charts/` at runtime.
