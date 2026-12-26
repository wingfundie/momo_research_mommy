from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from momo_bot.config import settings
from momo_bot.candles import expected_last_complete_open_time
from momo_bot.data_store import _read_pickle_compat
from momo_bot.data_validation import validate_price_frame


def _validate_price(path: Path, configured_frequency: str, strict: bool) -> bool:
    if not path.exists():
        print(f"MISSING {path}")
        return False
    df = _read_pickle_compat(path)
    result = validate_price_frame(
        df,
        path=path,
        configured_frequency=configured_frequency,
        strict=strict,
    )
    print(
        f"OK {path} rows={result.rows} cols={result.columns} "
        f"inferred={result.inferred_frequency} effective={result.effective_frequency} "
        f"missing_pct={result.missing_cell_pct:.3f}"
    )
    for warning in result.warnings:
        print(f"WARN {path}: {warning}")
    return True


def _validate_inputs(data_dir: Path) -> None:
    from scripts.refresh_xsec20_snapshot import _coverage_start, _funding_complete

    inputs = data_dir / "crypto_momentum_research/inputs"
    required = expected_last_complete_open_time("1d")
    manifest = json.loads((inputs / "input_manifest.json").read_text(encoding="utf-8"))
    coverage = json.loads((inputs / "refresh_coverage.json").read_text(encoding="utf-8"))
    universe = pd.read_csv(inputs / "current_universe_snapshot.csv")
    members = universe.loc[universe.member.astype(str).str.lower().isin(["true", "1"]), "symbol"]
    if (members.empty or members.isna().any() or members.duplicated().any()
            or manifest["members"] != len(members) or manifest["members_with_prices"] != len(members)
            or not isinstance(manifest["point_in_time"], bool) or not manifest["provider"]
            or not manifest["universe_method"] or pd.isna(pd.Timestamp(manifest["as_of"]))
            or not pd.Timestamp(manifest["price_start"]) <= pd.Timestamp(manifest["price_end"])):
        raise ValueError("Invalid input manifest or inconsistent universe")
    # input_manifest describes the original import. Refresh coverage dates the live panels.
    if (coverage["status"] != "complete" or coverage["failures"]
            or any(coverage[k] for k in ("missing_close", "missing_open", "missing_funding"))
            or pd.to_datetime(coverage["required_candle"], utc=True).tz_localize(None) != required):
        raise ValueError(f"Incomplete or stale input coverage, expected {required}")

    close_path = data_dir / "crypto_research_prices_1d.pkl"
    close = _read_pickle_compat(close_path) if close_path.exists() else pd.read_parquet(inputs / "research_prices.parquet")
    opens = pd.read_parquet(inputs / "portfolio_open_prices.parquet")
    for name, panel in (("close", close), ("open", opens)):
        panel.index = pd.to_datetime(panel.index, utc=True).tz_localize(None)
        if (panel.empty or panel.index.has_duplicates or panel.columns.has_duplicates
                or not panel.index.is_monotonic_increasing or panel.index[-1] != required
                or not panel.index.equals(panel.index.normalize())):
            raise ValueError(f"Invalid or stale {name} index")
        if ((panel <= 0) | np.isinf(panel)).any().any():
            raise ValueError(f"Invalid {name} prices")
        for symbol in members:
            missing = _coverage_start(panel, symbol, required, close if name == "open" else None)
            if missing is not None:
                raise ValueError(f"Missing {name} coverage for {symbol} at {missing}")

    events = pd.read_parquet(inputs / "funding_events.parquet")
    events = events.loc[events.symbol.isin(members)].copy()
    events["funding_time"] = pd.to_datetime(events.funding_time, utc=True)
    if (events.funding_time.isna().any() or events.duplicated(["symbol", "funding_time"]).any()
            or not np.isfinite(events[["funding_rate", "mark_price"]]).all().all()
            or events.mark_price.le(0).any()):
        raise ValueError("Invalid funding times, rates or marks")
    by_symbol = {symbol: rows for symbol, rows in events.groupby("symbol")}
    for symbol in members:
        hours = coverage["funding_interval_hours"][symbol]
        if symbol not in by_symbol or not _funding_complete(by_symbol[symbol], symbol, required, hours):
            raise ValueError(f"Missing funding for {symbol} through {required}")


def _validate_runtime(data_dir: Path) -> None:
    from scripts.publish_dashboard_snapshot import _validate_runtime as validate_snapshot

    runtime = data_dir / "xsec20_runtime"
    manifest = validate_snapshot(runtime)
    if (not np.isfinite(manifest["gross_cap"]) or manifest["gross_cap"] <= 0
            or manifest["universe_assets"] <= 0 or not isinstance(manifest["source_mtimes"], dict)
            or pd.isna(pd.Timestamp(manifest["generated_at"]))):
        raise ValueError("Invalid XSec20 manifest")
    history = pd.read_parquet(runtime / "ticker_history.parquet", columns=["symbol", "price"])
    if history.symbol.nunique() != manifest["universe_assets"] or not (
            history.price.dropna().gt(0) & np.isfinite(history.price.dropna())).all():
        raise ValueError("Invalid historical prices or runtime universe size")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate local model artifacts.")
    parser.add_argument("--all", action="store_true", help="Validate all configured artifacts.")
    parser.add_argument("--strict", action="store_true", default=settings.strict_data_frequency)
    args = parser.parse_args()

    ok = True
    for path, frequency in [(settings.momentum_price_data_path, settings.momentum_data_frequency),
                            (settings.breakout_price_data_path, settings.breakout_data_frequency)]:
        if path is not None:
            try:
                ok &= _validate_price(path, frequency, args.strict)
            except (ValueError, OSError, TypeError, KeyError) as exc:
                print(f"FAIL {path} {exc}")
                ok = False

    if args.all:
        for name, check in [("xsec20_runtime", _validate_runtime), ("crypto_momentum_research/inputs", _validate_inputs)]:
            try:
                check(settings.data_dir)
                print(f"OK {name}")
            except (ValueError, OSError, TypeError, KeyError, AttributeError) as exc:
                print(f"FAIL {name} {exc}")
                ok = False

    for path in [settings.momentum_params_path, settings.breakout_params_path, settings.breakout_pairs_params_path]:
        if path is None:
            continue
        if path.exists():
            print(f"OK {path}")
        else:
            print(f"MISSING {path}")
            ok = False

    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
