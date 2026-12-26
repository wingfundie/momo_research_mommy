from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
RESEARCH = ROOT / "data_store/crypto_momentum_research"
LEGACY_MANIFEST = ROOT / "data_store/crypto_momentum_research/complete_results/study_manifest.json"
LEGACY_REPORT = ROOT / "reports/crypto_momentum_complete_study_20260920.html"
EXPECTED_LEGACY_HASHES = {
    LEGACY_MANIFEST: "0b80acfcf2a5ae91f2ec45334e916c31521b58f465d63b395e1b990bb40ada5c",
    LEGACY_REPORT: "c7b73229834802185e75306c68419138fd8060bba579fc37caf10a08a5c0d1b3",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_slots(state, selected, folds, minimum):
    """Check each elected model on its active days within the corresponding fold."""
    stamps = pd.to_datetime(state.timestamp, utc=True)
    for variant, group in selected.groupby("variant"):
        rows = state.loc[state.variant.eq(variant)]
        daily = rows.pivot(index="timestamp", columns="strategy", values="net_return")
        slots = daily.filter(regex=r"_slot_\d+$")
        if slots.shape[1] < 2:
            raise ValueError(f"Missing slots for {variant}")
        corr = slots.corr().to_numpy()
        pairs = corr[np.triu_indices(len(corr), k=1)]
        if not np.isfinite(pairs).all() or pairs.max() >= .98:
            raise ValueError(f"Invalid or redundant slots in {variant}, max correlation {pairs.max()}")
        for row in group.itertuples():
            fold = folds[str(row.fold)]
            strategy = f"{row.family}_slot_{int(row.rank)}"
            period = stamps.between(pd.to_datetime(fold["test_start"], utc=True),
                                    pd.to_datetime(fold["test_end"], utc=True))
            held = rows.loc[period.loc[rows.index] & rows.strategy.eq(strategy)]
            active = held.loc[held.active_symbols.gt(0), "active_symbols"]
            if active.empty or active.min() < minimum:
                raise ValueError(f"Insufficient active symbols for {row.model} in {row.fold}")
            if held.gross_exposure.max() > row.gross_cap + 1e-10:
                raise ValueError(f"Gross cap exceeded for {row.model} in {row.fold}")


def validate(results: Path, version: str, min_active_symbols: int | None = None) -> None:
    def read_json(name):
        return json.loads((results / name).read_text(encoding="utf-8"))

    legacy = version == "v1"
    manifest = read_json("study_manifest.json")
    candidates = pd.read_parquet(results / "candidate_score_ledger.parquet",
                                 columns=["variant", "fold", "family", "model", "config_id"])
    selection = pd.read_parquet(results / "rolling_selection_ledger.parquet")
    selected = selection[selection.selected]
    state = pd.read_parquet(results / "daily_portfolio_state.parquet")
    keys = ["timestamp", "variant", "strategy"]
    positions = pd.read_parquet(results / "daily_ticker_positions.parquet",
                                columns=keys + ["symbol", "held_weight", "net_return_contribution"])
    rolling = pd.read_parquet(results / "rolling_metrics.parquet", columns=["window_days"])

    assert len(candidates) == manifest["candidate_fold_scores"] > 0
    assert candidates.config_id.nunique() == manifest["tested_configuration_count"] > 0
    assert not candidates.duplicated().any()
    assert len(selected) == manifest["selected_outer_fold_configurations"] > 0
    grouped = selected.groupby(["variant", "fold", "family"])
    assert grouped.size().equals(grouped.model.nunique())
    if legacy:
        assert len(candidates) == 892_800 and candidates.config_id.nunique() == 178_560
        assert len(selected) == 60 and grouped.size().eq(3).all()
        assert not selected.model.str.contains("320|control|optuna|legacy|unsmoothed", case=False).any()
    assert manifest["selection_uses_holdout_metrics"] is False
    coverage = manifest["funding_coverage"]
    assert coverage["events"] == coverage["finite_mark_prices"] + coverage["unresolved_pre_eligibility"]
    assert coverage["unresolved_post_eligibility"] == 0
    dates = pd.to_datetime(state.timestamp, utc=True)
    early = dates.dt.year.eq(2022) if legacy else dates.lt(pd.Timestamp("2023-10-31", tz="UTC"))
    assert state.loc[early, "funding"].abs().sum() > 0, "Missing early funding"
    assert set(rolling.window_days) == set(manifest["rolling_metric_windows_days"])
    folds = {str(fold["fold"]): fold for fold in manifest["outer_folds"]}
    assert all(pd.Timestamp(f["cutoff"]) < pd.Timestamp(f["test_start"]) for f in folds.values())

    assert not positions.duplicated(keys + ["symbol"]).any()
    assert np.isfinite(positions[["held_weight", "net_return_contribution"]]).all().all()
    positions["absolute"] = positions.held_weight.abs()
    positions["active"] = positions.absolute.gt(1e-12)
    aggregates = positions.groupby(keys, sort=False).agg(
        contribution=("net_return_contribution", "sum"), gross=("absolute", "sum"),
        net=("held_weight", "sum"), active_symbols=("active", "sum"),
    ).reset_index()
    reconciled = state.merge(aggregates, on=keys, validate="one_to_one")
    assert len(reconciled) == len(state) == len(aggregates) > 0
    assert np.isfinite(reconciled.select_dtypes(include="number")).all().all(), "Nonfinite daily metric"
    for key, value in [("net_return", "contribution"), ("gross_exposure", "gross"), ("net_exposure", "net")]:
        assert (reconciled[key] - reconciled[value]).abs().max() < 1e-12, key
    accounting = reconciled.gross_return - reconciled.fee - reconciled.slippage + reconciled.funding
    assert (reconciled.net_return - accounting).abs().max() < 1e-12
    expected = state.pivot(index="timestamp", columns=["variant", "strategy"], values="net_return")
    stitched = pd.read_parquet(results / "stitched_oos_returns.parquet")
    pd.testing.assert_frame_equal(stitched, expected, check_like=True, check_freq=False,
                                  check_exact=False, rtol=0, atol=1e-12)
    if not legacy:
        for name in ("outer_fold_metrics", "stitched_oos_metrics"):
            metrics = pd.read_parquet(results / f"{name}.parquet")
            numeric = metrics.select_dtypes(include="number")
            assert not numeric.empty and np.isfinite(numeric).all().all(), f"Invalid {name}"
        assert np.isfinite(selected.gross_cap).all() and selected.gross_cap.gt(0).all()
        gross_cap = float(manifest.get("gross_cap", selected.gross_cap.max()))
        net_cap = float(manifest.get("net_cap", gross_cap))
        assert np.isfinite([gross_cap, net_cap]).all()
        assert state.gross_exposure.max() <= gross_cap + 1e-10, "Gross exposure cap"
        assert state.net_exposure.abs().max() <= net_cap + 1e-10, "Net exposure cap"
        minimum = min_active_symbols if min_active_symbols is not None else manifest.get("min_active_symbols", 2)
        assert minimum >= 1
        check_slots(reconciled, selected, folds, minimum)

    catalog = read_json("all_tested_configurations.json")
    deployable = read_json("selected_deployable_configurations.json")
    assert catalog["configuration_count"] == len(catalog["configurations"]) == manifest["tested_configuration_count"]
    assert len(deployable["configurations"]) == len(selected)
    database = (results / "production_shadow.sqlite").resolve().as_uri()
    with sqlite3.connect(database + "?mode=ro", uri=True) as connection:
        observations = pd.read_sql_query(
            "SELECT timestamp, COUNT(DISTINCT model) AS models, COUNT(*) AS signals "
            "FROM emitted_signals GROUP BY timestamp", connection)
    assert len(observations) == manifest["prospective_observations"] >= 1
    assert observations.timestamp.notna().all() and observations.models.gt(0).all()
    if legacy:
        assert observations.models.eq(6).all()
        assert observations.signals.eq(6 * manifest["portfolio_assets"]).all()
        for path, expected_hash in EXPECTED_LEGACY_HASHES.items():
            assert digest(path) == expected_hash, f"Legacy production artifact changed: {path}"
    assert manifest["production_signals_changed"] is False
    print(f"PASS {version} selection, accounting, stitched returns and shadow observations reconcile.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a production-like walk-forward run.")
    parser.add_argument("--version", choices=["v1", "v2"])
    parser.add_argument("--results", "--results-dir", type=Path)
    parser.add_argument("--min-active-symbols", type=int)
    args = parser.parse_args()
    version = args.version or ("v1" if args.results and args.results.name.endswith("_v1") else "v2")
    validate(args.results or RESEARCH / f"production_like_walkforward_{version}", version, args.min_active_symbols)


if __name__ == "__main__":
    main()
