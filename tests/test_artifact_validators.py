import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from scripts import validate_artifacts as artifacts
from scripts.validate_production_like_results import validate


def test_refreshed_input_validation(tmp_path, monkeypatch):
    inputs = tmp_path / "crypto_momentum_research/inputs"
    inputs.mkdir(parents=True)
    days = pd.date_range("2026-01-01", periods=5)
    monkeypatch.setattr(artifacts, "expected_last_complete_open_time", lambda _: days[-1])
    manifest = dict(members=1, members_with_prices=1, provider="test", point_in_time=True,
                    universe_method="fixed", as_of=str(days[0]), price_start=str(days[0]), price_end=str(days[-1]))
    coverage = dict(status="complete", required_candle=str(days[-1]), failures={}, missing_close=[],
                    missing_open=[], missing_funding=[], funding_interval_hours={"BTCUSDT": 8})
    (inputs / "input_manifest.json").write_text(json.dumps(manifest))
    (inputs / "refresh_coverage.json").write_text(json.dumps(coverage))
    (inputs / "current_universe_snapshot.csv").write_text("symbol,member\nBTCUSDT,True\n")
    panel = pd.DataFrame({"BTCUSDT": 100.}, index=days)
    panel.to_parquet(inputs / "research_prices.parquet")
    opens = inputs / "portfolio_open_prices.parquet"
    panel.to_parquet(opens)
    events = pd.DataFrame(dict(funding_time=pd.date_range(days[0], periods=15, freq="8h"),
                               symbol="BTCUSDT", funding_rate=.001, mark_price=100.))
    events.to_parquet(inputs / "funding_events.parquet")
    artifacts._validate_inputs(tmp_path)
    panel.iloc[1:].to_parquet(opens)
    with pytest.raises(ValueError, match="Missing open"):
        artifacts._validate_inputs(tmp_path)
    panel.to_parquet(opens)
    events.loc[4, "mark_price"] = np.inf
    events.to_parquet(inputs / "funding_events.parquet")
    with pytest.raises(ValueError, match="marks"):
        artifacts._validate_inputs(tmp_path)
    monkeypatch.setattr(artifacts, "expected_last_complete_open_time", lambda _: days[-1]+pd.Timedelta(days=1))
    with pytest.raises(ValueError, match="stale"):
        artifacts._validate_inputs(tmp_path)


def test_v2_reconciles_and_rejects_invalid_results(tmp_path):
    def save(name, frame):
        frame.to_parquet(tmp_path / f"{name}.parquet", index=False)

    def write(name, payload):
        (tmp_path / f"{name}.json").write_text(json.dumps(payload))

    dates = pd.date_range("2023-01-01", periods=5)
    write("study_manifest", dict(
        tested_configuration_count=2, candidate_fold_scores=2, selected_outer_fold_configurations=2,
        selection_uses_holdout_metrics=False, production_signals_changed=False, prospective_observations=2,
        outer_folds=[dict(fold="2023", cutoff="2022-12-31", test_start=str(dates[0]), test_end=str(dates[-1]))],
        funding_coverage=dict(events=5, finite_mark_prices=5, unresolved_pre_eligibility=0,
                              unresolved_post_eligibility=0), rolling_metric_windows_days=[90],
        gross_cap=1., net_cap=.01))
    write("all_tested_configurations", dict(configuration_count=2, configurations=["a", "b"]))
    write("selected_deployable_configurations", dict(configurations=["a", "b"]))
    selection = pd.DataFrame(dict(variant="expanding", family="trend", fold="2023", model=["a", "b"],
                                  config_id=["a", "b"], selected=True, rank=[1, 2], gross_cap=1.))
    save("candidate_score_ledger", selection)
    save("rolling_selection_ledger", selection)
    save("rolling_metrics", pd.DataFrame({"window_days": [90]}))
    for name in ("outer_fold_metrics", "stitched_oos_metrics"):
        save(name, pd.DataFrame({"net_sharpe": [1., 2.]}))
    with sqlite3.connect(tmp_path / "production_shadow.sqlite") as db:
        pd.DataFrame(dict(timestamp=["2023-01-01", "2023-01-02"], model="a")).to_sql("emitted_signals", db)

    def ledger(duplicate=False):
        returns = [.01, -.03, .02, -.02, .01]
        second = returns if duplicate else returns[::-1]
        state = pd.DataFrame(dict(timestamp=list(dates)*2, variant="expanding",
                                  strategy=["trend_slot_1"]*5 + ["trend_slot_2"]*5,
                                  net_return=returns+second, fee=.001, slippage=0., funding=.001,
                                  gross_return=returns+second, gross_exposure=.8, net_exposure=0.))
        save("daily_portfolio_state", state)
        positions = state[["timestamp", "variant", "strategy"]].assign(net_return_contribution=state.net_return/2)
        save("daily_ticker_positions", pd.concat([positions.assign(symbol="A", held_weight=.4),
                                                   positions.assign(symbol="B", held_weight=-.4)]))
        stitched = state.pivot(index="timestamp", columns=["variant", "strategy"], values="net_return")
        stitched.to_parquet(tmp_path / "stitched_oos_returns.parquet")
        return stitched

    stitched = ledger()
    validate(tmp_path, "v2")
    with pytest.raises(ValueError, match="Insufficient active"):
        validate(tmp_path, "v2", min_active_symbols=3)
    (stitched + .01).to_parquet(tmp_path / "stitched_oos_returns.parquet")
    with pytest.raises(AssertionError):
        validate(tmp_path, "v2")
    ledger(duplicate=True)
    with pytest.raises(ValueError, match="redundant"):
        validate(tmp_path, "v2")
