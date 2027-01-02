from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
import requests

from momo_bot.execution_telemetry import ExecutionTelemetryStore
from scripts import publish_dashboard_snapshot as publisher

from scripts.publish_dashboard_snapshot import build_bundle


@pytest.fixture(autouse=True)
def fixed_daily_target(monkeypatch):
    monkeypatch.setattr(publisher, "expected_last_complete_open_time", lambda _: pd.Timestamp("2026-09-21"))
    monkeypatch.setattr(publisher.time, "sleep", lambda _: None)
    monkeypatch.setattr(publisher, "truststore", None)


def test_build_bundle_validates_and_packages_runtime(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    runtime = root / "data_store/xsec20_runtime"
    runtime.mkdir(parents=True)
    manifest = {
        "schema_version": 3,
        "model": publisher.MODEL,
        "config_id": publisher.CONFIG_ID,
        "generated_at": "2026-09-22T02:53:26+00:00",
        "data_cutoff": "2026-09-21T00:00:00",
        "gross_cap": publisher.settings.gross_cap, "universe_assets": 1,
    }
    (runtime / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    pd.DataFrame(
        {"timestamp": [pd.Timestamp("2026-09-21")], "symbol": ["BTCUSDT"], "price": [100.], "absolute_forecast": [10.], "target_weight": [0.2], "held_weight": [0.2]}
    ).to_parquet(runtime / "ticker_history.parquet", index=False)
    pd.DataFrame(
        {"timestamp": [pd.Timestamp("2026-09-21")], "net_return": [0.01], "gross_exposure": [0.2]}
    ).to_parquet(runtime / "portfolio_daily.parquet", index=False)
    pd.DataFrame({"symbol": ["BTCUSDT"], "standalone_sr": [1.2]}).to_parquet(
        runtime / "standalone_sr.parquet", index=False
    )

    bundle = build_bundle(root=root, output_root=tmp_path / "exports", version="test-v1")

    bundle_manifest = json.loads((bundle / "bundle_manifest.json").read_text(encoding="utf-8"))
    assert bundle_manifest["version"] == "test-v1"
    assert bundle_manifest["config_id"] == publisher.CONFIG_ID
    assert len(bundle_manifest["files"]) == 4
    assert (bundle / "xsec20/ticker_history.parquet").is_file()


def test_build_bundle_creates_memory_bounded_research_extracts(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    runtime = root / "data_store/xsec20_runtime"
    runtime.mkdir(parents=True)
    (runtime / "manifest.json").write_text(json.dumps({
        "schema_version": 3,
        "model": publisher.MODEL,
        "config_id": publisher.CONFIG_ID,
        "generated_at": "2026-09-22T02:53:26+00:00",
        "data_cutoff": "2026-09-21T00:00:00",
        "gross_cap": publisher.settings.gross_cap, "universe_assets": 1,
    }), encoding="utf-8")
    pd.DataFrame({"timestamp": [pd.Timestamp("2026-09-21")], "symbol": ["BTCUSDT"], "price": [100.], "absolute_forecast": [10.], "target_weight": [.2], "held_weight": [.2]}).to_parquet(runtime / "ticker_history.parquet", index=False)
    pd.DataFrame({"timestamp": [pd.Timestamp("2026-09-21")], "net_return": [.01], "gross_exposure": [.2]}).to_parquet(runtime / "portfolio_daily.parquet", index=False)
    pd.DataFrame({"symbol": ["BTCUSDT"], "standalone_sr": [1.2]}).to_parquet(runtime / "standalone_sr.parquet", index=False)
    research = root / "data_store/crypto_momentum_research/complete_results"
    research.mkdir(parents=True)
    pd.DataFrame([{
        "family": "time_series", "model": "ts", "target_vol": .15,
        "gross_cap": 2, "ticker_risk_cap": .25, "rebalance": "daily",
        "taker_share": 1, "slippage_bps": 5, "validation_net_sharpe": 1.2,
        "holdout_2026_net_sharpe": .8, "validation_max_drawdown": -.1,
    }]).to_parquet(research / "tested_configurations.parquet", index=False)
    pd.DataFrame([{"timestamp": "2026-09-21", "symbol": "BTCUSDT", "income_usd": 1.0, "match_status": "matched"}]).to_parquet(research / "actual_funding_reconciliation.parquet", index=False)
    pd.DataFrame([{"model": "ts", "symbol": "BTCUSDT", "position_weight": .1, "reference_funding_rate": .0001, "next_settlement_expected_return": -.00001, "next_24h_expected_return": -.00003}]).to_csv(research / "expected_funding_snapshot.csv", index=False)
    pd.DataFrame([{"period": "ALL", "model": "ts", "paid": -.1, "received": .2, "net": .1}]).to_csv(research / "modeled_funding_summary.csv", index=False)

    bundle = build_bundle(root=root, output_root=tmp_path / "exports", version="test-v2")
    publisher.validate_bundle(bundle)
    complete = bundle / "research/complete"
    summary = json.loads((complete / "research_summary.json").read_text(encoding="utf-8"))
    assert summary["tested_configurations"] == 1
    assert len(pd.read_parquet(complete / "headline_risk_grid.parquet")) == 1
    assert len(pd.read_parquet(complete / "actual_funding_reconciliation_head.parquet")) == 1
    assert len(pd.read_csv(complete / "expected_funding_snapshot_head.csv")) == 1
    assert len(pd.read_csv(complete / "modeled_funding_all.csv")) == 1


@pytest.fixture
def bundle(tmp_path):
    root = tmp_path / "repo"
    runtime = root / "data_store/xsec20_runtime"
    runtime.mkdir(parents=True)
    (runtime / "manifest.json").write_text(json.dumps({
        "schema_version": 3, "model": publisher.MODEL, "config_id": publisher.CONFIG_ID,
        "generated_at": "2026-09-22T05:00:00+00:00", "data_cutoff": "2026-09-21T00:00:00",
        "gross_cap": publisher.settings.gross_cap, "universe_assets": 1,
    }), encoding="utf-8")
    pd.DataFrame({
        "timestamp": [pd.Timestamp("2026-09-21")], "symbol": ["BTCUSDT"],
        "price": [100.], "absolute_forecast": [10.], "target_weight": [.3], "held_weight": [.2],
    }).to_parquet(runtime / "ticker_history.parquet", index=False)
    pd.DataFrame({
        "timestamp": [pd.Timestamp("2026-09-21")], "net_return": [.01], "gross_exposure": [.2],
    }).to_parquet(runtime / "portfolio_daily.parquet", index=False)
    pd.DataFrame({"symbol": ["BTCUSDT"], "standalone_sr": [1.2]}).to_parquet(runtime / "standalone_sr.parquet", index=False)
    return build_bundle(root=root, version="candidate")


@pytest.mark.parametrize("relative", ["xsec20/extra.txt", "extra.txt", "research/complete/bundle_manifest.json"])
def test_validate_bundle_rejects_undeclared_file(bundle, relative):
    publisher.validate_bundle(bundle)
    extra = bundle / relative
    extra.parent.mkdir(parents=True, exist_ok=True)
    extra.write_text("undeclared", encoding="utf-8")
    with pytest.raises(ValueError, match="Undeclared bundle file") as exc:
        publisher.validate_bundle(bundle)
    assert relative in str(exc.value)


def test_validate_bundle_rejects_missing_declared_file(bundle):
    (bundle / "xsec20/ticker_history.parquet").unlink()
    with pytest.raises(ValueError, match="Missing bundle file: xsec20/ticker_history"):
        publisher.validate_bundle(bundle)


class Reply:
    def __init__(self, status=200, payload=None, content=b""):
        self.status_code = status
        self.payload = payload
        self.content = content
        self.headers = {"content-length": str(len(content))}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))

    def json(self):
        return self.payload

    def iter_content(self, size):
        for offset in range(0, len(self.content), size):
            yield self.content[offset:offset + size]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class Destination:
    def __init__(self, manifest, *, free=10**9, activate=True):
        self.manifest = manifest
        self.headers = {}
        self.files = {}
        self.free = free
        self.activate = activate
        self.health = {"version": "old", "status": "stale"}
        self.puts = []
        self.posts = 0
        self.lost_chunk = False
        self.conflict_chunk = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def head(self, url, **kwargs):
        return Reply(content=self.files[url]) if url in self.files else Reply(404)

    def get(self, url, **kwargs):
        if url.endswith("/health"):
            return Reply(404) if self.health is None else Reply(payload={"meta": self.health})
        if url.endswith("/status"):
            return Reply(payload={"free_bytes": self.free})
        return Reply(content=self.files[url]) if url in self.files else Reply(404)

    def put(self, url, params, data, **kwargs):
        offset = params["offset"]
        current = self.files.get(url, b"")
        assert offset == len(current)
        self.puts.append((url, offset, len(data)))
        self.files[url] = current + data
        if self.lost_chunk:
            self.lost_chunk = False
            raise requests.ConnectionError("response lost after commit")
        if self.conflict_chunk:
            self.conflict_chunk = False
            return Reply(409)
        return Reply(payload={"size": len(self.files[url])})

    def post(self, url, **kwargs):
        self.posts += 1
        if self.activate:
            self.health = {
                key: self.manifest[key] for key in ("version", "config_id", "data_cutoff", "bundle_manifest_sha256")
            } | {"status": "fresh"}
        return Reply(payload={"version": self.manifest["version"]})


def destination(bundle, monkeypatch, **kwargs):
    manifest = publisher.validate_bundle(bundle)
    manifest["bundle_manifest_sha256"] = publisher._sha256(bundle / "bundle_manifest.json")
    remote = Destination(manifest, **kwargs)
    monkeypatch.setattr(publisher.requests, "Session", lambda: remote)
    return remote


def remote_url(bundle, relative):
    return f"https://dashboard/api/storage/files/systematic/crypto/momentum/versions/{bundle.name}/{relative}"


def test_zero_disk_blocks_before_any_upload(bundle, monkeypatch):
    remote = destination(bundle, monkeypatch, free=0)
    with pytest.raises(RuntimeError, match="free_bytes=0"):
        publisher.publish_bundle(bundle, base_url="https://dashboard", token="test")
    assert remote.puts == []
    assert remote.posts == 0


@pytest.mark.parametrize("failure", ["lost_chunk", "conflict_chunk"])
def test_committed_chunk_response_recovery(bundle, monkeypatch, failure):
    remote = destination(bundle, monkeypatch)
    setattr(remote, failure, True)
    monkeypatch.setattr(publisher, "CHUNK_SIZE", 100)
    result = publisher.publish_bundle(bundle, base_url="https://dashboard", token="test")
    assert result["status"] == "fresh"
    assert result["version"] == bundle.name
    for path in bundle.rglob("*"):
        if path.is_file():
            assert remote.files[remote_url(bundle, path.relative_to(bundle).as_posix())] == path.read_bytes()


def test_same_size_corrupt_file_is_not_trusted(bundle, monkeypatch):
    remote = destination(bundle, monkeypatch)
    path = bundle / "bundle_manifest.json"
    remote.files[remote_url(bundle, path.name)] = b"x" * path.stat().st_size
    with pytest.raises(ValueError, match="Remote content differs"):
        publisher.publish_bundle(bundle, base_url="https://dashboard", token="test")
    assert remote.puts == []
    assert remote.posts == 0


def test_capacity_uses_missing_bytes_not_full_bundle(bundle, monkeypatch):
    remote = destination(bundle, monkeypatch)
    for path in bundle.rglob("*"):
        if path.is_file():
            remote.files[remote_url(bundle, path.relative_to(bundle).as_posix())] = path.read_bytes()
    path = bundle / "bundle_manifest.json"
    remote.files[remote_url(bundle, path.name)] = path.read_bytes()[:-7]
    remote.free = 17
    publisher.publish_bundle(bundle, base_url="https://dashboard", token="test", headroom_bytes=10)
    assert sum(size for _, _, size in remote.puts) == 7


def test_active_identical_bundle_needs_no_writes(bundle, monkeypatch):
    remote = destination(bundle, monkeypatch, free=0)
    remote.health = {key: remote.manifest[key] for key in ("version", "config_id", "data_cutoff", "bundle_manifest_sha256")} | {"status": "fresh"}
    for path in bundle.rglob("*"):
        if path.is_file():
            remote.files[remote_url(bundle, path.relative_to(bundle).as_posix())] = path.read_bytes()
    publisher.publish_bundle(bundle, base_url="https://dashboard", token="test")
    assert remote.puts == []
    assert remote.posts == 0


def test_successful_activation_response_with_wrong_consumer_fails(bundle, monkeypatch):
    remote = destination(bundle, monkeypatch, activate=False)
    with pytest.raises(RuntimeError, match="not confirmed"):
        publisher.publish_bundle(bundle, base_url="https://dashboard", token="test")
    assert remote.posts == 5


def test_retry_reuses_export_without_deleting_or_rebuilding(bundle):
    root = bundle.parents[2]
    before = {path.relative_to(bundle): path.read_bytes() for path in bundle.rglob("*") if path.is_file()}
    assert build_bundle(root=root, version=bundle.name) == bundle
    assert {path.relative_to(bundle): path.read_bytes() for path in bundle.rglob("*") if path.is_file()} == before


@pytest.mark.parametrize("change", [
    {"data_cutoff": "2026-09-20T00:00:00"},
    {"refresh_error": True},
    {"config_id": "wrong"},
])
def test_invalid_candidate_cannot_be_packaged(bundle, change):
    root = bundle.parents[2]
    path = root / "data_store/xsec20_runtime/manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(manifest | change), encoding="utf-8")
    with pytest.raises(ValueError):
        build_bundle(root=root, version="invalid")


def test_failed_export_copy_does_not_poison_same_process_retry(bundle, monkeypatch):
    root = bundle.parents[2]
    before = publisher._sha256(bundle / "bundle_manifest.json")
    with monkeypatch.context() as context:
        def fail_copy(*args):
            raise OSError("simulated copy failure")
        context.setattr(publisher, "_copy", fail_copy)
        with pytest.raises(OSError):
            build_bundle(root=root, version="retry")
    assert not (bundle.parent / "retry").exists()
    assert list(bundle.parent.glob(".retry.*.staging")) == []
    retried = build_bundle(root=root, version="retry")
    assert publisher.validate_bundle(retried)["version"] == "retry"
    assert publisher._sha256(bundle / "bundle_manifest.json") == before


@pytest.mark.parametrize("field", ["version", "config_id", "data_cutoff", "bundle_manifest_sha256", "status"])
def test_consumer_identity_must_match_every_field(bundle, monkeypatch, field):
    remote = destination(bundle, monkeypatch)
    activate = remote.post

    def mismatched_activation(*args, **kwargs):
        response = activate(*args, **kwargs)
        remote.health[field] = "wrong"
        return response

    remote.post = mismatched_activation
    with pytest.raises(RuntimeError, match="not confirmed"):
        publisher.publish_bundle(bundle, base_url="https://dashboard", token="test")
    assert remote.posts == 5


def test_first_publication_accepts_only_missing_initial_health(bundle, monkeypatch):
    remote = destination(bundle, monkeypatch)
    remote.health = None
    result = publisher.publish_bundle(bundle, base_url="https://dashboard", token="test")
    assert result["version"] == bundle.name
    assert result["bundle_manifest_sha256"] == publisher._sha256(bundle / "bundle_manifest.json")


def test_invalid_upload_response_cannot_skip_bytes(bundle, monkeypatch):
    remote = destination(bundle, monkeypatch)
    remote.put = lambda *args, **kwargs: Reply(payload={"size": 10**12})
    with pytest.raises(ValueError, match="forward progress"):
        publisher.publish_bundle(bundle, base_url="https://dashboard", token="test")
    assert remote.posts == 0

def test_same_cutoff_rebuild_invalidates_bundle(bundle):
    root = bundle.parents[2]
    assert publisher.find_current_bundle(root) == bundle
    manifest_path = root / "data_store/xsec20_runtime/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["generated_at"] = "2026-09-22T06:00:00+00:00"
    manifest_path.write_text(json.dumps(manifest))
    assert publisher.find_current_bundle(root) is None


@pytest.mark.parametrize("column,value", [("price", 0), ("price", float("nan")), ("absolute_forecast", float("inf"))])
def test_invalid_active_cutoff_rejected(bundle, column, value):
    runtime = bundle / "xsec20"
    path = runtime / "ticker_history.parquet"
    history = pd.read_parquet(path)
    history[column] = value
    history.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="finite"):
        publisher._validate_runtime(runtime)


def test_historical_constituents_do_not_expand_cutoff_universe(bundle):
    runtime = bundle / "xsec20"
    path = runtime / "ticker_history.parquet"
    ticker = pd.read_parquet(path)
    old = ticker.assign(timestamp=pd.Timestamp("2026-09-20"), symbol="OLDUSDT")
    pd.concat([old, ticker]).to_parquet(path, index=False)
    assert publisher._validate_runtime(runtime)["universe_assets"] == 1
    sr = runtime / "standalone_sr.parquet"
    pd.read_parquet(sr).assign(symbol="OLDUSDT").to_parquet(sr, index=False)
    with pytest.raises(ValueError, match="standalone symbols"):
        publisher._validate_runtime(runtime)
    pd.concat([ticker, ticker.assign(symbol="OLDUSDT", held_weight=0.)]).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="universe_assets"):
        publisher._validate_runtime(runtime)


def _read_extract(bundle, name):
    path = bundle / "xsec20" / name
    files = publisher.validate_bundle(bundle)["files"]
    assert {
        "path": f"xsec20/{name}", "size": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    } in files
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=pytest.fail)


def _diagnostics(runtime):
    ticker = pd.read_parquet(runtime / "ticker_history.parquet")
    panel = ticker[["timestamp", "symbol"]].copy()
    panel["active"] = True
    panel["annual_vol"] = .5
    panel["execution_return"] = .01
    panel["history_days"] = 200
    panel["fdm"] = 1.21
    panel["unbuffered_target"] = .32
    panel["drifted_prior_weight"] = .3
    panel["buffer_suppressed"] = True
    for h in publisher.HORIZONS:
        panel[f"fc_{h}"] = 5.
        panel[f"el_{h}"] = h not in (20, 320)
        panel[f"cost_sr_{h}"] = .2 if h == 20 else .05
    panel.attrs["generated_at"] = json.loads((runtime / "manifest.json").read_text())["generated_at"]
    return panel.set_index(["timestamp", "symbol"])


def test_horizon_extract_windows_gates_and_buffer(bundle):
    root = bundle.parents[2]
    runtime = root / "data_store/xsec20_runtime"
    ticker = pd.read_parquet(runtime / "ticker_history.parquet")
    past = ticker.assign(timestamp=pd.Timestamp("2025-09-19"), target_weight=.2)
    old = past.assign(symbol="OLDUSDT", target_weight=-.1, held_weight=0.)
    second = ticker.assign(timestamp=pd.Timestamp("2025-09-20"), target_weight=.4)
    pd.concat([past, old, second, ticker]).to_parquet(runtime / "ticker_history.parquet", index=False)
    pd.DataFrame({
        "timestamp": pd.to_datetime(["2025-09-19", "2025-09-20", "2026-09-21"]),
        "net_return": [.01, .01, .01], "gross_exposure": [.2, .2, .2],
    }).to_parquet(runtime / "portfolio_daily.parquet", index=False)
    panel = _diagnostics(runtime)
    panel["active"] = [True, False, True, True]
    panel["unbuffered_target"] = [.2, -.15, .31, .32]
    panel["drifted_prior_weight"] = [.1, -.1, .3, .3]
    panel["buffer_suppressed"] = [False, True, False, True]
    panel["execution_return"] = [.01, 0., -.01, .02]
    panel.iloc[::-1].to_parquet(runtime / "horizon_diagnostics.parquet")
    built = build_bundle(root=root)
    diagnostics = built / "xsec20/horizon_diagnostics.parquet"
    assert diagnostics.read_bytes() == (runtime / diagnostics.name).read_bytes()
    data = _read_extract(built, "horizon_summary.json")
    assert data["schema_version"] == 1
    assert data["generated_at"] == panel.attrs["generated_at"]
    assert data["data_cutoff"] == "2026-09-21T00:00:00"
    assert data["horizons"] == [20, 40, 80, 160, 320]
    assert data["buffer_daily"] == [
        dict(timestamp="2025-09-19", unbuffered_turnover=.15, buffered_turnover=.1,
             turnover_saved=.05, suppressed_count=1, suppressed_notional_frac=.05, active_count=1),
        dict(timestamp="2025-09-20", unbuffered_turnover=.01, buffered_turnover=.1,
             turnover_saved=0., suppressed_count=0, suppressed_notional_frac=0., active_count=1),
        dict(timestamp="2026-09-21", unbuffered_turnover=.02, buffered_turnover=0.,
             turnover_saved=.02, suppressed_count=1, suppressed_notional_frac=.02, active_count=1),
    ]
    assert data["eligibility"] == {
        "universe_size": 1, "avg_fdm": 1.21,
        "counts": {"20": 0, "40": 1, "80": 1, "160": 1, "320": 0},
        "cost_gated_counts": {"20": 1, "40": 0, "80": 0, "160": 0, "320": 0},
        "history_gated_counts": {"20": 0, "40": 0, "80": 0, "160": 0, "320": 1},
    }
    for window, observations in (("365d", 1), ("all", 2)):
        report = data["performance"][window]
        assert set(report) == {"horizons", "correlation_matrix"}
        assert [row["horizon"] for row in report["horizons"]] == data["horizons"]
        assert report["horizons"][0]["standalone_sharpe"] is None
        assert report["horizons"][1]["observations"] == observations
        assert set(report["horizons"][1]) == {
            "horizon", "observations", "standalone_sharpe", "cagr", "max_drawdown",
            "annual_turnover", "cost_drag_ann", "avg_holding_days", "marginal_sharpe_delta",
        }
        assert report["correlation_matrix"]["40"]["80"] == (1.0 if observations == 2 else None)
    assert publisher.find_current_bundle(root) == built
    content = diagnostics.read_bytes()
    diagnostics.write_bytes(b"x" + content[1:])
    with pytest.raises(ValueError, match="Immutable bundle content changed"):
        publisher.validate_bundle(built)


@pytest.mark.parametrize("with_sidecar", [False, True])
def test_older_bundle_gets_new_immutable_version_for_diagnostics(bundle, with_sidecar):
    root = bundle.parents[2]
    runtime = root / "data_store/xsec20_runtime"
    previous = build_bundle(root=root)
    assert len(publisher.validate_bundle(previous)["files"]) == 4
    _diagnostics(runtime).to_parquet(runtime / "horizon_diagnostics.parquet")
    if with_sidecar:
        path = previous / "xsec20/horizon_diagnostics.parquet"
        path.write_bytes((runtime / path.name).read_bytes())
        with pytest.raises(ValueError, match="Undeclared bundle files.*xsec20/horizon_diagnostics"):
            publisher.validate_bundle(previous)
        manifest = previous / "bundle_manifest.json"
        old = json.loads(manifest.read_text())
        old["files"].append({"path": f"xsec20/{path.name}", "size": path.stat().st_size,
                             "sha256": publisher._sha256(path)})
        manifest.write_text(json.dumps(old))
    publisher.validate_bundle(previous)
    assert publisher.find_current_bundle(root) is None
    current = build_bundle(root=root)
    assert current != previous
    assert not (previous / "xsec20/horizon_summary.json").exists()
    assert (current / "xsec20/horizon_summary.json").is_file()
    assert publisher.find_current_bundle(root) == build_bundle(root=root) == current


@pytest.mark.parametrize("location", ["default", "relative", "absolute"])
def test_readonly_execution_summary_and_reuse(bundle, monkeypatch, location):
    root = bundle.parents[2]
    relative = Path("data_store/execution_telemetry.sqlite")
    configured = publisher.ROOT / relative
    if location != "default":
        relative = Path("custom/fills.sqlite")
        configured = relative if location == "relative" else root / relative
    monkeypatch.setattr(publisher, "settings", replace(publisher.settings, telemetry_db_path=configured))
    path = root / relative
    assert publisher.find_current_bundle(root) == bundle
    assert not path.exists()
    store = ExecutionTelemetryStore(path)
    previous = build_bundle(root=root)
    assert not (previous / "xsec20/execution_summary.json").exists()
    fill = dict(
        strategy_id="A", symbol="BTCUSDT", side=1, target_qty=1, filled_qty=1,
        signal_close_ts="2026-09-20T23:59:59Z", signal_close_price=100.,
        midnight_open_ts="2026-09-21T00:00:00Z", midnight_open_price=100.,
        submit_ts="2026-09-21T01:00:01Z", submit_mid_price=102.,
        fill_ts="2026-09-21T01:00:02Z", vwap_fill_price=103., fee_bps=4.,
    )
    store.log_execution(**fill, adv_tier="2", benchmark_open_ts="2026-09-21T01:00:00Z",
                        benchmark_open_price=101.)
    store.log_execution(**fill, adv_tier="5")  # Synthetic midnight fallback.
    before = path.read_bytes()
    def no_migration(*args):
        pytest.fail("publisher must open the database read-only")
    monkeypatch.setattr(ExecutionTelemetryStore, "init_schema", no_migration)
    assert publisher.find_current_bundle(root) is None
    built = build_bundle(root=root)
    data = _read_extract(built, "execution_summary.json")
    assert data["schema_version"] == 1 and pd.Timestamp(data["generated_at"]).tz is not None
    assert (data["total_fills"], data["measured_0100_fills"], data["modeled_slippage_bps"]) == (2, 1, 5.)
    measured = data["overall"]["benchmark"]
    assert measured["count"] == 1
    assert measured["overnight_drift_bps"] == dict(mean=100., median=100., p95=100.)
    assert measured["submit_drift_bps"]["mean"] == pytest.approx(10000 / 101)
    assert measured["benchmark_shortfall_bps"]["mean"] == pytest.approx(20000 / 101)
    legacy = data["overall"]["legacy"]
    assert legacy["count"] == 2
    assert legacy["latency_drift_bps"]["median"] == 200.
    assert legacy["execution_shortfall_bps"]["mean"] == pytest.approx(10000 / 102)
    assert legacy["total_slippage_bps"]["p95"] == 300.
    assert legacy["fee_bps"]["mean"] == 4.
    assert data["by_adv_tier"]["2"]["benchmark"] == measured
    fallback = data["by_adv_tier"]["5"]
    assert fallback["legacy"]["count"] == 1 and fallback["benchmark"]["count"] == 0
    assert fallback["benchmark"]["overnight_drift_bps"] == dict(mean=None, median=None, p95=None)
    assert publisher.find_current_bundle(root) == built
    assert path.read_bytes() == before
    store.log_execution(**fill, adv_tier="2")
    assert publisher.find_current_bundle(root) is None
    assert _read_extract(build_bundle(root=root), "execution_summary.json")["total_fills"] == 3
