from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import refresh_and_publish_dashboard as runner


def arguments(tmp_path):
    return argparse.Namespace(
        base_url="https://dashboard", env_file=tmp_path / ".env",
        model_universe_only=False, skip_funding=False, refresh_universe=False,
        refresh_timeout=120, publish_timeout=30, publish_attempts=3, retry_delay=0,
    )


def test_process_lock_excludes_another_writer_and_releases(tmp_path):
    lock = tmp_path / "producer.lock"
    command = [sys.executable, "-c", (
        "from pathlib import Path; "
        "from momo_bot.process_lock import producer_lock; "
        f"ctx=producer_lock(Path({str(lock)!r})); ctx.__enter__()"
    )]
    root = Path(runner.__file__).resolve().parents[1]
    with runner.producer_lock(lock):
        blocked = subprocess.run(command, cwd=root, capture_output=True, timeout=30)
    assert blocked.returncode != 0
    assert "process lock" in blocked.stderr.decode()
    admitted = subprocess.run(command, cwd=root, capture_output=True, timeout=30)
    assert admitted.returncode == 0


def test_publish_retry_reuses_bundle_and_never_refreshes(tmp_path, monkeypatch):
    bundle = tmp_path / "exports/today"
    (bundle / "xsec20").mkdir(parents=True)
    (bundle / "xsec20/manifest.json").write_text("{}", encoding="utf-8")
    (bundle / "bundle_manifest.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "find_current_bundle", lambda root: bundle)
    monkeypatch.setattr(runner, "validate_bundle", lambda path: {
        "version": "today", "config_id": "pinned", "data_cutoff": "2026-11-21",
    })
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(runner, "run_process", run)
    assert runner.run_once(arguments(tmp_path)) == 0
    assert len(calls) == 2
    assert calls[0][0] == calls[1][0]
    assert "--bundle" in calls[0][0]
    assert all("refresh_xsec20_snapshot.py" not in " ".join(command) for command, _ in calls)
    assert all(kwargs["timeout"] == 30 for _, kwargs in calls)
    state = json.loads((tmp_path / "data_store/dashboard_publish_state.json").read_text())
    assert state["stage"] == "confirmed"


def test_refresh_failure_never_invokes_publisher(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "find_current_bundle", lambda root: None)
    monkeypatch.setattr(runner, "_validate_runtime", lambda path: (_ for _ in ()).throw(ValueError("stale")))
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(runner, "run_process", run)
    with pytest.raises(subprocess.CalledProcessError):
        runner.run_once(arguments(tmp_path))
    assert len(calls) == 1
    assert "refresh_xsec20_snapshot.py" in calls[0][0][1]
    assert calls[0][1]["timeout"] == 120
    state = json.loads((tmp_path / "data_store/dashboard_publish_state.json").read_text())
    assert state["stage"] == "failed"


def test_timeout_kills_descendant_before_another_producer_can_write(tmp_path, monkeypatch):
    import time
    ready = tmp_path / "child-ready"
    late_write = tmp_path / "orphan-write"
    child_code = (
        "import time; from pathlib import Path; "
        f"Path({str(ready)!r}).write_text('ready'); "
        "time.sleep(3); "
        f"Path({str(late_write)!r}).write_text('orphan')"
    )
    parent_code = (
        "import subprocess, sys, time; "
        f"subprocess.Popen([sys.executable, '-c', {child_code!r}]); "
        "time.sleep(30)"
    )
    # Start the real timeout only once the grandchild is alive. Leave taskkill
    # and the cleanup waits untouched.
    wait = subprocess.Popen.wait

    def wait_after_startup(process, timeout=None):
        if process.args[-1] == parent_code and timeout is not None:
            deadline = time.monotonic() + 30
            while not ready.exists() and time.monotonic() < deadline and process.poll() is None:
                time.sleep(.02)
        return wait(process, timeout=timeout)

    monkeypatch.setattr(subprocess.Popen, "wait", wait_after_startup)
    with pytest.raises(subprocess.TimeoutExpired):
        runner.run_process([sys.executable, "-c", parent_code], cwd=tmp_path, timeout=.25)
    assert ready.exists()
    time.sleep(3.2)
    assert not late_write.exists()
