from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from momo_bot.process_lock import producer_lock


# Keep lock-only subprocesses independent of pandas and Arrow.
def find_current_bundle(root):
    from scripts.publish_dashboard_snapshot import find_current_bundle as find
    return find(root)


def _validate_runtime(runtime):
    from scripts.publish_dashboard_snapshot import _validate_runtime as validate
    return validate(runtime)


def build_bundle(*, root):
    from scripts.publish_dashboard_snapshot import build_bundle as build
    return build(root=root)


def validate_bundle(bundle):
    from scripts.publish_dashboard_snapshot import validate_bundle as validate
    return validate(bundle)


def _record_state(path: Path, **state: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps({"updated_at": datetime.now(timezone.utc).isoformat(), **state}, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def run_process(command: list[str], *, cwd: Path, timeout: int) -> None:
    with subprocess.Popen(
        command, cwd=cwd, start_new_session=os.name != "nt",
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
    ) as child:
        try:
            returncode = child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/PID", str(child.pid), "/T", "/F"],
                    check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            else:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            if child.poll() is None:
                child.kill()
            child.wait()
            raise
        if returncode:
            raise subprocess.CalledProcessError(returncode, command)


def _open_refresh_due(manifest: dict) -> bool:
    if not manifest.get("incomplete_final_open"):
        return False
    cutoff = datetime.fromisoformat(manifest["data_cutoff"]).replace(tzinfo=timezone.utc)
    hour = int(manifest.get("execution_basis", "0100utc")[:2])
    return datetime.now(timezone.utc) >= cutoff + timedelta(days=1, hours=hour, minutes=5)


def run_once(args: argparse.Namespace) -> int:
    from scripts.publish_dashboard_snapshot import _sha256
    state_path = ROOT / "data_store/dashboard_publish_state.json"
    with producer_lock(ROOT / "data_store/dashboard_publish.lock"):
        bundle = None
        identity: dict[str, object] = {}
        try:
            if not args.refresh_universe:
                bundle = find_current_bundle(ROOT)
                if bundle and _open_refresh_due(json.loads(
                        (bundle / "xsec20/manifest.json").read_text(encoding="utf-8"))):
                    bundle = None
                if bundle is None:
                    try:
                        current = _validate_runtime(ROOT / "data_store/xsec20_runtime")
                    except (ValueError, OSError, KeyError):
                        pass
                    else:
                        if not _open_refresh_due(current):
                            bundle = build_bundle(root=ROOT)
            if bundle is None:
                _record_state(state_path, stage="refreshing")
                refresh_command = [sys.executable, str(ROOT / "scripts/refresh_xsec20_snapshot.py")]
                for flag in ("model_universe_only", "skip_funding", "refresh_universe"):
                    if getattr(args, flag):
                        refresh_command.append(f"--{flag.replace('_', '-')}")
                run_process(refresh_command, cwd=ROOT, timeout=args.refresh_timeout)
                bundle = build_bundle(root=ROOT)
            manifest = validate_bundle(bundle)
            runtime_manifest = json.loads((bundle / "xsec20/manifest.json").read_text(encoding="utf-8"))
            universe_as_of = runtime_manifest.get("universe_as_of")
            if universe_as_of and str(universe_as_of)[:7] < datetime.now(timezone.utc).strftime("%Y-%m"):
                print(
                    f"Monthly universe maintenance is overdue (universe_as_of={universe_as_of}); "
                    "daily publication retains the pinned universe. Run --refresh-universe separately.",
                    file=sys.stderr, flush=True,
                )
            identity = {
                "bundle": str(bundle),
                "version": manifest["version"],
                "config_id": manifest["config_id"],
                "data_cutoff": manifest["data_cutoff"],
                "bundle_manifest_sha256": _sha256(bundle / "bundle_manifest.json"),
            }
            _record_state(state_path, stage="bundle_ready", **identity)
            publish_command = [
                sys.executable,
                str(ROOT / "scripts/publish_dashboard_snapshot.py"),
                "--publish",
                "--bundle",
                str(bundle),
                "--base-url",
                args.base_url,
                "--env-file",
                str(args.env_file.resolve()),
            ]
            for attempt in range(1, args.publish_attempts + 1):
                _record_state(state_path, stage="publishing", attempt=attempt, **identity)
                try:
                    run_process(publish_command, cwd=ROOT, timeout=args.publish_timeout)
                    break
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                    _record_state(state_path, stage="publish_failed", attempt=attempt, error=str(exc), **identity)
                    if attempt == args.publish_attempts:
                        raise
                    time.sleep(args.retry_delay)
            _record_state(state_path, stage="confirmed", **identity)
        except Exception as exc:
            _record_state(state_path, stage="failed", error=str(exc), **identity)
            raise
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Refresh XSec20 only when needed, then publish and confirm the online immutable bundle."
    )
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--model-universe-only", action="store_true")
    parser.add_argument("--skip-funding", action="store_true")
    parser.add_argument("--refresh-universe", action="store_true")
    parser.add_argument("--refresh-timeout", type=int, default=14400)
    parser.add_argument("--publish-timeout", type=int, default=1800)
    parser.add_argument("--publish-attempts", type=int, default=3)
    parser.add_argument("--retry-delay", type=int, default=60)
    parser.add_argument("--watch", action="store_true", help="Retry/catch up every interval until stopped.")
    parser.add_argument("--interval-seconds", type=int, default=3600)
    args = parser.parse_args()
    if min(args.refresh_timeout, args.publish_timeout, args.publish_attempts, args.interval_seconds) <= 0 or args.retry_delay < 0:
        parser.error("Timeouts, attempts and interval must be positive; retry delay cannot be negative")
    if args.watch and args.refresh_universe:
        parser.error("Monthly --refresh-universe is a one-shot operation; do not combine with --watch")
    while True:
        try:
            run_once(args)
        except Exception as exc:
            if not args.watch:
                raise
            print(json.dumps({"status": "failed", "error": str(exc)}), file=sys.stderr, flush=True)
        if not args.watch:
            return 0
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
