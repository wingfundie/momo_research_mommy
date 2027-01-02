"""Strategy A daily production, shared by the Telegram scheduler and /refresh."""
from __future__ import annotations

import asyncio
import logging
import sys
from datetime import datetime, timedelta, timezone
from functools import lru_cache

from momo_bot.config import Settings, settings
from momo_bot.process_lock import producer_lock
from momo_bot.xsec20 import XSecSnapshot, get_xsec20_service


logger = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _utc(value: datetime) -> datetime:
    return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)


def next_scheduled_run(times_utc: tuple[str, ...], now_utc: datetime) -> datetime:
    """Return the first configured minute strictly after now, including tomorrow."""
    now = _utc(now_utc)
    candidates = []
    for value in times_utc:
        hour, minute = map(int, value.split(":"))
        slot = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        candidates.append(slot if slot > now else slot + timedelta(days=1))
    return min(candidates)


def needs_refresh(snapshot: XSecSnapshot | None, now_utc: datetime) -> bool:
    if snapshot is None:
        return True
    try:
        manifest = snapshot.manifest
        if manifest.get("refresh_error") or get_xsec20_service().is_stale(snapshot, now_utc=now_utc):
            return True
        cutoff = _utc(snapshot.data_cutoff)
        if cutoff != cutoff:  # pandas NaT
            return True
        hour = int(manifest.get("execution_basis", settings.execution_basis)[:2])
        return bool(manifest.get("incomplete_final_open")) and (
            _utc(now_utc) >= cutoff + timedelta(days=1, hours=hour, minutes=5)
        )
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return True


class StrategyARefreshManager:
    def __init__(self, config: Settings = settings):
        self.config = config
        self._scheduler: asyncio.Task | None = None
        self._job: asyncio.Task | None = None
        self.last_run_utc = self.last_success_utc = None
        self.last_trigger = self.last_error = self.last_publish_error = None
        self.last_cutoff = self.last_settled = None

    @property
    def running(self) -> bool:
        return self._job is not None and not self._job.done()

    def status(self) -> dict:
        times = self.config.auto_refresh_times_utc
        enabled = self.config.auto_refresh_enabled
        return dict(
            enabled=enabled, running=self.running, schedule_utc=times,
            next_run_utc=next_scheduled_run(times, _now()) if enabled else None,
            last_run_utc=self.last_run_utc, last_success_utc=self.last_success_utc,
            last_trigger=self.last_trigger, last_error=self.last_error,
            last_cutoff=self.last_cutoff, last_settled=self.last_settled,
            last_publish_error=self.last_publish_error,
        )

    def start(self) -> None:
        if self.config.auto_refresh_enabled and (self._scheduler is None or self._scheduler.done()):
            self._scheduler = asyncio.create_task(self._schedule(), name="strategy-a-schedule")

    async def stop(self) -> None:
        tasks = [task for task in (self._scheduler, self._job) if task and not task.done()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._scheduler = self._job = None

    async def _catch_up(self, trigger: str) -> None:
        try:
            # Read only. get_snapshot() can rebuild missing files before market inputs arrive.
            snapshot = await asyncio.to_thread(get_xsec20_service()._load_cached)
        except Exception:
            logger.warning("Strategy A cache unreadable, requesting a refresh", exc_info=True)
            snapshot = None
        if needs_refresh(snapshot, _now()):
            self.request_refresh(trigger)

    async def _schedule(self) -> None:
        times = self.config.auto_refresh_times_utc
        due = next_scheduled_run(times, _now())
        if self.config.auto_refresh_on_startup:
            await self._catch_up("startup")
        while True:
            remaining = (due - _now()).total_seconds()
            if remaining > 0:
                # Recheck the wall clock after suspend or a clock correction.
                await asyncio.sleep(min(remaining, 60))
                continue
            due = next_scheduled_run(times, _now())
            if self.running:
                # A job spanning midnight or settlement might have used the prior inputs.
                await asyncio.shield(self._job)
                await self._catch_up("scheduled")
            else:
                self.request_refresh("scheduled")

    def request_refresh(self, trigger: str = "manual") -> asyncio.Task | None:
        """Reserve the single flight before yielding, including during retry delays."""
        if self.running:
            return None
        self.last_trigger = trigger
        self.last_run_utc = _now()
        self._job = asyncio.create_task(self._run(trigger), name=f"strategy-a-{trigger}")
        return self._job

    async def trigger_refresh(self, trigger: str = "manual") -> dict:
        job = self.request_refresh(trigger)
        if job is None:
            return {"status": "already_running"}
        return await job

    async def _run(self, trigger: str) -> dict:
        retries = self.config.auto_refresh_max_retries if trigger in {"scheduled", "startup"} else 0
        for attempt in range(retries + 1):
            try:
                # Same producer lock as refresh_and_publish_dashboard.py. This also protects
                # the shared .staging inputs before XSec20Service takes .snapshot.lock.
                with producer_lock(self.config.base_dir / "data_store/dashboard_publish.lock"):
                    await self._script("refresh_xsec20_snapshot.py")
                    snapshot = await asyncio.to_thread(get_xsec20_service().get_snapshot)
                    if snapshot.manifest.get("refresh_error"):
                        raise RuntimeError("Cached fallback")
                    self.last_cutoff = snapshot.data_cutoff.date()
                    self.last_settled = not snapshot.manifest.get("incomplete_final_open")
                    self.last_success_utc = _now()
                    self.last_error = None
                    logger.info("Strategy A %s refreshed through %s, settled=%s",
                                trigger, self.last_cutoff, self.last_settled)
                    if self.config.auto_refresh_publish_dashboard:
                        await self._publish()
                    return dict(status="success", cutoff=self.last_cutoff, settled=self.last_settled,
                                execution_basis=snapshot.manifest.get("execution_basis", self.config.execution_basis))
            except Exception as exc:
                self.last_error = str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__
                logger.warning("Strategy A %s attempt %d/%d failed: %s", trigger, attempt + 1,
                               retries + 1, self.last_error)
                if attempt == retries:
                    return dict(status="failed", error=self.last_error)
                await asyncio.sleep(self.config.auto_refresh_retry_delay_seconds)

    async def _publish(self) -> None:
        try:
            env = self.config.dashboard_env_file
            if not env or not env.is_file() or not self.config.dashboard_base_url:
                raise RuntimeError("Dashboard URL or env file missing")
            await self._script("publish_dashboard_snapshot.py", "--publish",
                               "--base-url", self.config.dashboard_base_url, "--env-file", str(env.resolve()))
            self.last_publish_error = None
        except Exception as exc:
            self.last_publish_error = str(exc) or type(exc).__name__
            logger.warning("Strategy A updated locally. Dashboard publish failed: %s", self.last_publish_error)

    async def _script(self, name: str, *args: str) -> None:
        root = self.config.base_dir
        process = await asyncio.create_subprocess_exec(
            sys.executable, str(root / "scripts" / name), *args, cwd=str(root),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        # Keep both pipes draining through termination, even if the owner is cancelled.
        output = asyncio.create_task(process.communicate())
        try:
            _, stderr = await asyncio.wait_for(asyncio.shield(output), self.config.auto_refresh_timeout_seconds)
        except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
            if process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
            await output
            if isinstance(exc, asyncio.CancelledError):
                raise
            raise RuntimeError("Timed out") from exc
        if process.returncode:
            tail = " ".join(stderr.decode(errors="replace").split())[-800:]
            logger.warning("%s exited %s: %s", name, process.returncode, tail)
            # Keep tracebacks, URLs and potentially sensitive parameters out of Telegram.
            raise RuntimeError(f"Exit code {process.returncode}")


@lru_cache(maxsize=1)
def get_refresh_manager() -> StrategyARefreshManager:
    return StrategyARefreshManager()
