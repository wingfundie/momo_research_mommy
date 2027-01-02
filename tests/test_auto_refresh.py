"""Exercise scheduling and Telegram delivery without touching the live runtime."""
import asyncio
import html
import re
import sys
import threading
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pandas as pd
import pytest
from telegram.error import TelegramError

import mom_break_bot as bot
from momo_bot import auto_refresh as ar, telegram_ui as ui, xsec_telegram as tg
from momo_bot.config import load_settings, parse_refresh_times, settings
from momo_bot.process_lock import producer_lock
from momo_bot.xsec20 import XSec20Service


DAY = datetime(2027, 1, 2, tzinfo=timezone.utc)


def snapshot(day="2027-01-01", pending=False):
    return SimpleNamespace(data_cutoff=pd.Timestamp(day), latest=[],
                           manifest=dict(incomplete_final_open=pending, execution_basis="0100utc",
                                         exec_0100utc_coverage={"exact_fraction": .99}))


def test_schedule_config(monkeypatch, tmp_path):
    for key in ("ENABLED", "TIMES_UTC", "ON_STARTUP", "TIMEOUT_SECONDS", "RETRY_DELAY_SECONDS",
                "MAX_RETRIES", "PUBLISH_DASHBOARD"):
        monkeypatch.delenv("MOMO_AUTO_REFRESH_" + key, raising=False)
    cfg = load_settings()
    assert cfg.auto_refresh_enabled and cfg.auto_refresh_on_startup and not cfg.auto_refresh_publish_dashboard
    assert cfg.auto_refresh_times_utc == parse_refresh_times("00:03,01:06") == ("00:03", "01:06")
    assert (cfg.auto_refresh_timeout_seconds, cfg.auto_refresh_retry_delay_seconds,
            cfg.auto_refresh_max_retries) == (1800, 300, 2)
    monkeypatch.setenv("MOMO_AUTO_REFRESH_TIMES_UTC", "01:06, 00:03,01:06")
    monkeypatch.setenv("MOMO_AUTO_REFRESH_ENABLED", "false")
    monkeypatch.setenv("MOMO_DASHBOARD_ENV_FILE", str(tmp_path / "private.env"))
    custom = load_settings()
    assert not custom.auto_refresh_enabled and custom.auto_refresh_times_utc == cfg.auto_refresh_times_utc
    assert custom.dashboard_env_file == tmp_path / "private.env"
    for bad in ("", "1:06", "24:00", "00:60", "01:00,", "noon", "00:03:00"):
        with pytest.raises(ValueError, match="HH:MM"):
            parse_refresh_times(bad)
    for key, bad in (("TIMEOUT_SECONDS", "0"), ("RETRY_DELAY_SECONDS", "-1"), ("MAX_RETRIES", "two")):
        with monkeypatch.context() as patch:
            patch.setenv("MOMO_AUTO_REFRESH_" + key, bad)
            with pytest.raises(ValueError, match=key):
                load_settings()


def test_every_minute_and_midnight():
    for minute in range(1440):
        now = DAY + timedelta(minutes=minute)
        expected = 3 if minute < 3 else 66 if minute < 66 else 1443
        assert ar.next_scheduled_run(("00:03", "01:06"), now) == DAY + timedelta(minutes=expected)
    assert ar.next_scheduled_run(("00:03",), DAY - timedelta(microseconds=1)) == DAY + timedelta(minutes=3)


def test_catch_up_uses_cutoff_and_execution_basis():
    assert ar.needs_refresh(None, DAY)
    assert ar.needs_refresh(object(), DAY)
    assert ar.needs_refresh(snapshot("2026-12-31"), DAY)
    assert not ar.needs_refresh(snapshot(), DAY + timedelta(hours=16))
    pending = snapshot(pending=True)
    assert not ar.needs_refresh(pending, DAY + timedelta(minutes=65, microseconds=-1))
    assert ar.needs_refresh(pending, DAY + timedelta(minutes=65))
    pending.manifest["execution_basis"] = "0000utc"
    assert ar.needs_refresh(pending, DAY + timedelta(minutes=5))


@pytest.fixture
def manager(monkeypatch, tmp_path):
    config = replace(settings, base_dir=tmp_path, auto_refresh_enabled=True, auto_refresh_on_startup=True,
                     auto_refresh_times_utc=("00:03", "01:06"), auto_refresh_retry_delay_seconds=0,
                     auto_refresh_max_retries=2, auto_refresh_publish_dashboard=False)
    service = XSec20Service(root=tmp_path)
    service.get_snapshot = Mock(return_value=snapshot())
    monkeypatch.setattr(ar, "get_xsec20_service", lambda: service)
    monkeypatch.setattr(ar, "_now", lambda: DAY)
    instance = ar.StrategyARefreshManager(config)
    monkeypatch.setattr(tg, "get_refresh_manager", lambda: instance)
    monkeypatch.setattr(bot, "get_refresh_manager", lambda: instance)
    return instance


def process(code=0):
    return SimpleNamespace(returncode=code, communicate=AsyncMock(return_value=(b"", b"Binance timeout")))


def test_single_flight_cache_warm_and_recovery(manager, monkeypatch):
    spawn = AsyncMock(return_value=process())
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    manager.last_error = "previous failure"
    owner = threading.get_ident()
    worker_threads = []

    def warm():
        worker_threads.append(threading.get_ident())
        return snapshot()

    ar.get_xsec20_service().get_snapshot.side_effect = warm

    async def check():
        first, second = await asyncio.gather(manager.trigger_refresh("startup"), manager.trigger_refresh())
        assert first["status"] == "success" and second["status"] == "already_running"

    asyncio.run(check())
    root = manager.config.base_dir
    spawn.assert_awaited_once_with(sys.executable, str(root / "scripts/refresh_xsec20_snapshot.py"),
                                   cwd=str(root), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    assert len(worker_threads) == 1 and worker_threads[0] != owner
    status = manager.status()
    assert not status["running"] and status["last_error"] is None
    assert status["last_success_utc"] == DAY and status["last_settled"]
    assert str(status["last_cutoff"]) == "2027-01-01"


def test_failed_retries_recover_and_manual_is_one_shot(manager, monkeypatch, caplog):
    spawn = AsyncMock(side_effect=[process(1) for _ in range(4)] + [process()])
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)

    async def check():
        assert (await manager.trigger_refresh("scheduled"))["status"] == "failed"
        assert spawn.await_count == 3 and manager.last_error == "Exit code 1"
        assert (await manager.trigger_refresh())["status"] == "failed"
        assert spawn.await_count == 4
        assert (await manager.trigger_refresh("startup"))["status"] == "success"
        assert manager.last_error is None

    asyncio.run(check())
    assert "Binance timeout" in caplog.text


def test_dashboard_lock_contention_releases_before_retry(manager, monkeypatch):
    script = AsyncMock()
    monkeypatch.setattr(manager, "_script", script)
    lock = manager.config.base_dir / "data_store/dashboard_publish.lock"

    async def check():
        with producer_lock(lock):
            job = manager.request_refresh("scheduled")
            await asyncio.sleep(0)
            assert "lock" in manager.last_error
            script.assert_not_awaited()
        assert (await job)["status"] == "success"
        script.assert_awaited_once()

    asyncio.run(check())


def test_optional_publish_failure_is_separate(manager, monkeypatch):
    env = manager.config.base_dir / "private.env"
    env.touch()
    manager.config = replace(manager.config, auto_refresh_publish_dashboard=True, dashboard_env_file=env)
    spawn = AsyncMock(side_effect=[process(), process(2)])
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    assert asyncio.run(manager.trigger_refresh("scheduled"))["status"] == "success"
    assert spawn.await_count == 2 and manager.last_error is None and manager.last_publish_error == "Exit code 2"
    assert spawn.await_args.args[2:] == ("--publish", "--base-url", manager.config.dashboard_base_url,
                                         "--env-file", str(env))


@pytest.mark.parametrize("cancel", [False, True])
def test_timeout_and_shutdown_reap_child(manager, monkeypatch, cancel):
    async def check():
        started = asyncio.Event()
        killed = asyncio.Event()

        async def communicate():
            started.set()
            await killed.wait()
            return b"", b""

        child = SimpleNamespace(returncode=None, kill=Mock(side_effect=killed.set), communicate=communicate)
        monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=child))
        manager.config = replace(manager.config, auto_refresh_timeout_seconds=10 if cancel else .01)
        task = manager.request_refresh()
        await asyncio.wait_for(started.wait(), 2)
        if cancel:
            await manager.stop()
            assert task.cancelled()
        else:
            assert (await task)["error"] == "Timed out"
        child.kill.assert_called_once()
        assert not manager.running
        with producer_lock(manager.config.base_dir / "data_store/dashboard_publish.lock"):
            pass

    asyncio.run(check())


def test_lifecycle_without_websockets_and_unreadable_startup(manager, monkeypatch):
    monkeypatch.setattr(bot, "settings", replace(manager.config, market_data_mode="off"))
    ar.get_xsec20_service()._load_cached = Mock(side_effect=ValueError("damaged cache"))
    app = SimpleNamespace(bot_data={}, bot=SimpleNamespace(set_my_commands=AsyncMock()))

    async def check():
        called = asyncio.Event()
        monkeypatch.setattr(manager, "_script", AsyncMock(side_effect=lambda *_: called.set()))
        await bot._start_market_data_streams(app)
        manager.start()
        await asyncio.wait_for(called.wait(), 3)
        assert manager.last_trigger == "startup"
        assert "refresh" in {cmd.command for cmd in app.bot.set_my_commands.await_args.args[0]}
        await bot._stop_market_data_streams(app)
        assert not manager.running and manager._scheduler is None
        manager._script.assert_awaited_once()

    asyncio.run(check())


@pytest.fixture(params=["rich", "fallback"])
def chat(request, monkeypatch):
    monkeypatch.setattr(ui, "settings", SimpleNamespace(telegram_rich_messages=True))
    monkeypatch.setattr(tg, "settings", SimpleNamespace(telegram_allowed_user_ids=(7,)))
    rich = request.param == "rich"
    api = AsyncMock(side_effect=None if rich else TelegramError("unsupported"))
    message = SimpleNamespace(reply_text=AsyncMock(), get_bot=lambda: SimpleNamespace(do_api_request=api))
    update = SimpleNamespace(effective_chat=SimpleNamespace(id=42, type="private", send_action=AsyncMock()),
                             effective_user=SimpleNamespace(id=7), message=message, effective_message=message)

    def reports():
        if rich:
            message.reply_text.assert_not_awaited()
            data = [call.kwargs["api_kwargs"] for call in api.await_args_list]
            return [(item["rich_message"]["html"], item["reply_markup"]) for item in data]
        return [(call.args[0], call.kwargs["reply_markup"]) for call in message.reply_text.await_args_list]

    return update, reports


def test_command_and_button_enforce_private_allowlist(manager, chat, monkeypatch):
    update, reports = chat
    monkeypatch.setattr(manager, "request_refresh", Mock(side_effect=AssertionError("unauthorized refresh")))
    for user, kind in ((8, "private"), (7, "supergroup")):
        update.effective_user.id, update.effective_chat.type = user, kind
        asyncio.run(tg.refresh_command(update, None))
        assert "Unauthorized" in reports()[-1][0]
        update.callback_query = SimpleNamespace(data="refresh", message=update.message, answer=AsyncMock())
        asyncio.run(tg.callback_handler(update, None))
        update.callback_query.answer.assert_awaited_once_with("Unauthorized.")


@pytest.mark.parametrize("fail", [False, True])
def test_command_acknowledgement_overlap_and_completion(manager, chat, monkeypatch, fail):
    update, reports = chat

    async def check():
        release = asyncio.Event()

        async def refresh(*args):
            await release.wait()
            if fail:
                raise RuntimeError("Timed out")

        monkeypatch.setattr(manager, "_script", refresh)
        await asyncio.wait_for(tg.refresh_command(update, None), 1)
        assert len(reports()) == 1 and "Refreshing Strategy A data..." in reports()[0][0]
        await tg.refresh_command(update, None)
        assert "Refresh already running" in reports()[1][0] and "Manual · started 00:00 UTC" in reports()[1][0]
        release.set()
        await asyncio.gather(*tg._refresh_notifications)
        assert len(reports()) == 3
        text, keyboard = reports()[-1]
        assert ("Refresh failed — keeping prior snapshot" if fail
                else "Refreshed through 01 Jan · 01:00 UTC settled") in text
        assert keyboard.inline_keyboard[0][0].callback_data == "today"

    asyncio.run(check())


def test_health_schedule_errors_and_pending_button(manager, chat, monkeypatch):
    update, reports = chat
    snap = snapshot()
    monkeypatch.setattr(tg, "get_xsec20_service",
                        lambda: SimpleNamespace(get_snapshot=lambda: snap, is_stale=lambda _: False))
    asyncio.run(tg.health_command(update, None))
    text, keyboard = reports()[-1]
    assert "Next refresh" in text and "00:03 UTC" in text and "Last error" not in text and "FRESH" not in text
    assert "refresh" not in [b.callback_data for row in keyboard.inline_keyboard for b in row]
    manager.last_error = "Timed out"
    snap.manifest["incomplete_final_open"] = True
    asyncio.run(tg.health_command(update, None))
    text, keyboard = reports()[-1]
    assert "Last error" in text and "Timed out" in text
    assert "refresh" in [b.callback_data for row in keyboard.inline_keyboard for b in row]
    for block in re.findall("<pre>(.*?)</pre>", text, re.S):
        assert all(line.isascii() and len(line) <= 34 for line in html.unescape(block).splitlines())
    manager.config = replace(manager.config, auto_refresh_enabled=False)
    asyncio.run(tg.health_command(update, None))
    assert "Next refresh" not in reports()[-1][0]
