"""T0-5 worker/PTY: real TaskRunner, pause truth, tail barrier, kill/watchdog."""

from __future__ import annotations

import json
import os
import signal
import socket
import stat
import sys
import threading
import time
from pathlib import Path
from typing import Callable

import pytest

pytest.importorskip("openpyxl")

from vl_server import schemas
from vl_server.log_hub import AttemptEnded, LogHub
from vl_server.pty_runner import PTYError, PTYRunner
from vl_server.worker import Worker, _ObservablePauseEvent

TEST_WORKER = "tests.test_vl_server._test_worker_entry"


def _runner(task_dir: Path, **kwargs):
    kwargs.setdefault("worker_module", TEST_WORKER)
    return PTYRunner(task_dir, **kwargs)

from ._pipeline_harness import make_workspace


def _spec(task_dir: Path, attempt: str = "a1", **extra: object) -> dict:
    payload = {
        "task_dir": str(task_dir),
        "task_id": "task-1",
        "run_attempt_id": attempt,
        "stage": "transcribe",
        "scenario": "subtitle",
        "stop_grace": 2.0,
    }
    payload["test"] = dict(extra)
    return payload


def _wait(condition: Callable[[], bool], timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.02)
    raise AssertionError("condition did not become true")


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    stat = Path(f"/proc/{pid}/stat")
    if stat.exists():
        try:
            return stat.read_text().split()[2] != "Z"
        except OSError:
            return True
    return True


def _events(hub: LogHub, name: str) -> list[dict]:
    return [frame for frame in hub.frames_since() if frame["event"] == name]


def test_real_worker_runs_pipeline_and_end_is_last(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path, corrupt_excel=True)
    hub = LogHub(task_dir, secrets=("SECRET-XYZ",))
    runner = _runner(
        task_dir,
        log_hub=hub,
        spec=_spec(
            task_dir,
            echo_text="\x1b[31m中文输出\rSECRET-XYZ",
            tail_text="TAIL-FRAME",
        ),
    )
    runner.start()
    result = runner.wait(120)
    assert result.state == "completed", result
    assert result.returncode == 0
    assert (task_dir / "output/src.srt").exists()
    assert (task_dir / "checkpoints/transcribe.json").exists()
    assert (task_dir / "checkpoints/gen_source_subtitles.json").exists()
    frames = hub.frames_since()
    assert frames[-1]["event"] == "end"
    assert frames[-1]["data"]["final_state"] == "completed"
    end_seq = frames[-1]["seq"]
    assert all(frame["seq"] < end_seq for frame in frames[:-1])
    tail_frames = [
        frame
        for frame in frames
        if frame["event"] == "terminal" and "TAIL-FRAME" in frame["data"]["chunk"]
    ]
    assert tail_frames and all(frame["seq"] < end_seq for frame in tail_frames)
    text = "".join(
        frame["data"]["chunk"] for frame in frames if frame["event"] == "terminal"
    )
    assert "\x1b[31m" in text and "\r" in text and "中文输出" in text
    assert "SECRET-XYZ" not in text
    persisted = (task_dir / "events.ndjson").read_text(encoding="utf-8").splitlines()
    for line in persisted:
        schemas.ContentEventRecord.model_validate(json.loads(line))
    step_frames = [json.loads(line)["data"] for line in persisted if json.loads(line)["event"] == "step"]
    assert step_frames
    assert all(frame["total_steps"] == 3 for frame in step_frames)
    assert {frame["step_index"] for frame in step_frames} == {0, 1, 2}
    with pytest.raises(AttemptEnded):
        hub.append("terminal", {"chunk": "late"}, run_attempt_id="a1")


def test_manual_pause_is_acknowledged_only_at_real_checkpoint(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path, corrupt_excel=True)
    hub = LogHub(task_dir)
    runner = _runner(
        task_dir, log_hub=hub, spec=_spec(task_dir, step_delay=0.8)
    )
    runner.start()
    _wait(lambda: bool(_events(hub, "step")))
    runner.pause()
    time.sleep(0.1)
    assert not [
        frame
        for frame in _events(hub, "status")
        if frame["data"].get("state") == "paused"
    ]
    _wait(
        lambda: any(
            frame["data"].get("state") == "paused"
            for frame in _events(hub, "status")
        )
    )
    runner.resume()
    result = runner.wait(120)
    assert result.state == "completed"
    pauses = [
        frame["data"].get("pause_state")
        for frame in _events(hub, "status")
        if frame["data"].get("pause_state") in {"requested", "paused"}
    ]
    assert pauses[0] == "requested"
    assert "paused" in pauses


def test_review_pause_carries_message_and_resumes(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path, corrupt_excel=True)
    hub = LogHub(task_dir)
    runner = _runner(
        task_dir,
        log_hub=hub,
        spec=_spec(
            task_dir,
            review_step=0,
            review_message="Edit terminology then resume",
        ),
    )
    runner.start()
    _wait(
        lambda: any(
            frame["data"].get("state") == "paused"
            for frame in _events(hub, "status")
        )
    )
    paused = [
        frame for frame in _events(hub, "status") if frame["data"].get("state") == "paused"
    ][-1]
    assert paused["data"]["pause_state"] == "review"
    checkpoints = [
        frame["data"]
        for frame in _events(hub, "checkpoint")
        if frame["data"].get("kind") in {"terminology", "translation"}
    ]
    assert checkpoints
    assert checkpoints[-1]["message"] == "Edit terminology then resume"
    review_state = json.loads(
        (task_dir / "checkpoints/review_state.json").read_text(encoding="utf-8")
    )
    assert review_state["active_checkpoint"] == "terminology"
    runner.resume()
    result = runner.wait(120)
    assert result.state == "completed"


def test_kill_terminates_worker_process_group_and_child(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path)
    child_file = tmp_path / "child.pid"
    hub = LogHub(task_dir)
    runner = _runner(
        task_dir,
        log_hub=hub,
        spec=_spec(
            task_dir,
            step_delay=60,
            spawn_child_pid_file=str(child_file),
        ),
    )
    runner.start()
    _wait(lambda: child_file.exists() and child_file.read_text().strip().isdigit())
    child_pid = int(child_file.read_text().strip())
    assert _pid_alive(child_pid)
    runner.kill()
    result = runner.wait(30)
    assert result.returncode is not None
    _wait(lambda: not _pid_alive(child_pid), timeout=10)
    assert hub.frames_since()[-1]["event"] == "end"


def test_parent_sideband_eof_makes_worker_stop_its_process_tree(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path)
    child_file = tmp_path / "watchdog-child.pid"
    hub = LogHub(task_dir)
    runner = _runner(
        task_dir,
        log_hub=hub,
        spec=_spec(
            task_dir,
            step_delay=60,
            stop_grace=0.2,
            spawn_child_pid_file=str(child_file),
        ),
    )
    runner.start()
    _wait(lambda: child_file.exists() and child_file.read_text().strip().isdigit())
    child_pid = int(child_file.read_text().strip())
    runner.drop_sideband()
    result = runner.wait(30)
    assert result.returncode is not None
    _wait(lambda: not _pid_alive(child_pid), timeout=10)
    assert hub.frames_since()[-1]["event"] == "end"


def test_s3_production_worker_rejects_test_only_spec_fields(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path)
    for field in ("step_delay", "review_step", "tail_text", "spawn_child_pid_file"):
        with pytest.raises(ValueError):
            Worker(
                {
                    "task_dir": str(task_dir),
                    "task_id": "t",
                    "run_attempt_id": "a1",
                    "step_delay": 1,
                    field: 1,
                },
                object(),  # type: ignore[arg-type]
            )


def test_s4_child_does_not_see_service_credentials_or_inherit_sideband(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VL_API_TOKEN", "admin-secret")
    monkeypatch.setenv("VL_SERVER_MODE", "private")
    probe = tmp_path / "env.json"
    task_dir = make_workspace(tmp_path)
    runner = _runner(
        task_dir,
        log_hub=LogHub(task_dir),
        spec=_spec(task_dir, env_probe_path=str(probe)),
    )
    runner.start()
    result = runner.wait(60)
    assert result.state == "completed", result
    observed = json.loads(probe.read_text(encoding="utf-8"))
    assert observed["VL_API_TOKEN"] is None
    assert observed["VL_SIDEBAND_FD"] is None
    assert observed["VL_WORKER_SPEC"] is None
    assert observed["fd_inheritable"] is False


def test_s5_prepare_spec_rejects_traversal_and_symlink(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path)
    runner = _runner(
        task_dir,
        log_hub=LogHub(task_dir),
        spec=_spec(task_dir, attempt="../evil"),
    )
    with pytest.raises(PTYError):
        runner._prepare_spec()

    outside = tmp_path / "outside.json"
    outside.write_text("keep", encoding="utf-8")
    checkpoints = task_dir / "checkpoints"
    checkpoints.mkdir(parents=True)
    (checkpoints / "worker-a1.json").symlink_to(outside)
    runner = _runner(task_dir, log_hub=LogHub(task_dir), spec=_spec(task_dir, attempt="a1"))
    with pytest.raises(PTYError):
        runner._prepare_spec()
    assert outside.read_text(encoding="utf-8") == "keep"

    (checkpoints / "worker-a1.json").unlink()
    checkpoints.rmdir()
    outside_dir = tmp_path / "outside-dir"
    outside_dir.mkdir(mode=0o755)
    (outside_dir / "sentinel").write_text("keep-dir", encoding="utf-8")
    checkpoints.symlink_to(outside_dir, target_is_directory=True)
    runner = _runner(task_dir, log_hub=LogHub(task_dir), spec=_spec(task_dir, attempt="a1"))
    with pytest.raises(PTYError):
        runner._prepare_spec()
    assert (outside_dir / "sentinel").read_text(encoding="utf-8") == "keep-dir"
    assert stat.S_IMODE(outside_dir.stat().st_mode) == 0o755


def test_r15_real_internal_check_cancel_pauses_and_resumes(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path, corrupt_excel=True)
    hub = LogHub(task_dir)
    runner = _runner(
        task_dir,
        log_hub=hub,
        spec=_spec(task_dir, internal_pause_step=0, internal_pause_delay=0.5),
    )
    runner.start()
    _wait(lambda: bool(_events(hub, "step")))
    runner.pause()
    _wait(
        lambda: any(
            frame["data"].get("state") == "paused"
            for frame in _events(hub, "status")
        ),
        timeout=20,
    )
    runner.resume()
    result = runner.wait(120)
    assert result.state == "completed", result


def test_r16_review_invalid_fast_repause_is_not_lost(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path, corrupt_excel=True)
    hub = LogHub(task_dir)
    runner = _runner(
        task_dir,
        log_hub=hub,
        spec=_spec(
            task_dir,
            review_step=0,
            review_message="Review terminology",
            review_repeat=True,
        ),
    )
    runner.start()
    _wait(
        lambda: len(
            [
                frame
                for frame in _events(hub, "status")
                if frame["data"].get("pause_state") == "review"
            ]
        )
        >= 1
    )
    runner.resume()
    _wait(
        lambda: any(
            frame["data"].get("message") == "INVALID_TERMINOLOGY"
            for frame in _events(hub, "checkpoint")
        ),
        timeout=20,
    )
    runner.resume()
    result = runner.wait(120)
    assert result.state == "completed", result


def test_r17_r26_structured_error_is_preserved_and_redacted(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path, corrupt_excel=True)
    hub = LogHub(task_dir, secrets=("SECRET-API-KEY-777",))
    runner = _runner(
        task_dir,
        log_hub=hub,
        spec=_spec(task_dir, checkpoint_error_step=0),
    )
    runner.start()
    result = runner.wait(120)
    assert result.state == "error"
    assert "synthetic checkpoint failure" in result.error
    assert result.error_detail and result.error_detail["code"] == "CHECKPOINT_INVALID"
    assert "PIPELINE_FAILED" not in result.error
    assert "SECRET-API-KEY-777" not in result.error
    assert "Traceback" not in result.error
    rows = (task_dir / "events.ndjson").read_text(encoding="utf-8").splitlines()
    for line in rows:
        schemas.ContentEventRecord.model_validate(json.loads(line))
    assert "SECRET-API-KEY-777" not in "\n".join(rows)


def test_r18_system_exit_becomes_error_and_exits(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path, corrupt_excel=True)
    runner = _runner(
        task_dir,
        log_hub=LogHub(task_dir),
        spec=_spec(task_dir, exit_step=0),
    )
    runner.start()
    result = runner.wait(30)
    assert result.state == "error"
    assert "upstream exited with code 1" in result.error


def test_r19_nonleader_terminate_uses_exit_not_killpg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vl_server import worker as worker_module

    called: list[int] = []
    monkeypatch.setattr(worker_module.os, "getpgrp", lambda: 100)
    monkeypatch.setattr(worker_module.os, "getpid", lambda: 200)
    monkeypatch.setattr(worker_module.os, "killpg", lambda *_args: called.append(1))
    monkeypatch.setattr(
        worker_module.os,
        "_exit",
        lambda code: (_ for _ in ()).throw(SystemExit(code)),
    )
    instance = object.__new__(worker_module.Worker)
    with pytest.raises(SystemExit) as caught:
        instance._terminate_own_tree()
    assert caught.value.code == 137
    assert called == []


def test_r20_kill_emits_terminal_status_and_artifacts_before_end(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path)
    (task_dir / "output/artifact.txt").write_text("artifact", encoding="utf-8")
    hub = LogHub(task_dir)
    runner = _runner(
        task_dir,
        log_hub=hub,
        spec=_spec(task_dir, step_delay=60),
    )
    runner.start()
    _wait(lambda: any(frame["event"] == "step" for frame in hub.frames_since()))
    runner.kill()
    result = runner.wait(30)
    frames = hub.frames_since()
    assert frames[-1]["event"] == "end"
    statuses = [frame for frame in frames if frame["event"] == "status"]
    stopped = [frame for frame in statuses if frame["data"].get("state") == "stopped"]
    assert stopped
    assert stopped[-1]["data"]["active"] is False
    assert any(
        item["name"] == "artifact.txt"
        and item["kind"] == "log"
        and item["size_bytes"] >= 0
        for item in stopped[-1]["data"]["artifacts"]
    )
    assert frames[-1]["data"]["final_state"] == "stopped"


def test_r22_r28_non_posix_and_popen_failure_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_dir = make_workspace(tmp_path)
    runner = _runner(task_dir, log_hub=LogHub(task_dir), spec=_spec(task_dir))
    failed = _runner(
        task_dir,
        log_hub=LogHub(task_dir),
        spec=_spec(task_dir),
        python="/nonexistent/python",
    )
    monkeypatch.setattr("vl_server.pty_runner.os.name", "nt")
    with pytest.raises(NotImplementedError):
        runner.start()
    monkeypatch.undo()
    with pytest.raises(OSError):
        failed.start()
    assert runner._master_fd is None
    assert runner._sideband_parent is None
    assert runner._proc is None


def test_s9_sideband_invalid_utf8_and_oversize_line_are_dropped(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path)
    hub = LogHub(task_dir)
    runner = _runner(task_dir, log_hub=hub, spec=_spec(task_dir))
    parent, child = socket.socketpair()
    runner._sideband_parent = parent
    thread = threading.Thread(target=runner._read_sideband, daemon=True)
    thread.start()
    child.sendall(b"\xff\xfe\n")
    child.sendall(b"x" * (1024 * 1024 + 10) + b"\n")
    child.sendall(
        b'{"event":"completed","data":{"state":"completed"}}\n'
    )
    child.close()
    thread.join(10)
    assert not thread.is_alive()
    assert any(event["event"] == "completed" for event in runner._events)
    parent.close()


def test_s7_worker_error_and_events_are_redacted(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path, corrupt_excel=True)
    hub = LogHub(task_dir, secrets=("SECRET-API-KEY-777",))
    runner = _runner(
        task_dir,
        log_hub=hub,
        spec=_spec(task_dir, fail_step=0),
    )
    runner.start()
    result = runner.wait(60)
    assert result.state == "error"
    assert "SECRET-API-KEY-777" not in result.error
    assert all("SECRET-API-KEY-777" not in json.dumps(event) for event in result.events)
    snapshot = hub.snapshot(task={"token": "SECRET-API-KEY-777"})
    assert "SECRET-API-KEY-777" not in json.dumps(snapshot)


class _FakeProc:
    pid = 999999
    returncode = 0

    def __init__(self) -> None:
        self._done = False

    def wait(self, timeout=None):
        self._done = True
        return 0


class _FakeThread:
    def __init__(self, alive: bool = True) -> None:
        self.alive = alive

    def join(self, timeout=None):
        return None

    def is_alive(self):
        return self.alive


def test_s8_fake_process_reaped_never_calls_killpg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_dir = make_workspace(tmp_path)
    hub = LogHub(task_dir)
    runner = _runner(task_dir, log_hub=hub, spec=_spec(task_dir))
    runner._proc = _FakeProc()
    calls: list[tuple[int, bool]] = []

    def spy(pid, _sig):
        calls.append((pid, runner._reaped))

    monkeypatch.setattr("vl_server.pty_runner.os.killpg", spy)
    runner.wait(10)
    assert all(reaped is False for _pid, reaped in calls)


def test_r20_drain_timeout_marks_error_and_persists_status_before_end(
    tmp_path: Path,
) -> None:
    task_dir = make_workspace(tmp_path)
    hub = LogHub(task_dir)
    runner = _runner(task_dir, log_hub=hub, spec=_spec(task_dir), drain_timeout=0.01)
    runner._proc = _FakeProc()
    runner._pty_thread = _FakeThread(True)
    runner._sideband_thread = _FakeThread(True)
    result = runner.wait(10)
    assert result.state == "error"
    assert result.error_detail and result.error_detail["code"] == "DRAIN_TIMEOUT"
    frames = hub.frames_since()
    assert frames[-1]["event"] == "end"
    assert frames[-1]["data"]["final_state"] == "error"
    statuses = [frame for frame in frames if frame["event"] == "status"]
    assert statuses[-1]["data"]["state"] == "error"
    assert statuses[-1]["data"]["error"]["code"] == "DRAIN_TIMEOUT"


def test_r21_finish_rescans_output_and_republishes_terminal_status(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path)
    hub = LogHub(task_dir)
    runner = _runner(task_dir, log_hub=hub, spec=_spec(task_dir))
    runner._proc = _FakeProc()
    runner.final_state = "error"
    runner.state = "error"
    runner._terminal_status_emitted = True
    runner._last_persisted_terminal_snapshot = ("error", "[]", "null")
    (task_dir / "output/late.txt").write_text("late", encoding="utf-8")
    runner._finish()
    frames = hub.frames_since()
    assert frames[-1]["event"] == "end"
    statuses = [frame for frame in frames if frame["event"] == "status"]
    assert statuses[-1]["data"]["artifacts"]
    assert any(
        item["name"] == "late.txt"
        and item["kind"] == "log"
        and item["size_bytes"] >= 0
        for item in statuses[-1]["data"]["artifacts"]
    )


def test_r15_condition_wait_claims_paused_after_is_set_clear_race() -> None:
    class FakeWorker:
        def __init__(self):
            self.sent_paused = 0
            self.sent_resumed: list[int] = []
            self.generation = 0
            self.paused = False

        def _claim_paused_notification_locked(self):
            if self.paused:
                return False
            self.paused = True
            self.generation += 1
            return True

        def _send_paused_locked(self):
            self.sent_paused += 1

        def _consume_paused_for_resume_locked(self):
            if not self.paused:
                return None
            self.paused = False
            return self.generation

        def _send_resumed(self, generation):
            self.sent_resumed.append(generation)

    worker = FakeWorker()
    event = threading.Event()
    event.set()
    proxy = _ObservablePauseEvent(event, worker)  # type: ignore[arg-type]
    assert proxy.is_set() is True
    proxy.clear()  # mimic runner.pause("")
    result: list[bool] = []
    thread = threading.Thread(target=lambda: result.append(proxy.wait(1.0)))
    thread.start()
    _wait(lambda: worker.sent_paused == 1)
    proxy.set()
    thread.join(2)
    assert result == [True]
    assert worker.sent_resumed


def test_r16_resume_before_state_window_notifies_new_pause() -> None:
    class FakeWorker:
        def __init__(self):
            self.paused = False
            self.sent_paused = 0
            self.sent_resumed = 0
            self.generation = 0

        def _claim_paused_notification_locked(self):
            if self.paused:
                return False
            self.paused = True
            self.generation += 1
            return True

        def _send_paused_locked(self):
            self.sent_paused += 1

        def _consume_paused_for_resume_locked(self):
            if not self.paused:
                return None
            self.paused = False
            return self.generation

        def _send_resumed(self, _generation):
            self.sent_resumed += 1

    worker = FakeWorker()
    event = threading.Event()
    proxy = _ObservablePauseEvent(event, worker)  # type: ignore[arg-type]
    proxy.clear()
    first: list[bool] = []
    thread = threading.Thread(target=lambda: first.append(proxy.wait(1.0)))
    thread.start()
    _wait(lambda: worker.sent_paused == 1)
    proxy.set()
    thread.join(2)
    assert worker.sent_resumed == 1
    proxy.clear()
    second: list[bool] = []
    thread2 = threading.Thread(target=lambda: second.append(proxy.wait(1.0)))
    thread2.start()
    _wait(lambda: worker.sent_paused == 2)
    proxy.set()
    thread2.join(2)
    assert second == [True]
    assert worker.sent_paused == 2


def test_r3_new_timeout_marks_stop_requested_and_killpg_before_reap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_dir = make_workspace(tmp_path)
    hub = LogHub(task_dir)
    runner = _runner(task_dir, log_hub=hub, spec=_spec(task_dir))
    runner._proc = _FakeProc()

    def no_waitid(*_args, **_kwargs):
        raise AttributeError("waitid unavailable")

    monkeypatch.setattr("vl_server.pty_runner.os.waitid", no_waitid)
    calls: list[bool] = []

    def spy(_pid, _sig):
        calls.append(runner._reaped)

    monkeypatch.setattr("vl_server.pty_runner.os.killpg", spy)
    result = runner.wait(timeout=0)
    assert result.state == "stopped"
    assert runner._stop_requested is True
    assert calls == [False]


def test_r24_internal_checkpoint_kinds_never_leak_to_public_events(
    tmp_path: Path,
) -> None:
    task_dir = make_workspace(tmp_path)
    hub = LogHub(task_dir)
    runner = _runner(task_dir, log_hub=hub, spec=_spec(task_dir, attempt="a1"))
    runner._dispatch(
        {"event": "checkpoint", "data": {"kind": "published", "message": "published"}}
    )
    runner._dispatch(
        {"event": "checkpoint", "data": {"kind": "quarantine", "message": "quarantine"}}
    )
    runner._dispatch(
        {"event": "checkpoint", "data": {"kind": "terminology", "message": "术语审核"}}
    )
    runner._dispatch(
        {"event": "checkpoint", "data": {"kind": "user", "message": "用户检查点"}}
    )
    frames = hub.frames_since()
    checkpoints = [frame for frame in frames if frame["event"] == "checkpoint"]
    assert [frame["data"]["kind"] for frame in checkpoints] == [
        "terminology",
        "user",
    ]
    assert all(frame["data"]["message"] for frame in checkpoints)
    terminal_text = "\n".join(
        frame["data"]["chunk"] for frame in frames if frame["event"] == "terminal"
    )
    assert "[checkpoint:published]" in terminal_text
    assert "[checkpoint:quarantine]" in terminal_text
    assert not any(
        frame["data"].get("kind") in {"published", "quarantine"}
        for frame in checkpoints
    )


def test_r22_on_final_failure_raises_and_never_publishes_end(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path)
    hub = LogHub(task_dir)
    calls: list[tuple[str, list[dict], dict | None]] = []

    def failing_on_final(state, artifacts, error):
        calls.append((state, list(artifacts), error))
        raise OSError("disk full")

    runner = _runner(
        task_dir,
        log_hub=hub,
        spec=_spec(task_dir, attempt="a1"),
        on_final=failing_on_final,
    )
    runner._proc = _FakeProc()
    runner.final_state = "completed"
    runner.state = "completed"
    with pytest.raises(OSError):
        runner.wait(10)
    assert calls and calls[0][0] == "completed"
    frames = hub.frames_since()
    assert frames
    assert all(frame["event"] != "end" for frame in frames)
    assert runner._finished is True
