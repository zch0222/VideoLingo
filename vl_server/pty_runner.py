"""Cross-platform worker process host: PTY + sideband IPC + watchdog.

The parent owns terminal bytes and the sideband socket.  Worker state is never
inferred from terminal text; it arrives as NDJSON over the dedicated channel.
"""

from __future__ import annotations

import json
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .artifacts_meta import artifact_entries
from .log_hub import LogHub, LogHubError
from . import schemas

if os.name == "posix":  # pragma: no branch - platform import
    import fcntl
    import pty
    import termios

MAX_SIDEBAND_LINE_BYTES = 1024 * 1024
_WORKER_MODULE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
_ATTEMPT_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
#: Frozen public ``checkpoint.kind`` enum (R24).
PUBLIC_CHECKPOINT_KINDS = frozenset({"terminology", "translation", "user"})


class PTYError(RuntimeError):
    pass


@dataclass
class WorkerResult:
    state: str
    returncode: int | None
    error: str = ""
    recovery: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    error_detail: dict[str, Any] | None = None


class PTYRunner:
    """Launch one worker process and merge its two channels."""

    def __init__(
        self,
        task_dir: str | os.PathLike[str],
        *,
        log_hub: LogHub,
        spec: Mapping[str, Any],
        stop_grace: float = 5.0,
        python: str | None = None,
        repo_root: str | os.PathLike[str] | None = None,
        worker_module: str = "vl_server.worker",
        drain_timeout: float = 15.0,
        revision_source: Any = None,
        on_final: Any = None,
    ) -> None:
        if not _WORKER_MODULE.match(worker_module):
            raise PTYError(f"非法 worker 模块名：{worker_module!r}")
        self.task_dir = Path(task_dir).resolve()
        self.log_hub = log_hub
        self.spec = dict(spec)
        self.stop_grace = float(stop_grace)
        self.drain_timeout = float(drain_timeout)
        self.python = python or sys.executable
        self.repo_root = Path(repo_root or Path(__file__).resolve().parents[1])
        self.worker_module = worker_module
        # ``revision_source`` lets the service own ``remote_revision``; the
        # optional ``on_final`` hook persists the final TaskStatusOut before
        # the ``end`` frame is written (the T1-5 end barrier).
        self.revision_source = revision_source
        self.on_final = on_final
        self.state = "idle"
        self.pause_requested = False
        self.final_state: str | None = None
        self.error = ""
        self.recovery: dict[str, Any] = {}
        self._proc: subprocess.Popen[bytes] | None = None
        self._master_fd: int | None = None
        self._sideband_parent: socket.socket | None = None
        self._stop_requested = False
        self._finished = False
        self._reaped = False
        self._wait_reaped = False
        self._lock = threading.RLock()
        self._events: deque[dict[str, Any]] = deque(maxlen=2000)
        self._pty_thread: threading.Thread | None = None
        self._sideband_thread: threading.Thread | None = None
        self._spec_path: Path | None = None
        self._stop_timer: threading.Timer | None = None
        self._remote_revision = 0
        self._pause_state = "none"
        self._progress = 0.0
        self._artifacts: list[Any] = []
        self._error_detail: dict[str, Any] | None = None
        self._terminal_status_emitted = False
        self._last_persisted_terminal_snapshot: tuple[str, str, str] | None = None
        self._drain_error = ""

    # ---- process setup -----------------------------------------------------

    def _prepare_spec(self) -> None:
        attempt = str(self.spec.get("run_attempt_id") or "")
        if not _ATTEMPT_ID.match(attempt):
            raise PTYError(f"非法 run_attempt_id：{attempt!r}")
        if Path(str(self.spec.get("task_dir") or "")).is_symlink():
            raise PTYError("任务目录不能是符号链接")
        if self.task_dir.is_symlink():
            raise PTYError("任务目录不能是符号链接")
        spec_dir = self.task_dir / "checkpoints"
        if spec_dir.is_symlink():
            raise PTYError("checkpoints 目录不能是符号链接")
        if spec_dir.exists() and not spec_dir.resolve().is_relative_to(self.task_dir):
            raise PTYError("checkpoints 目录逃逸任务目录")
        spec_dir.mkdir(exist_ok=True)
        if spec_dir.is_symlink() or not spec_dir.resolve().is_relative_to(self.task_dir):
            raise PTYError("checkpoints 目录安全校验失败")
        os.chmod(spec_dir, 0o700)
        path = spec_dir / f"worker-{attempt}.json"
        if path.is_symlink() or not path.resolve().is_relative_to(spec_dir):
            raise PTYError("worker spec 路径逃逸")
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            fd = os.open(
                temporary,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o600,
            )
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                fd = -1
                json.dump(self.spec, handle, ensure_ascii=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
            os.chmod(path, 0o600)
        finally:
            if "fd" in locals() and fd >= 0:
                os.close(fd)
            temporary.unlink(missing_ok=True)
        self._spec_path = path

    def _env(self) -> dict[str, str]:
        env = dict(os.environ)
        for key in list(env):
            if key == "VL_API_TOKEN" or key.startswith("VL_SERVER_"):
                env.pop(key, None)
            if key in {"VL_SIDEBAND_FD", "VL_WORKER_SPEC"}:
                env.pop(key, None)
        root = str(self.repo_root)
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = root + (os.pathsep + existing if existing else "")
        env["VL_WORKER_SPEC"] = str(self._spec_path)
        env["PYTHONUNBUFFERED"] = "1"
        env["TERM"] = "xterm-256color"
        env["FORCE_COLOR"] = "1"
        env["CLICOLOR_FORCE"] = "1"
        env["RICH_FORCE_TERMINAL"] = "1"
        env["COLUMNS"] = "120"
        env["LINES"] = "40"
        return env

    def start(self) -> None:
        if os.name != "posix":
            raise NotImplementedError(
                "Windows PTY/Sideband 归属 M1/T1-4 & M6/T6-2"
            )
        with self._lock:
            if self._proc is not None:
                raise PTYError("worker 已启动")
            self._prepare_spec()
            parent: socket.socket | None = None
            child: socket.socket | None = None
            master: int | None = None
            slave: int | None = None
            try:
                parent, child = socket.socketpair()
                master, slave = pty.openpty()
                self._master_fd = master
                self._sideband_parent = parent
                self._set_winsize(120, 40)
                self._proc = subprocess.Popen(
                    [self.python, "-m", self.worker_module],
                    cwd=str(self.task_dir),
                    env={**self._env(), "VL_SIDEBAND_FD": str(child.fileno())},
                    stdin=slave,
                    stdout=slave,
                    stderr=slave,
                    start_new_session=True,
                    close_fds=True,
                    pass_fds=(child.fileno(),),
                )
            except BaseException:
                for fd in (slave, master):
                    if fd is not None:
                        try:
                            os.close(fd)
                        except OSError:
                            pass
                self._master_fd = None
                for sock in (child, parent):
                    if sock is not None:
                        try:
                            sock.close()
                        except OSError:
                            pass
                self._sideband_parent = None
                self._proc = None
                raise
            finally:
                if child is not None:
                    try:
                        child.close()
                    except OSError:
                        pass
                if slave is not None:
                    try:
                        os.close(slave)
                    except OSError:
                        pass
            self.state = "running"
            self._pty_thread = threading.Thread(target=self._read_pty, daemon=True)
            self._pty_thread.start()
            self._sideband_thread = threading.Thread(
                target=self._read_sideband, daemon=True
            )
            self._sideband_thread.start()

    def _set_winsize(self, cols: int, rows: int) -> None:
        if os.name != "posix" or self._master_fd is None:
            return
        packed = struct.pack("HHHH", max(1, rows), max(1, cols), 0, 0)
        fcntl.ioctl(self._master_fd, termios.TIOCSWINSZ, packed)

    def resize_pty(self, cols: int, rows: int) -> None:
        self._set_winsize(cols, rows)
        self._send({"command": "resize_pty", "cols": int(cols), "rows": int(rows)})

    # ---- readers -----------------------------------------------------------

    def _read_pty(self) -> None:
        attempt = str(self.spec.get("run_attempt_id") or "") or None
        while True:
            try:
                chunk = os.read(self._master_fd, 65536) if self._master_fd else b""
            except OSError:
                break
            if not chunk:
                break
            try:
                self.log_hub.feed_terminal(chunk, run_attempt_id=attempt)
            except LogHubError:
                break
        try:
            self.log_hub.close_decoder(run_attempt_id=attempt)
            self.log_hub.flush_decoder(run_attempt_id=attempt)
        except LogHubError:
            pass

    def _read_sideband(self) -> None:
        parent = self._sideband_parent
        if parent is None:
            return
        try:
            file = parent.makefile("r", encoding="utf-8", errors="replace")
            while True:
                line = file.readline(MAX_SIDEBAND_LINE_BYTES + 1)
                if line == "":
                    break
                if len(line) > MAX_SIDEBAND_LINE_BYTES and not line.endswith("\n"):
                    while True:
                        tail = file.readline(MAX_SIDEBAND_LINE_BYTES + 1)
                        if tail == "" or tail.endswith("\n"):
                            break
                    continue
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except ValueError:
                    continue
                if isinstance(payload, dict):
                    self._dispatch(payload)
        except OSError:
            pass

    # ---- protocol mapping --------------------------------------------------

    def _append(self, event: str, data: Mapping[str, Any]) -> None:
        attempt = str(self.spec.get("run_attempt_id") or "") or None
        try:
            self.log_hub.append(event, data, run_attempt_id=attempt)
        except LogHubError:
            return

    def _next_revision(self) -> int:
        if self.revision_source is not None:
            return int(self.revision_source())
        self._remote_revision += 1
        return self._remote_revision

    def _error_payload(self) -> dict[str, Any] | None:
        return dict(self._error_detail) if self._error_detail else None

    def _emit_status(self, *, state: str, active: bool, pause_state: str | None = None) -> None:
        if pause_state is not None:
            self._pause_state = pause_state
        self._append(
            "status",
            {
                "state": state,
                "active": bool(active),
                "remote_revision": self._next_revision(),
                "pause_state": self._pause_state,
                "progress": self._progress,
                "error": self._error_payload(),
                "artifacts": list(self._artifacts),
            },
        )
        if state in {"completed", "stopped", "error", "interrupted"}:
            self._terminal_status_emitted = True
            self._last_persisted_terminal_snapshot = (
                state,
                json.dumps(self._artifacts, sort_keys=True, default=str),
                json.dumps(self._error_detail, sort_keys=True, default=str),
            )

    def _emit_step(self, phase: str, data: Mapping[str, Any]) -> None:
        total = int(data.get("total_steps") or data.get("total") or 0)
        index = int(data.get("step_index", data.get("index", 0)))
        progress = float(data.get("progress", 0.0))
        self._progress = max(self._progress, min(1.0, progress))
        self._append(
            "step",
            {
                "step_index": index,
                "total_steps": total,
                "label": str(data.get("label") or ""),
                "progress": self._progress,
                "stage": str(data.get("stage") or ""),
                "phase": phase,
            },
        )

    def _emit_checkpoint(self, data: Mapping[str, Any]) -> None:
        kind = str(data.get("kind") or "")
        message = (
            str(data.get("message") or data.get("step_id") or "checkpoint")
            or "checkpoint"
        )
        extras = {
            key: value for key, value in data.items() if key not in {"kind", "message"}
        }
        if kind in PUBLIC_CHECKPOINT_KINDS:
            self._append("checkpoint", {"kind": kind, "message": message, **extras})
            return
        # R24: internal lifecycle kinds (``published``/``quarantine``/...) must
        # never leak through the public checkpoint enum.  Keep the raw sideband
        # record in ``self._events`` and expose a compliant terminal line.
        label = kind or "unknown"
        self._append("terminal", {"chunk": f"[checkpoint:{label}] {message}\n"})

    def _dispatch(self, payload: Mapping[str, Any]) -> None:
        event = str(payload.get("event") or "")
        raw = payload.get("data")
        data = self.log_hub.redact(dict(raw)) if isinstance(raw, Mapping) else {}
        if not isinstance(data, dict):
            data = {}
        data.pop("traceback", None)
        with self._lock:
            self._events.append({"event": event, "data": data})
        attempt = str(self.spec.get("run_attempt_id") or "")
        if event == "step_start":
            self._emit_step("start", data)
        elif event == "step_end":
            self._emit_step("end", data)
        elif event == "checkpoint":
            self._emit_checkpoint(data)
        elif event == "status":
            if "start_index" in data:
                self.recovery = data
            state = str(data.get("state") or "running")
            if state == "recovered":
                state = "running"
            if state not in {item.value for item in schemas.TaskState}:
                state = "running"
            self._emit_status(
                state=state,
                active=state in {"running", "paused", "stopping"},
                pause_state="none" if state == "running" else self._pause_state,
            )
        elif event == "paused":
            message = str(data.get("pause_message") or "")
            review = data.get("checkpoint_type") == "review" or bool(message)
            self.state = "paused"
            self._emit_status(
                state="paused",
                active=True,
                pause_state="review" if review else "paused",
            )
            if review:
                kind = "checkpoint"
                lowered_message = message.lower()
                checkpoint_kind = (
                    "terminology"
                    if "terminology" in lowered_message or "术语" in message
                    else "translation"
                )
                self._append(
                    kind,
                    {
                        "kind": checkpoint_kind,
                        "message": message or "审核暂停",
                    },
                )
        elif event == "resumed":
            self.state = "running"
            self._emit_status(state="running", active=True, pause_state="none")
        elif event == "artifacts_changed":
            paths = data.get("paths")
            if isinstance(paths, list):
                self._artifacts = self.log_hub.redact(
                    artifact_entries(self.task_dir, paths)
                )
                terminal = self.state in {"completed", "stopped", "error", "interrupted"}
                self._emit_status(
                    state=self.state if terminal else "running",
                    active=not terminal,
                    pause_state="none" if terminal else self._pause_state,
                )
        elif event == "completed":
            self.state = "completed"
            self.final_state = "completed"
            self._emit_status(state="completed", active=False, pause_state="none")
        elif event == "stopped":
            self.state = "stopped"
            self.final_state = "stopped"
            self._emit_status(state="stopped", active=False, pause_state="none")
        elif event == "error":
            self.state = "error"
            self.final_state = "error"
            message = str(data.get("message") or "worker error")
            if "Traceback" in message:
                message = message.split("Traceback", 1)[0].strip() or "worker error"
            code = str(data.get("code") or "WORKER_FAILED")
            if self._error_detail is None or data.get("code"):
                self._error_detail = schemas.normalize_error_detail(
                    {
                        "code": code,
                        "message": message,
                        "retryable": False,
                        "extra": {
                            key: value
                            for key, value in data.items()
                            if key not in {"traceback", "code", "message"}
                        },
                    }
                )
            self.error = message
            self._emit_status(state="error", active=False, pause_state="none")
        else:
            self._append("status", {"kind": event, **data})

    # ---- controls ----------------------------------------------------------

    def _send(self, payload: Mapping[str, Any]) -> None:
        parent = self._sideband_parent
        if parent is None:
            return
        try:
            parent.sendall(
                json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                + b"\n"
            )
        except OSError:
            pass

    def pause(self) -> None:
        self.pause_requested = True
        self.state = "pause_requested"
        self._emit_status(state="running", active=True, pause_state="requested")
        self._send({"command": "pause"})

    def resume(self) -> None:
        self.state = "resuming"
        self._send({"command": "resume"})

    def stop(self) -> None:
        self._stop_requested = True
        self.state = "stopping"
        self._emit_status(state="stopping", active=True, pause_state="none")
        self._send({"command": "stop"})
        if self._stop_timer is None:
            self._stop_timer = threading.Timer(self.stop_grace, self.kill)
            self._stop_timer.daemon = True
            self._stop_timer.start()

    def kill(self) -> None:
        with self._lock:
            self._stop_requested = True
            proc = self._proc
            if proc is None or self._reaped:
                return
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except OSError:
                try:
                    proc.kill()
                except OSError:
                    pass

    def drop_sideband(self) -> None:
        """Simulate the parent process dying (tests / startup reconciliation)."""
        parent = self._sideband_parent
        if parent is None:
            return
        try:
            parent.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            parent.close()
        except OSError:
            pass

    # ---- completion --------------------------------------------------------

    def _wait_for_exit(self, proc: Any, timeout: float | None) -> bool:
        """Wait without reaping when possible, so the group can be cleaned first."""
        deadline = None if timeout is None else time.monotonic() + timeout
        if os.name == "posix" and hasattr(os, "waitid"):
            while True:
                try:
                    info = os.waitid(
                        os.P_PID,
                        proc.pid,
                        os.WEXITED | os.WNOHANG | os.WNOWAIT,
                    )
                except (ChildProcessError, OSError, AttributeError, TypeError):
                    break
                if info is not None:
                    return True
                if deadline is not None and time.monotonic() >= deadline:
                    return False
                time.sleep(0.01)
        step = 0.02
        while True:
            with self._lock:
                if self._reaped:
                    return True
                remaining = (
                    None if deadline is None else max(0.0, deadline - time.monotonic())
                )
                if remaining is not None and remaining <= 0:
                    if not self._reaped:
                        self._stop_requested = True
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except (ProcessLookupError, OSError):
                            pass
                        proc.wait()
                        self._wait_reaped = True
                        self._reaped = True
                    if self._stop_timer is not None:
                        self._stop_timer.cancel()
                        self._stop_timer = None
                    return True
                try:
                    proc.wait(timeout=min(step, remaining) if remaining is not None else step)
                except subprocess.TimeoutExpired:
                    pass
                except (TypeError, AttributeError):
                    try:
                        proc.wait()
                    except subprocess.TimeoutExpired:
                        pass
                    else:
                        self._wait_reaped = True
                        self._reaped = True
                        if self._stop_timer is not None:
                            self._stop_timer.cancel()
                            self._stop_timer = None
                        return True
                else:
                    self._wait_reaped = True
                    self._reaped = True
                    if self._stop_timer is not None:
                        self._stop_timer.cancel()
                        self._stop_timer = None
                    return True
            time.sleep(0.005)

    def wait(self, timeout: float | None = None) -> WorkerResult:
        proc = self._proc
        if proc is None:
            raise PTYError("worker 未启动")
        exited = self._wait_for_exit(proc, timeout)
        with self._lock:
            if not self._reaped:
                # At this point the main process is either a zombie (not yet
                # reaped) or still alive.  Both are safe for killpg(pid); the
                # fallback path may already have reaped via proc.wait(), in
                # which case no killpg may run after reaping.
                if not self._wait_reaped:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except (ProcessLookupError, OSError):
                        pass
                if not exited:
                    self._stop_requested = True
                if not self._wait_reaped:
                    proc.wait()
                self._reaped = True
            if self._stop_timer is not None:
                self._stop_timer.cancel()
                self._stop_timer = None
        for thread in (self._pty_thread, self._sideband_thread):
            if thread is not None:
                thread.join(self.drain_timeout)
        if any(
            thread is not None and thread.is_alive()
            for thread in (self._pty_thread, self._sideband_thread)
        ):
            self.kill()
            if self._master_fd is not None:
                try:
                    os.close(self._master_fd)
                except OSError:
                    pass
                self._master_fd = None
            if self._sideband_parent is not None:
                try:
                    self._sideband_parent.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    self._sideband_parent.close()
                except OSError:
                    pass
                self._sideband_parent = None
            for thread in (self._pty_thread, self._sideband_thread):
                if thread is not None:
                    thread.join(self.drain_timeout)
        if any(
            thread is not None and thread.is_alive()
            for thread in (self._pty_thread, self._sideband_thread)
        ):
            self._drain_error = "PTY/Sideband 读线程未能排空"
            self.final_state = "error"
            self.error = self._drain_error
            self._error_detail = {
                "code": "DRAIN_TIMEOUT",
                "message": self._drain_error,
                "retryable": False,
                "extra": {"reader_alive": True},
            }
        if os.name == "posix" and self._master_fd is not None:
            try:
                os.close(self._master_fd)
            except OSError:
                pass
            self._master_fd = None
        if self._sideband_parent is not None:
            try:
                self._sideband_parent.close()
            except OSError:
                pass
            self._sideband_parent = None
        self._finish()
        return WorkerResult(
            state=self.final_state or self.state,
            returncode=proc.returncode,
            error=self.error,
            recovery=dict(self.recovery),
            events=list(self._events),
            error_detail=dict(self._error_detail) if self._error_detail else None,
        )

    def _scan_artifacts(self) -> list[Any]:
        paths: list[Any] = []
        output = self.task_dir / "output"
        if output.exists():
            for path in sorted(output.rglob("*")):
                if path.is_file() and not path.is_symlink():
                    paths.append(path.relative_to(self.task_dir).as_posix())
        return self.log_hub.redact(artifact_entries(self.task_dir, paths))

    def _finish(self) -> None:
        if self._finished:
            return
        if self._stop_timer is not None:
            self._stop_timer.cancel()
            self._stop_timer = None
        attempt = str(self.spec.get("run_attempt_id") or "")
        if not attempt:
            self._finished = True
            return
        try:
            self.log_hub.close_decoder(run_attempt_id=attempt)
            self.log_hub.flush_decoder(run_attempt_id=attempt)
        except LogHubError:
            pass
        if self.final_state is None:
            if self._stop_requested:
                self.final_state = "stopped"
            elif self._proc is not None and self._proc.returncode == 0:
                self.final_state = "completed"
            else:
                self.final_state = "error"
        if self.final_state == "error" and not self.error:
            self.error = self._drain_error or "worker exited without a final event"
        self._artifacts = self._scan_artifacts()
        signature = (
            str(self.final_state),
            json.dumps(self._artifacts, sort_keys=True, default=str),
            json.dumps(self._error_detail, sort_keys=True, default=str),
        )
        if (
            not self._terminal_status_emitted
            or signature != self._last_persisted_terminal_snapshot
        ):
            self._emit_status(state=self.final_state, active=False, pause_state="none")
        if self.on_final is not None:
            try:
                self.on_final(
                    str(self.final_state),
                    list(self._artifacts),
                    dict(self._error_detail) if self._error_detail else None,
                )
            except BaseException:
                # R22: a persistence failure must not be swallowed and must not
                # publish ``end``; the executor locks the slot for recovery.
                self._finished = True
                raise
        try:
            self.log_hub.end_attempt(attempt, self.final_state)
        except LogHubError:
            pass
        self.state = self.final_state
        self._finished = True


__all__ = ["PTYError", "PTYRunner", "WorkerResult"]
