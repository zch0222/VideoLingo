"""Deterministic VideoLingo worker process.

The worker is the only place that imports ``core.*``.  It runs the real
``core.pipeline.get_steps()`` plan through the real ``TaskRunner`` and uses
:class:`vl_server.checkpoint_service.CheckpointService` around every step.  The
parent process talks to it over a dedicated sideband socket; PTY output stays on
the terminal channel and is never parsed for state.
"""

from __future__ import annotations

import json
import os
import queue
import signal
import socket
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Mapping

from .checkpoint_service import CheckpointError, CheckpointService
from . import compat

ALLOWED_SPEC_KEYS = frozenset(
    {
        "task_dir",
        "task_id",
        "run_attempt_id",
        "stage",
        "dubbing",
        "scenario",
        "stop_grace",
    }
)
MAX_SIDEBAND_LINE_BYTES = 1024 * 1024


class _Sideband:
    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self._lock = threading.Lock()
        self.closed = threading.Event()

    def send(self, event: str, data: Mapping[str, Any] | None = None) -> None:
        if self.closed.is_set():
            return
        payload = json.dumps(
            {"event": event, "data": dict(data or {})},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        with self._lock:
            try:
                self.sock.sendall(payload.encode("utf-8") + b"\n")
            except OSError:
                self.closed.set()


def _load_spec(path: str) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("worker spec 顶层必须是对象")
    return payload


def _load_config(task_dir: Path) -> dict[str, Any]:
    config_path = task_dir / "config.yaml"
    if not config_path.exists():
        return {}
    return compat.parse_config_text(config_path.read_text(encoding="utf-8"))


def _load_inputs(task_dir: Path) -> dict[str, str]:
    manifest_path = task_dir / "output" / "input_manifest.json"
    inputs: dict[str, str] = {}
    if not manifest_path.exists():
        return inputs
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return inputs
    if isinstance(payload, dict):
        if isinstance(payload.get("path"), str):
            inputs["input:media"] = payload["path"]
            media_type = str(payload.get("type") or "media")
            inputs[f"input:{media_type}"] = payload["path"]
        if isinstance(payload.get("subtitle"), str):
            inputs["input:subtitle"] = payload["subtitle"]
    return inputs


class _ObservablePauseEvent:
    """Condition-backed pause event with atomic block/resume notifications."""

    def __init__(self, event: threading.Event, worker: "Worker") -> None:
        self._event = event
        self._worker = worker
        self._cond = threading.Condition()
        self._flag = event.is_set()

    def is_set(self) -> bool:
        with self._cond:
            return self._flag

    def clear(self) -> None:
        with self._cond:
            self._flag = False
            self._event.clear()

    def set(self) -> None:
        with self._cond:
            self._flag = True
            self._event.set()
            generation = self._worker._consume_paused_for_resume_locked()
            # Send the resume notification while still holding the condition:
            # a fast re-pause cannot overtake it with a new paused frame.
            if generation is not None:
                self._worker._send_resumed(generation)
            self._cond.notify_all()

    def wait(self, timeout: float | None = None) -> bool:
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            with self._cond:
                if self._flag:
                    return True
                if self._worker._claim_paused_notification_locked():
                    # Keep the condition locked across the send so resume/fast
                    # re-pause follow in strict order.
                    self._worker._send_paused_locked()
                if self._flag:
                    return True
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return False
                self._cond.wait(timeout=remaining)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._event, name)


class Worker:
    def __init__(self, spec: Mapping[str, Any], sideband: _Sideband) -> None:
        self.spec = dict(spec)
        unknown = set(self.spec) - ALLOWED_SPEC_KEYS
        if unknown:
            raise ValueError(f"不允许的 worker spec 字段: {sorted(unknown)}")
        self.sideband = sideband
        self.task_dir = Path(str(self.spec["task_dir"])).resolve()
        self.task_id = str(self.spec.get("task_id") or "task")
        self.run_attempt_id = str(self.spec.get("run_attempt_id") or "attempt")
        self.stage = str(self.spec.get("stage") or "transcribe")
        self.dubbing = bool(self.spec.get("dubbing", False))
        self.scenario = str(self.spec.get("scenario") or "subtitle")
        self.stop_grace = float(self.spec.get("stop_grace", 5.0))
        self.checkpoints = CheckpointService(
            self.task_dir,
            run_attempt_id=self.run_attempt_id,
            stage=self.stage,
            dubbing=self.dubbing,
            scenario=self.scenario,
            config=_load_config(self.task_dir),
            inputs=_load_inputs(self.task_dir),
        )
        self.runner: Any = None
        self._paused_sent = False
        self._pause_generation = 0
        self._paused_message = ""
        self._pause_state_lock = threading.Lock()
        self._review_kind: str | None = None
        self._step_error: dict[str, Any] | None = None
        self._commands: queue.Queue[dict[str, Any]] = queue.Queue()
        self._watchdog_fired = threading.Event()
        self._finished = threading.Event()

    # ---- sideband ---------------------------------------------------------

    def _reader_loop(self) -> None:
        try:
            file = self.sideband.sock.makefile("r", encoding="utf-8", errors="replace")
            while True:
                line = file.readline(MAX_SIDEBAND_LINE_BYTES + 1)
                if line == "":
                    break
                if len(line) > MAX_SIDEBAND_LINE_BYTES and not line.endswith("\n"):
                    # Discard the rest of an oversized line without buffering it.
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
                    self._commands.put(payload)
        except OSError:
            pass
        finally:
            self.sideband.closed.set()
            self._watchdog_fired.set()
            self._on_parent_lost()

    def _terminate_own_tree(self) -> None:
        if hasattr(os, "getpgrp") and os.getpgrp() == os.getpid():
            try:
                os.killpg(os.getpid(), signal.SIGKILL)
                return
            except OSError:
                pass
        os._exit(137)

    def _on_parent_lost(self) -> None:
        """Sideband EOF means the parent died; stop our own process tree."""
        runner = self.runner
        try:
            if runner is not None:
                runner.stop()
        except Exception:
            pass
        deadline = time.monotonic() + self.stop_grace
        while time.monotonic() < deadline:
            if runner is None or not getattr(runner, "is_active", False):
                break
            time.sleep(0.05)
        self._terminate_own_tree()

    def _send(self, event: str, data: Mapping[str, Any] | None = None) -> None:
        self.sideband.send(event, data)

    # ---- pause notifications ----------------------------------------------

    @staticmethod
    def _review_kind_from_message(message: str) -> str | None:
        text = str(message or "").lower()
        if "terminology" in text or "术语" in text:
            return "terminology"
        if "translation" in text or "译文" in text:
            return "translation"
        try:
            messages = compat.review_messages()
        except Exception:
            return None
        if message and message == messages.get("REVIEW_TERMINOLOGY"):
            return "terminology"
        if message and message == messages.get("REVIEW_TRANSLATION"):
            return "translation"
        return None

    def _claim_paused_notification_locked(self) -> bool:
        with self._pause_state_lock:
            if self._paused_sent:
                return False
            self._paused_sent = True
            self._pause_generation += 1
            runner = self.runner
            self._paused_message = str(getattr(runner, "pause_message", "") or "")
            self._review_kind = self._review_kind_from_message(self._paused_message)
            return True

    def _send_paused_locked(self) -> None:
        with self._pause_state_lock:
            message = self._paused_message
            generation = self._pause_generation
            review_kind = self._review_kind
        self._send(
            "paused",
            {
                "pause_message": message,
                "checkpoint_type": "review" if review_kind else "manual",
                "pause_generation": generation,
                "step_index": getattr(self.runner, "current_step", -1),
            },
        )
        if review_kind:
            try:
                self.checkpoints.mark_review_waiting(review_kind)
            except Exception:
                pass

    def _consume_paused_for_resume_locked(self) -> int | None:
        with self._pause_state_lock:
            if not self._paused_sent:
                return None
            self._paused_sent = False
            self._paused_message = ""
            return self._pause_generation

    def _send_resumed(self, generation: int) -> None:
        self._send(
            "resumed",
            {
                "pause_generation": generation,
                "step_index": getattr(self.runner, "current_step", -1),
            },
        )

    def _install_pause_hooks(self) -> None:
        event = getattr(self.runner, "_pause_event", None)
        if isinstance(event, threading.Event):
            self.runner._pause_event = _ObservablePauseEvent(event, self)

    # ---- execution --------------------------------------------------------

    def _prepare(self):
        result = self.checkpoints.prepare()
        self._send("status", {"state": "recovered", **result.as_event()})
        if result.quarantined:
            quarantined = set(result.quarantined)
            if (
                "checkpoints/translate.json" in quarantined
                and "output/log/terminology.json" in quarantined
            ):
                try:
                    self.checkpoints.clear_review_state()
                except Exception:
                    pass
            self._send(
                "checkpoint",
                {
                    "kind": "quarantine",
                    "recovery_id": result.recovery_id,
                    "step_id": self.checkpoints.step_at(result.start_index).step_id
                    if self.checkpoints.step_at(result.start_index)
                    else None,
                    "paths": list(result.quarantined),
                    "message": f"已隔离 {len(result.quarantined)} 个损坏输出",
                },
            )
        return result

    def _step_body(
        self, index: int, spec: compat.ResolvedStep, func: Any
    ) -> dict[str, Any] | None:
        if not spec.skipped:
            self.checkpoints.before_step(spec)
        func()
        if not spec.skipped:
            self.checkpoints.refresh_config(_load_config(self.task_dir))
            manifest = self.checkpoints.after_step(spec)
            if spec.step_id == "translate":
                for kind in ("terminology", "translation"):
                    try:
                        self.checkpoints.mark_review_confirmed(kind)
                    except Exception:
                        pass
            return manifest
        return None

    def _wrapped_steps(
        self,
        steps: list[tuple[str, Any]],
        *,
        start_index: int = 0,
        total_steps: int | None = None,
    ) -> list[tuple[str, Any]]:
        specs = self.checkpoints.steps[start_index:]
        if len(steps) != len(specs):
            raise CheckpointError(
                "pipeline 步骤数与恢复描述不一致",
                extra={"pipeline": len(steps), "specs": len(specs)},
            )
        total = int(total_steps if total_steps is not None else len(steps))
        wrapped: list[tuple[str, Any]] = []
        for local_index, ((label, func), spec) in enumerate(zip(steps, specs, strict=True)):
            index = start_index + local_index

            def call(
                label: str = label,
                func: Any = func,
                index: int = index,
                spec: Any = spec,
            ) -> None:
                self._send(
                    "step_start",
                    {
                        "step_index": index,
                        "total_steps": total,
                        "label": label,
                        "progress": index / total if total else 0.0,
                        "stage": self.stage,
                        "step_id": spec.step_id,
                    },
                )
                try:
                    manifest = self._step_body(index, spec, func)
                    if manifest is not None:
                        self._send(
                            "checkpoint",
                            {
                                "kind": "published",
                                "message": f"{spec.step_id} 完成清单已发布",
                                "step_id": spec.step_id,
                                "manifest": self.checkpoints.checkpoint_path(
                                    spec.step_id
                                ).relative_to(self.task_dir).as_posix(),
                                "outputs": manifest.get("outputs", []),
                            },
                        )
                    self._send(
                        "step_end",
                        {
                            "step_index": index,
                            "total_steps": total,
                            "label": label,
                            "progress": (index + 1) / total if total else 1.0,
                            "stage": self.stage,
                            "step_id": spec.step_id,
                            "state": "ok",
                        },
                    )
                except CheckpointError as exc:
                    self._step_error = exc.as_event()
                    self._send("error", self._step_error)
                    raise
                except SystemExit as exc:
                    message = f"upstream exited with code {exc.code}"
                    self._step_error = {
                        "code": "WORKER_STEP_FAILED",
                        "message": message,
                        "step_id": spec.step_id,
                    }
                    self._send("error", self._step_error)
                    raise RuntimeError(message) from exc
                except BaseException as exc:
                    if self._step_error is None:
                        self._step_error = {
                            "code": "WORKER_STEP_FAILED",
                            "message": f"{type(exc).__name__}: {exc}",
                            "step_id": spec.step_id,
                        }
                    self._send("error", self._step_error)
                    raise

            wrapped.append((label, call))
        return wrapped

    def _handle_command(self, payload: Mapping[str, Any]) -> None:
        command = payload.get("command") or payload.get("event")
        runner = self.runner
        if runner is None:
            return
        if command == "pause":
            if runner.is_active and runner.state == "running":
                runner.pause("")
        elif command == "resume":
            if runner.state == "paused":
                runner.resume()
        elif command == "stop":
            runner.stop()
        elif command == "resize_pty":
            return

    def _final_state(self) -> str:
        runner = self.runner
        if runner is None:
            return "error"
        return {
            "completed": "completed",
            "stopped": "stopped",
            "error": "error",
        }.get(runner.state, "error")

    def run(self) -> int:
        recovery = self._prepare()
        all_steps = compat.get_steps(self.stage, self.dubbing)
        start_index = min(recovery.start_index, len(all_steps))
        steps = all_steps[start_index:]
        if not steps:
            artifacts = self._artifacts()
            self._send("artifacts_changed", {"paths": artifacts})
            self._send("completed", {"state": "completed", "reused": True})
            return 0
        wrapped = self._wrapped_steps(
            steps, start_index=start_index, total_steps=len(all_steps)
        )
        runner_class = compat.task_runner_class()
        self.runner = runner_class()
        self._install_pause_hooks()
        reader = threading.Thread(target=self._reader_loop, daemon=True)
        reader.start()
        try:
            self.runner.start(wrapped)
            while not self.runner.is_done:
                while True:
                    try:
                        payload = self._commands.get_nowait()
                    except queue.Empty:
                        break
                    self._handle_command(payload)
                thread = getattr(self.runner, "_thread", None)
                if thread is not None and not thread.is_alive() and not self.runner.is_done:
                    self._step_error = {
                        "code": "WORKER_STEP_FAILED",
                        "message": "TaskRunner 执行线程意外退出",
                    }
                    break
                time.sleep(0.02)
        except BaseException as exc:
            if self._step_error is None:
                self._step_error = {
                    "code": "WORKER_FAILED",
                    "message": f"{type(exc).__name__}: {exc}",
                }
            self._send("error", self._step_error)
        finally:
            if self._watchdog_fired.is_set():
                self._terminate_own_tree()
            state = self._final_state()
            self._send("artifacts_changed", {"paths": self._artifacts()})
            if state == "completed":
                self._send("completed", {"state": "completed"})
            elif state == "stopped":
                self._send("stopped", {"state": "stopped"})
            elif self._step_error is not None:
                self._send("error", self._step_error)
            else:
                self._send(
                    "error",
                    {
                        "code": "PIPELINE_FAILED",
                        "message": getattr(self.runner, "error_msg", "") or "pipeline failed",
                    },
                )
            self._finished.set()
        return 0 if self._final_state() == "completed" else 1

    def _artifacts(self) -> list[str]:
        artifacts: list[str] = []
        for path in sorted((self.task_dir / "output").rglob("*")):
            if path.is_file() and not path.is_symlink():
                artifacts.append(path.relative_to(self.task_dir).as_posix())
        return artifacts


def main(argv: list[str] | None = None) -> int:
    spec_path = os.environ.get("VL_WORKER_SPEC")
    if not spec_path:
        print("VL_WORKER_SPEC is required", file=sys.stderr)
        return 2
    fd_text = os.environ.get("VL_SIDEBAND_FD")
    if not fd_text:
        print("VL_SIDEBAND_FD is required", file=sys.stderr)
        return 2
    try:
        sock = socket.socket(fileno=int(fd_text))
    except OSError as exc:
        print(f"sideband socket failed: {exc}", file=sys.stderr)
        return 2
    os.set_inheritable(sock.fileno(), False)
    os.environ.pop("VL_SIDEBAND_FD", None)
    os.environ.pop("VL_WORKER_SPEC", None)
    spec = _load_spec(spec_path)
    os.chdir(Path(str(spec["task_dir"])).resolve())
    worker = Worker(spec, _Sideband(sock))
    try:
        return worker.run()
    except CheckpointError as exc:
        worker._send("error", exc.as_event())
        return 1
    except BaseException as exc:  # pragma: no cover - crash diagnostics
        worker._send(
            "error",
            {
                "code": "WORKER_CRASH",
                "message": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            },
        )
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
