"""Task execution slots, real pause acknowledgement and the end barrier (T1-4).

One :class:`TaskExecutor` owns the node-wide execution semaphore and every
live :class:`~vl_server.pty_runner.PTYRunner`.  Input preparation and pipeline
execution are serialized per task through :class:`TaskOperationLocks`; a
worker is only started after ``input_state=ready`` and a free slot.

``remote_revision`` is owned here: the runner asks the store for the next
revision before a ``status`` frame is persisted, so the SSE frame and the
persisted ``TaskStatusOut`` never disagree.  The final ``TaskStatusOut`` is
persisted from the runner's ``on_final`` hook *before* ``end`` is written.
"""

from __future__ import annotations

import os
import shutil
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from . import compat, schemas
from .artifacts_meta import artifact_entries
from .auth import VlApiError
from .locks import TaskBusy, TaskOperationLocks
from .log_hub import Frame, LogHub
from .pty_runner import PTYRunner
from .settings import ServerSettings, collect_config_secrets, redact_secrets
from .task_store import (
    ACTIVE_ATTEMPT_STATES,
    ACTIVE_STATES,
    TaskStore,
    _deep_merge,
    capture_worker_identity,
    validate_config_override,
)
from .upload_service import UploadService

FINAL_STATES = frozenset(
    {
        schemas.TaskState.COMPLETED.value,
        schemas.TaskState.STOPPED.value,
        schemas.TaskState.ERROR.value,
        schemas.TaskState.INTERRUPTED.value,
    }
)
_TASK_STATES = frozenset(item.value for item in schemas.TaskState)
_PAUSE_STATES = frozenset(item.value for item in schemas.PauseState)


@dataclass
class _ActiveRun:
    task_id: str
    attempt_id: str
    runner: PTYRunner
    hub: LogHub
    subscriber: Callable[[Frame], None]
    thread: threading.Thread | None = None
    started_at: float = 0.0
    slot_released: bool = False
    control_lock: threading.Lock = field(default_factory=threading.Lock)
    started: bool = False
    cancelled_before_start: bool = False
    pending_kill: bool = False
    pending_stop: bool = False
    pending_pause: bool = False


def _conflict(message: str, **extra: Any) -> VlApiError:
    return VlApiError(schemas.ErrorCode.REMOTE_STATE_CONFLICT, message, extra=dict(extra))


class TaskExecutor:
    """Starts, controls and reconciles pipeline workers."""

    def __init__(
        self,
        store: TaskStore,
        settings: ServerSettings,
        uploads: UploadService,
        *,
        locks: TaskOperationLocks | None = None,
        secrets: Iterable[str] = (),
        hub_factory: Callable[[Path], LogHub] | None = None,
        runner_factory: Callable[..., PTYRunner] | None = None,
        python: str | None = None,
        repo_root: str | os.PathLike[str] | None = None,
        worker_module: str = "vl_server.worker",
        stop_grace: float = 15.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.store = store
        self.settings = settings
        self.uploads = uploads
        self.locks = locks or uploads.locks
        self.secrets = tuple(str(item) for item in secrets if item)
        self.hub_factory = hub_factory
        self.runner_factory = runner_factory
        self.python = python
        self.repo_root = repo_root
        self.worker_module = worker_module
        self.stop_grace = float(stop_grace)
        self.clock = clock or time.time
        self._slots = threading.BoundedSemaphore(max(1, settings.max_concurrent_workers))
        self._guard = threading.Lock()
        self._runs: dict[str, _ActiveRun] = {}
        self._closing = False

    # ---- helpers -----------------------------------------------------------

    @contextmanager
    def _task_lock(self, task_id: str, *, wait: bool = False) -> Iterator[None]:
        try:
            with self.locks.acquire(task_id, blocking=wait):
                yield
        except TaskBusy:
            raise VlApiError(
                schemas.ErrorCode.NODE_BUSY,
                "任务已有输入或执行操作正在进行",
                retryable=True,
                extra={"task_id": task_id},
            ) from None

    def active_workers(self) -> int:
        with self._guard:
            return len(self._runs)

    def update_secrets(self, secrets: Iterable[str]) -> None:
        self.secrets = tuple(str(item) for item in secrets if item)

    def run_of(self, task_id: str) -> _ActiveRun | None:
        with self._guard:
            return self._runs.get(task_id)

    def _log_hub(self, task_id: str) -> LogHub:
        task_dir = self.store.task_dir(task_id)
        if self.hub_factory is not None:
            return self.hub_factory(task_dir)
        return LogHub(task_dir, secrets=self.secrets)

    def _new_runner(self, task_id: str, attempt_id: str, request: schemas.RunTaskRequest, hub: LogHub) -> PTYRunner:
        task_dir = self.store.task_dir(task_id)
        manifest = self.uploads.read_manifest(task_id) or {}
        media_type = str(manifest.get("type") or "video")
        if media_type == "subtitle":
            scenario = "subtitle"
        elif manifest.get("subtitle"):
            scenario = f"{media_type}+srt"
        else:
            scenario = media_type
        spec = {
            "task_dir": str(task_dir),
            "task_id": task_id,
            "run_attempt_id": attempt_id,
            "stage": request.stage,
            "dubbing": bool(request.dubbing),
            "scenario": scenario,
            "stop_grace": self.stop_grace,
        }
        factory = self.runner_factory or PTYRunner
        return factory(
            task_dir,
            log_hub=hub,
            spec=spec,
            stop_grace=self.stop_grace,
            python=self.python,
            repo_root=self.repo_root,
            worker_module=self.worker_module,
            revision_source=lambda: self.store.next_revision(task_id),
            on_final=lambda state, artifacts, error: self._finalize(
                task_id, attempt_id, state, artifacts=artifacts, error=error
            ),
        )

    def _read_config(self, task_id: str) -> dict[str, Any]:
        path = self.store.task_dir(task_id) / "config.yaml"
        if not path.exists():
            return {}
        try:
            return compat.parse_config_text(path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _secrets_for_task(self, task_id: str) -> tuple[str, ...]:
        """Global secrets plus this task's own ``config.yaml`` credentials (S4)."""
        try:
            task_dir = self.store.task_dir(task_id)
        except Exception:
            return self.secrets
        return self.secrets + collect_config_secrets(task_dir / "config.yaml")

    def _validate_stage(
        self,
        task_id: str,
        manifest: Mapping[str, Any],
        request: schemas.RunTaskRequest,
        *,
        effective_config: Mapping[str, Any] | None = None,
    ) -> None:
        kind = str(manifest.get("type") or "")
        if kind in {"audio", "subtitle"}:
            if request.dubbing or request.stage == "dubbing":
                raise VlApiError(
                    schemas.ErrorCode.CAPABILITY_NOT_SUPPORTED,
                    "纯音频/纯 SRT 输入不支持配音",
                    extra={"field": "dubbing"},
                )
            if request.stage not in {"transcribe", "subtitles"}:
                raise VlApiError(
                    schemas.ErrorCode.CAPABILITY_NOT_SUPPORTED,
                    "纯音频/纯 SRT 输入只允许 transcribe 或 subtitles",
                    extra={"field": "stage"},
                )
        config = (
            effective_config
            if effective_config is not None
            else self._read_config(task_id)
        )
        if kind == "audio" and bool(config.get("burn_subtitles")):
            raise VlApiError(
                schemas.ErrorCode.CAPABILITY_NOT_SUPPORTED,
                "纯音频输入不支持烧录字幕，请先关闭 burn_subtitles",
                extra={"field": "config.burn_subtitles"},
            )

    def _effective_config(
        self, task_id: str, patch: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Merge ``config_patch`` in memory without touching ``config.yaml``."""
        if patch:
            validate_config_override(patch)
        config = _deep_merge(self._read_config(task_id), dict(patch or {}))
        config["model_dir"] = str(self.store.model_dir)
        return config

    def _apply_config_patch(self, task_id: str, patch: Mapping[str, Any]) -> None:
        if not patch:
            return
        validate_config_override(patch)
        from .task_store import render_task_config

        path = self.store.task_dir(task_id) / "config.yaml"
        if path.is_symlink():
            raise ValueError("任务 config.yaml 不允许为符号链接")
        current = path.read_text(encoding="utf-8") if path.exists() else ""
        merged_patch = dict(patch)
        # Keep ``model_dir`` pinned to the server's absolute cache path.
        merged_patch["model_dir"] = str(self.store.model_dir)
        rendered = render_task_config(current, merged_patch)
        temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(temporary, flags, 0o600)
        try:
            if hasattr(os, "fchmod"):
                os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(rendered)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def _reset_workspace(self, task_id: str) -> None:
        """``from_scratch``: quarantine generated files, keep every input."""
        task_dir = self.store.task_dir(task_id)
        output = task_dir / "output"
        output_resolved = output.resolve()
        manifest = self.uploads.read_manifest(task_id) or {}
        protected_paths: set[Path] = {
            (output / "input").resolve(),
            (output / "input_manifest.json").resolve(),
        }
        for key in ("path", "subtitle"):
            value = manifest.get(key)
            if not isinstance(value, str) or not value:
                continue
            raw = task_dir / value
            if raw.is_symlink():
                continue
            try:
                resolved = raw.resolve()
            except OSError:
                continue
            if resolved.is_relative_to(output_resolved):
                protected_paths.add(resolved)
        protected_ancestors: set[Path] = set()
        for path in protected_paths:
            parent = path.parent
            while parent != output_resolved and parent.is_relative_to(output_resolved):
                protected_ancestors.add(parent)
                parent = parent.parent

        label = f"reset-{int(self.clock())}-{uuid.uuid4().hex[:8]}"
        target = task_dir / "checkpoints" / "quarantine" / label
        (target / "output").mkdir(parents=True, exist_ok=True, mode=0o700)

        def _quarantine_dir(src_dir: Path, dst_dir: Path) -> None:
            for entry in list(src_dir.iterdir()):
                if entry.is_symlink():
                    continue
                try:
                    resolved = entry.resolve()
                except OSError:
                    continue
                if resolved in protected_paths:
                    continue
                if entry.is_dir() and resolved in protected_ancestors:
                    _quarantine_dir(entry, dst_dir / entry.name)
                    continue
                try:
                    dst_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
                    shutil.move(str(entry), str(dst_dir / entry.name))
                except OSError:
                    continue

        _quarantine_dir(output, target / "output")
        (target / "checkpoints").mkdir(parents=True, exist_ok=True, mode=0o700)
        for entry in list((task_dir / "checkpoints").glob("*.json")):
            if entry.is_file() and not entry.is_symlink():
                try:
                    shutil.move(str(entry), str(target / "checkpoints" / entry.name))
                except OSError:
                    continue
        snapshots = task_dir / "checkpoints" / "snapshots"
        if snapshots.is_dir() and not snapshots.is_symlink():
            try:
                shutil.move(str(snapshots), str(target / "snapshots"))
            except OSError:
                pass

    # ---- start -------------------------------------------------------------

    def start_run(
        self, task_id: str, request: schemas.RunTaskRequest
    ) -> tuple[schemas.RunTaskResponse, bool]:
        if not schemas.verify_request_hash(request, schemas.RunTaskRequest):
            raise VlApiError(
                schemas.ErrorCode.IDEMPOTENCY_CONFLICT,
                "request_hash 与服务端规范化请求摘要不一致",
            )
        with self._task_lock(task_id):
            meta = self.store.get(task_id)
            existing = self.store.find_attempt(meta, request.run_attempt_id)
            if existing is not None:
                if existing.get("request_hash") != request.request_hash:
                    raise VlApiError(
                        schemas.ErrorCode.IDEMPOTENCY_CONFLICT,
                        "同一 run_attempt_id 的请求摘要不同",
                        extra={"run_attempt_id": request.run_attempt_id},
                    )
                return (
                    schemas.RunTaskResponse(
                        task_id=task_id,
                        run_attempt_id=request.run_attempt_id,
                        state=schemas.TaskState(existing.get("state", "running")),
                        remote_revision=int(meta["remote_revision"]),
                        idempotent_replay=True,
                    ),
                    True,
                )
            if self._closing:
                raise VlApiError(
                    schemas.ErrorCode.NODE_BUSY,
                    "服务正在关闭",
                    retryable=True,
                )
            if self.run_of(task_id) is not None:
                raise _conflict(
                    "上一 attempt 的事件流与清理尚未完成",
                    task_id=task_id,
                )
            if meta["state"] in ACTIVE_STATES or meta.get("worker") is not None:
                raise _conflict(
                    "任务仍在执行，必须先停止并确认退出",
                    task_id=task_id,
                    state=meta["state"],
                )
            previous_id = meta.get("active_run_attempt_id")
            if previous_id:
                previous = self.store.find_attempt(meta, str(previous_id))
                if previous is not None and previous.get("state") in ACTIVE_ATTEMPT_STATES:
                    raise _conflict(
                        "上一 attempt 尚未到达终态",
                        run_attempt_id=previous_id,
                        state=previous.get("state"),
                    )
            lock_reason = self.store.execution_lock_reason()
            if lock_reason:
                raise VlApiError(
                    schemas.ErrorCode.NODE_BUSY,
                    f"节点执行槽已锁定：{lock_reason}",
                    retryable=True,
                )
            if not self._slots.acquire(blocking=False):
                raise VlApiError(
                    schemas.ErrorCode.NODE_BUSY,
                    "节点执行槽已满",
                    retryable=True,
                    extra={
                        "active_workers": self.active_workers(),
                        "max_concurrent_workers": self.settings.max_concurrent_workers,
                    },
                )
            try:
                manifest = self.uploads.assert_ready_for_run(task_id)
                effective_config = self._effective_config(
                    task_id, request.config_patch
                )
                self._validate_stage(
                    task_id,
                    manifest,
                    request,
                    effective_config=effective_config,
                )
                # Only after validation succeeds may the patch touch disk (R19).
                self._apply_config_patch(task_id, request.config_patch)
                if request.from_scratch:
                    self._reset_workspace(task_id)
                attempt = {
                    "run_attempt_id": request.run_attempt_id,
                    "request_hash": request.request_hash,
                    "stage": request.stage,
                    "dubbing": bool(request.dubbing),
                    "from_scratch": bool(request.from_scratch),
                    "state": schemas.TaskState.RUNNING.value,
                    "created_at": float(self.clock()),
                    "finished_at": None,
                    "error": None,
                }
                # One atomic write owns both the attempt and the task state (R18).
                meta = self.store.start_run_attempt(task_id, attempt)
                hub = self._log_hub(task_id)
                subscriber = self._make_subscriber(task_id, request.run_attempt_id)
                hub.add_subscriber(subscriber)
                runner = self._new_runner(task_id, request.run_attempt_id, request, hub)
                run = _ActiveRun(
                    task_id=task_id,
                    attempt_id=request.run_attempt_id,
                    runner=runner,
                    hub=hub,
                    subscriber=subscriber,
                    started_at=float(self.clock()),
                )
                run.thread = threading.Thread(
                    target=self._run_worker,
                    args=(run,),
                    name=f"vl-worker-{task_id[:8]}-{request.run_attempt_id[:8]}",
                    daemon=True,
                )
                with self._guard:
                    self._runs[task_id] = run
            except BaseException:
                self._slots.release()
                raise
            run.thread.start()
            return (
                schemas.RunTaskResponse(
                    task_id=task_id,
                    run_attempt_id=request.run_attempt_id,
                    state=schemas.TaskState.RUNNING,
                    remote_revision=int(meta["remote_revision"]),
                    idempotent_replay=False,
                ),
                False,
            )

    def _emit_terminal_and_end(self, run: _ActiveRun, state: str) -> None:
        """Publish a terminal status and the ``end`` barrier after persistence."""
        try:
            meta = self.store.get(run.task_id)
        except Exception:
            meta = {}
        revision = int(meta.get("remote_revision") or 0)
        try:
            run.hub.append(
                "status",
                {
                    "state": state,
                    "active": False,
                    "remote_revision": revision,
                    "pause_state": schemas.PauseState.NONE.value,
                    "progress": 1.0 if state == "completed" else 0.0,
                    "error": meta.get("error"),
                    "artifacts": list(meta.get("artifacts") or []),
                },
                run_attempt_id=run.attempt_id,
            )
        except Exception:
            pass
        try:
            run.hub.end_attempt(run.attempt_id, state)
        except Exception:
            pass

    def _run_worker(self, run: _ActiveRun) -> None:
        persistence_failed = False
        try:
            with run.control_lock:
                cancel_before_start = run.pending_kill or run.pending_stop
                if cancel_before_start:
                    run.cancelled_before_start = True
            if cancel_before_start:
                # R20: a kill/stop that arrived before the child existed must
                # converge without ever starting the pipeline.
                self._finalize(
                    run.task_id,
                    run.attempt_id,
                    schemas.TaskState.STOPPED.value,
                    artifacts=[],
                )
                self._emit_terminal_and_end(run, schemas.TaskState.STOPPED.value)
                return
            run.runner.start()
            proc = getattr(run.runner, "_proc", None)
            if proc is not None:
                self.store.set_worker(
                    run.task_id, capture_worker_identity(proc.pid, clock=self.clock)
                )
            with run.control_lock:
                run.started = True
                pending_kill = run.pending_kill
                pending_stop = run.pending_stop
                pending_pause = run.pending_pause
                run.pending_kill = False
                run.pending_stop = False
                run.pending_pause = False
            if pending_kill:
                run.runner.kill()
            elif pending_stop:
                run.runner.stop()
            elif pending_pause:
                run.runner.pause()
            result = run.runner.wait()
            meta = self.store.get(run.task_id)
            attempt = self.store.find_attempt(meta, run.attempt_id)
            if attempt is not None and attempt.get("state") in ACTIVE_ATTEMPT_STATES:
                self._finalize(
                    run.task_id,
                    run.attempt_id,
                    str(result.state),
                    artifacts=list(run.runner._artifacts),
                    error=result.error_detail,
                )
                self._emit_terminal_and_end(run, str(result.state))
        except BaseException as exc:  # noqa: BLE001 - persisted as worker error
            try:
                self._finalize(
                    run.task_id,
                    run.attempt_id,
                    schemas.TaskState.ERROR.value,
                    error={
                        "code": "WORKER_FAILED",
                        "message": redact_secrets(
                            f"{type(exc).__name__}: {exc}",
                            self._secrets_for_task(run.task_id),
                        ),
                        "retryable": False,
                        "extra": {},
                    },
                )
                self._emit_terminal_and_end(run, schemas.TaskState.ERROR.value)
            except BaseException:
                # R22: never publish ``end`` before the terminal state is
                # durable; keep the execution constraint and recover on restart.
                persistence_failed = True
                try:
                    self.store.lock_execution(
                        f"任务 {run.task_id} 终态持久化失败，需重启恢复"
                    )
                except Exception:
                    pass
        finally:
            try:
                run.hub.remove_subscriber(run.subscriber)
            except Exception:
                pass
            with self._guard:
                if self._runs.get(run.task_id) is run:
                    self._runs.pop(run.task_id, None)
            if not persistence_failed:
                self._release_slot(run)

    def _release_slot(self, run: _ActiveRun) -> None:
        if run.slot_released:
            return
        run.slot_released = True
        try:
            self._slots.release()
        except ValueError:
            pass

    def _finalize(
        self,
        task_id: str,
        attempt_id: str,
        final_state: str,
        *,
        artifacts: Iterable[str | Mapping[str, Any]] | None = None,
        error: Mapping[str, Any] | None = None,
    ) -> None:
        if final_state not in FINAL_STATES:
            final_state = schemas.TaskState.ERROR.value
        normalized_error = schemas.normalize_error_detail(error)
        if normalized_error is not None:
            normalized_error = dict(normalized_error)
            normalized_error["message"] = redact_secrets(
                str(normalized_error.get("message") or ""), self._secrets_for_task(task_id)
            )
        with self._task_lock(task_id, wait=True):
            now = float(self.clock())
            task_dir = self.store.task_dir(task_id)
            fields: dict[str, Any] = {
                "state": final_state,
                "pause_state": schemas.PauseState.NONE.value,
                "pause_kind": None,
                "pause_message": None,
                "worker": None,
                "finished_at": now,
            }
            if artifacts is not None:
                fields["artifacts"] = artifact_entries(task_dir, artifacts)
            if normalized_error is not None:
                fields["error"] = normalized_error

            class _AlreadyFinal(Exception):
                pass

            def mutate(meta: dict[str, Any]) -> dict[str, Any]:
                attempt = self.store.find_attempt(meta, attempt_id)
                if attempt is None or attempt.get("state") not in ACTIVE_ATTEMPT_STATES:
                    raise _AlreadyFinal
                attempt["state"] = final_state
                attempt["finished_at"] = now
                if normalized_error is not None:
                    attempt["error"] = normalized_error
                return meta

            try:
                self.store.update(task_id, mutate, **fields)
            except _AlreadyFinal:
                return

    # ---- status mirroring --------------------------------------------------

    def _make_subscriber(
        self, task_id: str, attempt_id: str
    ) -> Callable[[Frame], None]:
        class _Skip(Exception):
            pass

        def _update(
            apply: Callable[[dict[str, Any]], None],
            *,
            revision: int | None = None,
        ) -> None:
            def mutate(meta: dict[str, Any]) -> dict[str, Any]:
                if meta.get("active_run_attempt_id") != attempt_id:
                    raise _Skip
                attempt = self.store.find_attempt(meta, attempt_id)
                if attempt is None or attempt.get("state") not in ACTIVE_ATTEMPT_STATES:
                    raise _Skip
                apply(meta)
                return meta

            try:
                self.store.update(task_id, mutate, revision=revision)
            except _Skip:
                return

        def _mirror(frame: Frame) -> None:
            try:
                data = frame.data
                # R25: a subscriber is bound to exactly one attempt.
                if data.get("run_attempt_id") != attempt_id:
                    return
                if frame.event == "status":
                    state = data.get("state")
                    pause_state = data.get("pause_state")
                    error_present = "error" in data and (
                        data["error"] is None or isinstance(data["error"], Mapping)
                    )
                    raw_artifacts = (
                        data.get("artifacts")
                        if isinstance(data.get("artifacts"), list)
                        else None
                    )
                    revision = data.get("remote_revision")
                    revision = int(revision) if isinstance(revision, int) else None
                    if (
                        revision is None
                        and state not in _TASK_STATES
                        and pause_state not in _PAUSE_STATES
                        and not error_present
                        and raw_artifacts is None
                    ):
                        return

                    def apply(meta: dict[str, Any]) -> None:
                        if state in _TASK_STATES and state not in FINAL_STATES:
                            meta["state"] = state
                        if pause_state in _PAUSE_STATES:
                            # R21: a lagging ``requested`` frame must never
                            # downgrade a confirmed ``paused``/``review``.
                            if not (
                                pause_state == "requested"
                                and meta.get("pause_state")
                                in {
                                    schemas.PauseState.PAUSED.value,
                                    schemas.PauseState.REVIEW.value,
                                }
                            ):
                                meta["pause_state"] = pause_state
                        if error_present:
                            meta["error"] = data["error"]
                        if raw_artifacts is not None:
                            meta["artifacts"] = artifact_entries(
                                self.store.task_dir(task_id), raw_artifacts
                            )

                    _update(apply, revision=revision)
                elif frame.event == "step":
                    total = int(data.get("total_steps") or 0)
                    if total >= 1:
                        step = {
                            "step_index": max(0, int(data.get("step_index") or 0)),
                            "total_steps": total,
                            "label": str(data.get("label") or ""),
                            "progress": min(
                                1.0, max(0.0, float(data.get("progress") or 0.0))
                            ),
                        }

                        def apply_step(meta: dict[str, Any], step=step) -> None:
                            meta["step"] = step

                        _update(apply_step)
                elif frame.event == "checkpoint":
                    kind = data.get("kind")
                    if kind in {"terminology", "translation"}:
                        message = str(data.get("message") or "")

                        def apply_checkpoint(
                            meta: dict[str, Any], kind=kind, message=message
                        ) -> None:
                            meta["pause_kind"] = kind
                            meta["pause_message"] = message

                        _update(apply_checkpoint)
            except Exception:
                pass

        return _mirror

    # ---- controls ----------------------------------------------------------

    def _control_response(self, task_id: str, meta: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "task_id": task_id,
            "state": meta.get("state"),
            "pause_state": meta.get("pause_state"),
            "remote_revision": meta["remote_revision"],
        }

    def _require_run(self, task_id: str, action: str) -> _ActiveRun:
        run = self.run_of(task_id)
        if run is None:
            raise _conflict(f"任务没有活跃 Worker，无法{action}", task_id=task_id)
        return run

    def pause(self, task_id: str) -> dict[str, Any]:
        with self._task_lock(task_id):
            meta = self.store.get(task_id)
            run = self._require_run(task_id, "暂停")
            if meta["state"] not in {
                schemas.TaskState.RUNNING.value,
                schemas.TaskState.PAUSED.value,
            }:
                raise _conflict("当前状态不允许暂停", task_id=task_id, state=meta["state"])
            if run.runner.state == "paused" or meta.get("pause_state") in {
                schemas.PauseState.PAUSED.value,
                schemas.PauseState.REVIEW.value,
            }:
                return self._control_response(task_id, meta)

            def request_pause(current: dict[str, Any]) -> dict[str, Any]:
                if (
                    current["state"] == schemas.TaskState.RUNNING.value
                    and current.get("pause_state") == schemas.PauseState.NONE.value
                ):
                    current["pause_state"] = schemas.PauseState.REQUESTED.value
                return current

            meta = self.store.update(task_id, request_pause)
            try:
                with run.control_lock:
                    started = run.started
                    if not started:
                        run.pending_pause = True
                if started:
                    run.runner.pause()
            except Exception:
                def rollback(current: dict[str, Any]) -> dict[str, Any]:
                    if current.get("pause_state") == schemas.PauseState.REQUESTED.value:
                        current["pause_state"] = schemas.PauseState.NONE.value
                    return current

                try:
                    self.store.update(task_id, rollback)
                except Exception:
                    pass
                raise
            return self._control_response(task_id, self.store.get(task_id))

    def resume(self, task_id: str) -> dict[str, Any]:
        with self._task_lock(task_id):
            meta = self.store.get(task_id)
            run = self._require_run(task_id, "恢复")
            if meta["state"] != schemas.TaskState.PAUSED.value and run.runner.state != "paused":
                raise _conflict("任务未处于暂停状态", task_id=task_id, state=meta["state"])
            run.runner.resume()
            return self._control_response(task_id, meta)

    def stop(self, task_id: str) -> dict[str, Any]:
        with self._task_lock(task_id):
            meta = self.store.get(task_id)
            run = self.run_of(task_id)
            if run is None:
                if meta["state"] in ACTIVE_STATES:
                    raise _conflict("任务状态活跃但没有本机 Worker", task_id=task_id)
                return self._control_response(task_id, meta)
            with run.control_lock:
                started = run.started
                if not started:
                    run.pending_stop = True
            meta = self.store.update(task_id, state=schemas.TaskState.STOPPING.value)
            if started:
                run.runner.stop()
            return self._control_response(task_id, meta)

    def kill(self, task_id: str) -> dict[str, Any]:
        with self._task_lock(task_id):
            meta = self.store.get(task_id)
            run = self.run_of(task_id)
            if run is None:
                if meta["state"] in ACTIVE_STATES:
                    attempt_id = str(meta.get("active_run_attempt_id") or "")
                    if attempt_id:
                        self._finalize(
                            task_id, attempt_id, schemas.TaskState.INTERRUPTED.value
                        )
                    else:
                        self.store.update(
                            task_id,
                            state=schemas.TaskState.INTERRUPTED.value,
                            pause_state=schemas.PauseState.NONE.value,
                            worker=None,
                            finished_at=float(self.clock()),
                        )
                    meta = self.store.get(task_id)
                return self._control_response(task_id, meta)
            with run.control_lock:
                started = run.started
                if not started:
                    run.pending_kill = True
            meta = self.store.update(task_id, state=schemas.TaskState.STOPPING.value)
            if started:
                run.runner.kill()
            return self._control_response(task_id, meta)

    # ---- shutdown ----------------------------------------------------------

    def shutdown(self, grace: float = 5.0) -> None:
        with self._guard:
            self._closing = True
            runs = list(self._runs.values())
        for run in runs:
            with run.control_lock:
                started = run.started
                if not started:
                    run.pending_stop = True
            if started:
                try:
                    run.runner.stop()
                except Exception:
                    pass
        deadline = time.monotonic() + max(0.0, grace)
        for run in runs:
            if run.thread is not None:
                run.thread.join(timeout=max(0.0, deadline - time.monotonic()))
        for run in runs:
            if run.thread is not None and run.thread.is_alive():
                run.runner.kill()
        for run in runs:
            if run.thread is not None:
                run.thread.join(timeout=5.0)
        self.store.recover_on_startup(secrets=self.secrets)


__all__ = ["FINAL_STATES", "TaskExecutor", "artifact_entries"]
