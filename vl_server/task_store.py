"""Durable logical tasks, run attempts and input operations (T1-2).

Every task owns one physically isolated workspace below ``<data_dir>/tasks``.
``meta.json`` is the single source of truth and is always replaced atomically;
``remote_revision`` increases with every persisted state change so a late
callback can never overwrite a newer state.

The module is standard-library only at import time (``ruamel.yaml`` and
``openpyxl`` are imported lazily), so importing it never loads ``core.*``.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import schemas
from .auth import VlApiError
from .log_hub import LogHub
from .settings import UUID_RE, _atomic_write_json, enforce_private_permissions

META_FILE = "meta.json"
TASKS_DIRNAME = "tasks"
NODE_STATE_FILE = "node_state.json"
META_SCHEMA_VERSION = 1

#: Task states that own an execution slot (or an archive worker).
ACTIVE_STATES = frozenset(
    {
        schemas.TaskState.RUNNING.value,
        schemas.TaskState.PAUSED.value,
        schemas.TaskState.STOPPING.value,
        schemas.TaskState.ARCHIVING.value,
    }
)
#: Run attempt states that are still considered active.
ACTIVE_ATTEMPT_STATES = frozenset(
    {
        schemas.TaskState.RUNNING.value,
        schemas.TaskState.PAUSED.value,
        schemas.TaskState.STOPPING.value,
    }
)
TERMINAL_STATES = frozenset(
    {
        schemas.TaskState.STOPPED.value,
        schemas.TaskState.COMPLETED.value,
        schemas.TaskState.ERROR.value,
        schemas.TaskState.INTERRUPTED.value,
        schemas.TaskState.ARCHIVED.value,
    }
)
INPUT_STATES = frozenset(item.value for item in schemas.InputState)

_WINDOWS_RESERVED = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)
_ILLEGAL_SEGMENT = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]')
_MAX_SEGMENT_BYTES = 180

#: Strict business-only whitelist for ``config_override``/``config_patch`` (S1).
#: Anything outside these leaf paths — ``model_dir``, ``youtube.*``, ``api.*``,
#: ``*.api_key``/``*.base_url``, ``whisper.audiocpp_url``, ``whisper.qwen_engine``,
#: ``*path*`` or ``*proxy*`` — is rejected with ``422 CAPABILITY_NOT_SUPPORTED``.
ALLOWED_TASK_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "target_language",
        "display_language",
        "burn_subtitles",
        "burn_mode",
        "max_split_length",
        "min_subtitle_duration",
        "min_trim_duration",
        "tolerance",
        "pause_before_translate",
        "pause_after_translate",
        "demucs",
        "resolution",
        "tts_method",
        "ffmpeg_gpu",
        "max_workers",
        "summary_length",
        "reflect_translate",
        "source_language",
        "whisper.language",
        "whisper.runtime",
        "whisper.model",
        "whisper.backend",
        "whisper.detected_language",
        "subtitle.max_length",
        "subtitle.target_multiplier",
        "speed_factor.min",
        "speed_factor.accept",
        "speed_factor.max",
        "edge_tts.voice",
        "openai_tts.voice",
        "openai_tts.model",
        "fish_audio.character",
        "fish_audio.character_id_dict",
        "sf_fish_tts.mode",
        "sf_fish_tts.voice",
        "sf_cosyvoice2.mode",
        "sf_cosyvoice2.voice",
        "f5tts.refer_mode",
        "gpt_sovits.character",
        "gpt_sovits.refer_mode",
        "azure_tts.voice",
    }
)

_ALLOWED_CONFIG_PREFIXES: frozenset[str] = frozenset(
    {
        "whisper",
        "subtitle",
        "subtitle.style",
        "subtitle.style.source",
        "subtitle.style.translation",
        "speed_factor",
        "edge_tts",
        "openai_tts",
        "fish_audio",
        "sf_fish_tts",
        "sf_cosyvoice2",
        "f5tts",
        "gpt_sovits",
        "azure_tts",
    }
)

#: Style leaves may only change typesetting, never a path or a command.
ALLOWED_SUBTITLE_STYLE_KEYS: frozenset[str] = frozenset(
    {
        "font_name",
        "font_size",
        "font_color",
        "outline_color",
        "outline_width",
        "back_color",
        "margin_v",
    }
)

_STYLE_PREFIXES = ("subtitle.style.source", "subtitle.style.translation")

#: Business leaves that are themselves name -> value mappings (no nesting).
_ALLOWED_MAPPING_LEAVES: frozenset[str] = frozenset({"fish_audio.character_id_dict"})


def _config_not_supported(dotted_key: str) -> VlApiError:
    return VlApiError(
        schemas.ErrorCode.CAPABILITY_NOT_SUPPORTED,
        f"不允许在任务覆盖中修改配置项：{dotted_key}",
        status_code=422,
        extra={"field": f"config.{dotted_key}"},
    )


def _validate_config_node(node: Any, prefix: str) -> None:
    if not isinstance(node, Mapping):
        raise _config_not_supported(prefix or "<root>")
    for key, value in node.items():
        if not isinstance(key, str):
            raise _config_not_supported(f"{prefix}.{key}" if prefix else str(key))
        dotted = f"{prefix}.{key}" if prefix else key
        if isinstance(value, Mapping):
            if dotted in _ALLOWED_MAPPING_LEAVES:
                for item_key, item_value in value.items():
                    if not isinstance(item_key, str) or isinstance(item_value, Mapping):
                        raise _config_not_supported(f"{dotted}.{item_key}")
                continue
            if dotted not in _ALLOWED_CONFIG_PREFIXES:
                raise _config_not_supported(dotted)
            _validate_config_node(value, dotted)
            continue
        if dotted in ALLOWED_TASK_CONFIG_KEYS:
            continue
        if (
            any(dotted.startswith(item + ".") for item in _STYLE_PREFIXES)
            and dotted.rsplit(".", 1)[1] in ALLOWED_SUBTITLE_STYLE_KEYS
        ):
            continue
        raise _config_not_supported(dotted)


def validate_config_override(override: Mapping[str, Any] | None) -> None:
    """Reject every ``config_override``/``config_patch`` key outside the whitelist."""
    if override is None:
        return
    _validate_config_node(override, "")


def sanitize_segment(name: str, *, fallback: str = "file") -> str:
    """A deterministic single path segment that is safe on POSIX and Windows.

    Path separators, drive colons, control characters and Windows reserved
    device names are removed/escaped; trailing dots and spaces are trimmed and
    a long name is shortened while keeping its extension.
    """
    text = _ILLEGAL_SEGMENT.sub("", str(name or ""))
    text = text.replace("\r", "").replace("\n", "")
    text = text.strip(". ")
    if not text:
        text = fallback
    stem = text.split(".", 1)[0].strip().upper()
    if stem in _WINDOWS_RESERVED:
        text = "_" + text
    encoded = text.encode("utf-8")
    if len(encoded) > _MAX_SEGMENT_BYTES:
        suffix = ""
        base = text
        if "." in text:
            base, suffix = text.rsplit(".", 1)
            suffix = "." + suffix[:16]
        budget = _MAX_SEGMENT_BYTES - len(suffix.encode("utf-8"))
        while len(base.encode("utf-8")) > budget:
            base = base[:-1]
        text = (base or fallback) + suffix
    return text


def _now(clock: Callable[[], float] | None) -> float:
    return float((clock or time.time)())


def _copy_json(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False))


def _task_missing(task_id: str) -> VlApiError:
    return VlApiError(
        schemas.ErrorCode.REMOTE_TASK_MISSING,
        f"任务不存在：{task_id}",
        extra={"task_id": task_id},
    )


def _conflict(message: str, **extra: Any) -> VlApiError:
    return VlApiError(schemas.ErrorCode.IDEMPOTENCY_CONFLICT, message, extra=dict(extra))


def _deep_merge(target: Mapping[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(target)
    for key, value in patch.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(merged[key], value)  # type: ignore[arg-type]
        else:
            merged[key] = _copy_json(value)
    return merged


def render_task_config(snapshot_text: str, override: Mapping[str, Any]) -> str:
    """Deep-merge ``config_override`` into a YAML snapshot (ruamel round-trip)."""
    if not override:
        return snapshot_text
    from ruamel.yaml import YAML

    yaml = YAML()
    yaml.preserve_quotes = True
    data = yaml.load(snapshot_text) or {}
    if not isinstance(data, Mapping):
        raise ValueError("config.yaml 顶层必须是映射")
    merged = _deep_merge(data, override)
    stream = io.StringIO()
    yaml.dump(merged, stream)
    return stream.getvalue()


@dataclass(frozen=True)
class WorkerIdentity:
    """Enough identity to verify (never guess) a leftover worker process."""

    pid: int
    pgid: int
    start_ticks: int | None
    recorded_at: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "pid": self.pid,
            "pgid": self.pgid,
            "start_ticks": self.start_ticks,
            "recorded_at": self.recorded_at,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "WorkerIdentity | None":
        try:
            return cls(
                pid=int(payload["pid"]),
                pgid=int(payload.get("pgid", payload["pid"])),
                start_ticks=(
                    int(payload["start_ticks"])
                    if payload.get("start_ticks") is not None
                    else None
                ),
                recorded_at=float(payload.get("recorded_at", 0.0)),
            )
        except (KeyError, TypeError, ValueError):
            return None


def _proc_start_ticks(pid: int) -> int | None:
    """Field 22 of ``/proc/<pid>/stat`` (process start time in clock ticks)."""
    try:
        raw = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8")
    except (OSError, ValueError):
        return None
    # The comm field may contain spaces and parentheses; split after the last ')'.
    try:
        tail = raw.rsplit(")", 1)[1].split()
        return int(tail[19])
    except (IndexError, ValueError):
        return None


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (OSError, ValueError):
        return False
    stat = Path(f"/proc/{int(pid)}/stat")
    if stat.exists():
        try:
            return stat.read_text(encoding="utf-8").split()[2] != "Z"
        except (OSError, ValueError):
            return True
    return True


def capture_worker_identity(pid: int, *, clock: Callable[[], float] | None = None) -> WorkerIdentity:
    try:
        pgid = os.getpgid(pid)
    except (OSError, AttributeError):
        pgid = pid
    return WorkerIdentity(
        pid=int(pid),
        pgid=int(pgid),
        start_ticks=_proc_start_ticks(pid),
        recorded_at=_now(clock),
    )


class TaskStore:
    """Loads, mutates and atomically persists every task workspace."""

    def __init__(
        self,
        data_dir: str | os.PathLike[str],
        *,
        instance_id: str,
        server_boot_id: str,
        clock: Callable[[], float] | None = None,
        config_snapshot: Callable[[], str] | None = None,
        terms_snapshot: Callable[[], bytes | None] | None = None,
        repo_root: str | os.PathLike[str] | None = None,
    ) -> None:
        self.data_dir = Path(data_dir).resolve()
        self.instance_id = instance_id
        self.server_boot_id = server_boot_id
        self.clock = clock or time.time
        self._config_snapshot = config_snapshot
        self._terms_snapshot = terms_snapshot
        self.repo_root = (
            Path(repo_root).resolve()
            if repo_root is not None
            else Path(__file__).resolve().parents[1]
        )
        self.model_dir = (self.repo_root / "_model_cache").resolve()
        self.tasks_root = self.data_dir / TASKS_DIRNAME
        if self.tasks_root.exists():
            enforce_private_permissions(self.tasks_root, is_dir=True)
        self._lock = threading.RLock()
        self._task_locks: dict[str, threading.RLock] = {}
        self._index: dict[tuple[str, str], str] = {}
        self._node_state = self._load_node_state()
        self.corrupt_tasks: list[str] = []
        self._load()

    # ---- node state / locking ---------------------------------------------

    def _node_state_path(self) -> Path:
        return self.data_dir / NODE_STATE_FILE

    def _load_node_state(self) -> dict[str, Any]:
        path = self._node_state_path()
        if not path.exists():
            return {"execution_locked": False, "reason": None}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"execution_locked": True, "reason": "node_state.json 不可读"}
        if not isinstance(payload, dict):
            return {"execution_locked": True, "reason": "node_state.json 顶层不是对象"}
        return {
            "execution_locked": bool(payload.get("execution_locked", False)),
            "reason": payload.get("reason"),
        }

    def _save_node_state(self, payload: Mapping[str, Any]) -> None:
        self._node_state = {
            "execution_locked": bool(payload.get("execution_locked", False)),
            "reason": payload.get("reason"),
        }
        _atomic_write_json(self._node_state_path(), dict(self._node_state))

    def execution_lock_reason(self) -> str | None:
        with self._lock:
            if not self._node_state.get("execution_locked"):
                return None
            return str(self._node_state.get("reason") or "执行槽已锁定")

    def lock_execution(self, reason: str) -> None:
        with self._lock:
            self._save_node_state({"execution_locked": True, "reason": reason})

    def unlock_execution(self) -> None:
        with self._lock:
            self._save_node_state({"execution_locked": False, "reason": None})

    def _lock_for(self, task_id: str) -> threading.RLock:
        with self._lock:
            lock = self._task_locks.get(task_id)
            if lock is None:
                lock = threading.RLock()
                self._task_locks[task_id] = lock
            return lock

    # ---- loading / persistence --------------------------------------------

    def _load(self) -> None:
        if not self.tasks_root.is_dir():
            return
        for entry in sorted(self.tasks_root.iterdir()):
            if entry.is_symlink() or not entry.is_dir():
                continue
            if not UUID_RE.fullmatch(entry.name):
                continue
            meta_path = entry / META_FILE
            try:
                if meta_path.is_symlink():
                    raise ValueError("meta.json 是符号链接")
                payload = json.loads(meta_path.read_text(encoding="utf-8"))
                self._validate_meta(entry.name, payload)
            except (OSError, ValueError, TypeError):
                self.corrupt_tasks.append(entry.name)
                try:
                    meta_path.replace(entry / f"{META_FILE}.corrupt-{int(self.clock())}")
                except OSError:
                    pass
                continue
            self._index[
                (payload["client_instance_id"], payload["client_task_id"])
            ] = entry.name

    @staticmethod
    def _validate_meta(task_id: str, payload: Any) -> None:
        if not isinstance(payload, dict):
            raise ValueError("meta 顶层必须是对象")
        if payload.get("schema_version") != META_SCHEMA_VERSION:
            raise ValueError("meta schema_version 不受支持")
        if payload.get("task_id") != task_id:
            raise ValueError("meta.task_id 与目录名不一致")
        if not UUID_RE.fullmatch(str(payload.get("client_instance_id", ""))):
            raise ValueError("meta.client_instance_id 非法")
        if not UUID_RE.fullmatch(str(payload.get("client_task_id", ""))):
            raise ValueError("meta.client_task_id 非法")
        if not isinstance(payload.get("run_attempts"), list):
            raise ValueError("meta.run_attempts 必须是数组")
        if "input_operations_history" in payload and not isinstance(
            payload["input_operations_history"], dict
        ):
            raise ValueError("meta.input_operations_history 必须是对象")
        if not isinstance(payload.get("remote_revision"), int):
            raise ValueError("meta.remote_revision 必须是整数")

    def _meta_path(self, task_id: str) -> Path:
        if not UUID_RE.fullmatch(str(task_id)):
            raise _task_missing(str(task_id))
        directory = self.tasks_root / task_id
        if directory.is_symlink():
            raise _task_missing(str(task_id))
        return directory / META_FILE

    def _persist(self, task_id: str, payload: Mapping[str, Any]) -> None:
        _atomic_write_json(self._meta_path(task_id), dict(payload))

    def task_dir(self, task_id: str) -> Path:
        if not UUID_RE.fullmatch(str(task_id)):
            raise _task_missing(str(task_id))
        path = self.tasks_root / task_id
        if path.is_symlink() or not path.is_dir():
            raise _task_missing(str(task_id))
        return path

    def _load_meta(self, task_id: str) -> dict[str, Any]:
        path = self._meta_path(task_id)
        if path.is_symlink() or not path.exists():
            raise _task_missing(str(task_id))
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            self._validate_meta(str(task_id), payload)
        except (OSError, ValueError, TypeError):
            raise VlApiError(
                schemas.ErrorCode.CHECKPOINT_INVALID,
                "任务元数据损坏，无法安全恢复",
                extra={"task_id": str(task_id)},
            ) from None
        return payload

    # ---- create / read / list / delete ------------------------------------

    def create(
        self,
        request: schemas.CreateTaskRequest,
        *,
        config_text: str | None = None,
        terms_bytes: bytes | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Create or idempotently replay a logical task."""
        if not schemas.verify_request_hash(request, schemas.CreateTaskRequest):
            raise _conflict("request_hash 与服务端规范化请求摘要不一致")
        validate_config_override(request.config_override)
        key = (request.client_instance_id, request.client_task_id)
        with self._lock:
            existing_id = self._index.get(key)
            if existing_id is not None:
                existing = self._load_meta(existing_id)
                if existing["request_hash"] != request.request_hash:
                    raise _conflict(
                        "同一 client 任务 ID 的请求摘要不同",
                        task_id=existing_id,
                    )
                return existing, True
            task_id = str(uuid.uuid4())
            snapshot = (
                config_text
                if config_text is not None
                else (self._config_snapshot() if self._config_snapshot else "")
            )
            merged_config = render_task_config(snapshot, request.config_override)
            now = _now(self.clock)
            meta = {
                "schema_version": META_SCHEMA_VERSION,
                "task_id": task_id,
                "client_instance_id": request.client_instance_id,
                "client_task_id": request.client_task_id,
                "request_hash": request.request_hash,
                "label": request.label,
                "config_override": _copy_json(request.config_override),
                "custom_terms_override": [
                    term.model_dump(mode="json") for term in request.custom_terms_override
                ],
                "state": schemas.TaskState.IDLE.value,
                "input_state": schemas.InputState.EMPTY.value,
                "remote_revision": 1,
                "active_run_attempt_id": None,
                "run_attempts": [],
                "input_operation": None,
                "input_operations_history": {},
                "pause_state": schemas.PauseState.NONE.value,
                "pause_kind": None,
                "pause_message": None,
                "step": None,
                "error": None,
                "input": {
                    "kind": None,
                    "name": None,
                    "title": None,
                    "duration_s": None,
                    "sha256": None,
                },
                "artifacts": [],
                "worker": None,
                "created_at": now,
                "updated_at": now,
                "finished_at": None,
            }
            directory = self.tasks_root / task_id
            try:
                self.tasks_root.mkdir(mode=0o700, parents=True, exist_ok=True)
                directory.mkdir(mode=0o700)
                for name in ("output", "checkpoints", "uploads"):
                    (directory / name).mkdir(mode=0o700)
                self._write_task_config(directory, merged_config)
                self._write_terms(directory, request.custom_terms_override, terms_bytes)
                self._persist(task_id, meta)
            except BaseException:
                shutil.rmtree(directory, ignore_errors=True)
                raise
            self._index[key] = task_id
            return meta, False

    def _write_task_config(self, directory: Path, text: str) -> None:
        if not text:
            return
        # ``model_dir`` is always pinned to the server's absolute cache path and
        # can never be overridden by a client (S1/R3).
        text = render_task_config(text, {"model_dir": str(self.model_dir)})
        target = directory / "config.yaml"
        temporary = directory / f".{target.name}.{uuid.uuid4().hex}.tmp"
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)

    def _write_terms(
        self,
        directory: Path,
        override: Sequence[schemas.TermIn],
        terms_bytes: bytes | None,
    ) -> None:
        target = directory / "custom_terms.xlsx"
        if override:
            from openpyxl import Workbook

            workbook = Workbook()
            sheet = workbook.active
            sheet.title = "Sheet1"
            sheet.append(["Source", "Trans", "Explain"])
            for term in override:
                sheet.append([term.src, term.tgt, term.note])
            workbook.save(target)
            return
        source = terms_bytes if terms_bytes is not None else (
            self._terms_snapshot() if self._terms_snapshot else None
        )
        if source:
            temporary = directory / f".{target.name}.{uuid.uuid4().hex}.tmp"
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(source)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)

    def get(self, task_id: str) -> dict[str, Any]:
        with self._lock:
            return self._load_meta(str(task_id))

    def all_metas(self) -> list[dict[str, Any]]:
        """Every readable task meta snapshot (used for startup reconciliation)."""
        with self._lock:
            task_ids = list(dict.fromkeys(self._index.values()))
        result: list[dict[str, Any]] = []
        for task_id in task_ids:
            try:
                result.append(self._load_meta(task_id))
            except Exception:
                continue
        return result

    def list(
        self,
        *,
        status: str | None = None,
        client_instance_id: str | None = None,
        client_task_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        if status is not None and status not in {item.value for item in schemas.TaskState}:
            raise VlApiError(
                schemas.ErrorCode.CAPABILITY_NOT_SUPPORTED,
                f"未知任务状态过滤：{status}",
                extra={"field": "status"},
            )
        with self._lock:
            ids = sorted(
                self._index.values(),
                key=lambda item: float(self._load_meta(item)["created_at"]),
                reverse=True,
            )
            selected: list[dict[str, Any]] = []
            for task_id in ids:
                meta = self._load_meta(task_id)
                if status is not None and meta["state"] != status:
                    continue
                if (
                    client_instance_id is not None
                    and meta["client_instance_id"] != client_instance_id
                ):
                    continue
                if client_task_id is not None and meta["client_task_id"] != client_task_id:
                    continue
                selected.append(meta)
            total = len(selected)
            start = max(0, int(offset))
            end = start + max(1, min(int(limit), 200))
            return selected[start:end], total

    def delete(self, task_id: str) -> None:
        task_id = str(task_id)
        with self._lock_for(task_id):
            with self._lock:
                meta = self._load_meta(task_id)
                if meta["state"] in ACTIVE_STATES:
                    raise VlApiError(
                        schemas.ErrorCode.REMOTE_STATE_CONFLICT,
                        "任务仍在运行，必须先停止并确认退出",
                        extra={"task_id": task_id, "state": meta["state"]},
                    )
                operation = meta.get("input_operation")
                if meta.get("worker") is not None or (
                    isinstance(operation, Mapping)
                    and operation.get("state") == "downloading"
                ):
                    raise VlApiError(
                        schemas.ErrorCode.REMOTE_STATE_CONFLICT,
                        "任务存在活跃执行或输入操作，不能删除",
                        extra={"task_id": task_id},
                    )
                directory = self.task_dir(task_id)
                if directory.is_symlink() or directory.resolve().parent != self.tasks_root:
                    raise _task_missing(task_id)
                shutil.rmtree(directory)
                self._index.pop(
                    (meta["client_instance_id"], meta["client_task_id"]), None
                )
                self._task_locks.pop(task_id, None)

    # ---- mutation ----------------------------------------------------------

    def update(
        self,
        task_id: str,
        mutator: Callable[[dict[str, Any]], Mapping[str, Any] | None] | None = None,
        *,
        bump_revision: bool = True,
        revision: int | None = None,
        **fields: Any,
    ) -> dict[str, Any]:
        """Atomically mutate ``meta.json``; every call bumps ``remote_revision``."""
        task_id = str(task_id)
        with self._lock_for(task_id):
            meta = self._load_meta(task_id)
            if mutator is not None:
                replacement = mutator(meta)
                if replacement is not None:
                    meta = dict(replacement)
            for key, value in fields.items():
                meta[key] = value
            if revision is not None:
                meta["remote_revision"] = max(int(revision), int(meta["remote_revision"]))
            elif bump_revision:
                meta["remote_revision"] = int(meta["remote_revision"]) + 1
            meta["updated_at"] = _now(self.clock)
            self._persist(task_id, meta)
            return meta

    def next_revision(self, task_id: str) -> int:
        task_id = str(task_id)
        with self._lock_for(task_id):
            meta = self._load_meta(task_id)
            meta["remote_revision"] = int(meta["remote_revision"]) + 1
            self._persist(task_id, meta)
            return int(meta["remote_revision"])

    def set_worker(self, task_id: str, identity: WorkerIdentity | None) -> dict[str, Any]:
        return self.update(
            task_id, worker=identity.as_dict() if identity is not None else None
        )

    # ---- status views ------------------------------------------------------

    def status_out(self, meta: Mapping[str, Any]) -> schemas.TaskStatusOut:
        def _enum(value: Any, enum_type: Any, default: Any) -> Any:
            try:
                return enum_type(value)
            except ValueError:
                return default

        step = meta.get("step")
        error = meta.get("error")
        return schemas.TaskStatusOut(
            task_id=str(meta["task_id"]),
            client_instance_id=str(meta["client_instance_id"]),
            client_task_id=str(meta["client_task_id"]),
            instance_id=self.instance_id,
            server_boot_id=self.server_boot_id,
            state=_enum(meta.get("state"), schemas.TaskState, schemas.TaskState.IDLE),
            input_state=_enum(
                meta.get("input_state"), schemas.InputState, schemas.InputState.EMPTY
            ),
            active_run_attempt_id=meta.get("active_run_attempt_id"),
            remote_revision=int(meta["remote_revision"]),
            pause_state=_enum(
                meta.get("pause_state"), schemas.PauseState, schemas.PauseState.NONE
            ),
            pause_kind=(
                _enum(meta.get("pause_kind"), schemas.PauseKind, None)
                if meta.get("pause_kind")
                else None
            ),
            pause_message=meta.get("pause_message"),
            step=(
                schemas.StepProgressOut(**step)
                if isinstance(step, Mapping)
                and step.get("total_steps")
                and step.get("label") is not None
                else None
            ),
            error=(
                schemas.ErrorDetail(**schemas.normalize_error_detail(error))
                if isinstance(error, Mapping)
                else None
            ),
            input=schemas.TaskInputOut(**{
                key: value
                for key, value in dict(meta.get("input") or {}).items()
                if key in {"kind", "name", "title", "duration_s", "sha256"}
            }),
            artifacts=[
                schemas.ArtifactOut(**item)
                for item in list(meta.get("artifacts") or [])
                if isinstance(item, Mapping)
            ],
            created_at=float(meta["created_at"]),
            updated_at=float(meta["updated_at"]),
            finished_at=(
                float(meta["finished_at"])
                if meta.get("finished_at") is not None
                else None
            ),
        )

    def active_tasks(self) -> list[schemas.ActiveTaskOut]:
        with self._lock:
            result: list[schemas.ActiveTaskOut] = []
            for task_id in self._index.values():
                meta = self._load_meta(task_id)
                if meta["state"] in ACTIVE_STATES:
                    result.append(
                        schemas.ActiveTaskOut(
                            task_id=task_id,
                            client_task_id=str(meta["client_task_id"]),
                            state=schemas.TaskState(meta["state"]),
                            run_attempt_id=meta.get("active_run_attempt_id"),
                        )
                    )
            return result

    # ---- run attempts / input operations ---------------------------------

    def find_attempt(self, meta: Mapping[str, Any], attempt_id: str) -> dict[str, Any] | None:
        for attempt in meta.get("run_attempts") or []:
            if attempt.get("run_attempt_id") == attempt_id:
                return attempt
        return None

    def add_run_attempt(
        self, task_id: str, attempt: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Append a uniquely identified run attempt and activate it."""
        attempt_id = str(attempt.get("run_attempt_id") or "")
        if not attempt_id:
            raise ValueError("run attempt 缺少 run_attempt_id")

        def mutate(meta: dict[str, Any]) -> None:
            if self.find_attempt(meta, attempt_id) is not None:
                raise _conflict(
                    "run_attempt_id 已存在", run_attempt_id=attempt_id
                )
            meta.setdefault("run_attempts", []).append(_copy_json(dict(attempt)))
            meta["active_run_attempt_id"] = attempt_id

        return self.update(task_id, mutate)

    def start_run_attempt(
        self, task_id: str, attempt: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Persist a new attempt and the running task state in one atomic write (R18)."""
        attempt_id = str(attempt.get("run_attempt_id") or "")
        if not attempt_id:
            raise ValueError("run attempt 缺少 run_attempt_id")

        def mutate(meta: dict[str, Any]) -> dict[str, Any]:
            if self.find_attempt(meta, attempt_id) is not None:
                raise VlApiError(
                    schemas.ErrorCode.REMOTE_STATE_CONFLICT,
                    "run_attempt_id 已存在",
                    extra={"run_attempt_id": attempt_id},
                )
            meta.setdefault("run_attempts", []).append(_copy_json(dict(attempt)))
            meta["active_run_attempt_id"] = attempt_id
            return meta

        return self.update(
            task_id,
            mutate,
            state=schemas.TaskState.RUNNING.value,
            pause_state=schemas.PauseState.NONE.value,
            pause_kind=None,
            pause_message=None,
            step=None,
            error=None,
            finished_at=None,
            artifacts=[],
        )

    def set_input_operation(self, task_id: str, operation: Mapping[str, Any] | None) -> dict[str, Any]:
        return self.update(task_id, input_operation=_copy_json(operation))

    # ---- startup reconciliation ------------------------------------------

    def _verify_and_clear_identity(
        self, raw: Any, *, label: str = "Worker"
    ) -> str | None:
        """Return a reason when a leftover process cannot be verified/stopped."""
        if not isinstance(raw, Mapping):
            return None
        identity = WorkerIdentity.from_dict(raw)
        if identity is None:
            return f"遗留 {label} 身份记录损坏，无法确认其进程树"
        if not _pid_alive(identity.pid):
            return None
        ticks = _proc_start_ticks(identity.pid)
        if (
            identity.start_ticks is None
            or ticks is None
            or int(ticks) != int(identity.start_ticks)
        ):
            return f"PID {identity.pid} 仍存活但启动时间不匹配，拒绝复用执行槽"
        if os.name == "posix":
            import signal

            try:
                os.killpg(identity.pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except OSError:
                return f"无法清理遗留 {label} 进程组 {identity.pgid}"
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and _pid_alive(identity.pid):
                time.sleep(0.02)
            if _pid_alive(identity.pid):
                return f"遗留 {label} PID {identity.pid} 未能退出"
        return None

    def _verify_and_clear_worker(self, meta: Mapping[str, Any]) -> str | None:
        """Return a lock reason when a leftover worker cannot be verified."""
        return self._verify_and_clear_identity(meta.get("worker"), label="Worker")

    def _recover_input_operation(
        self, task_id: str, meta: dict[str, Any], now: float
    ) -> bool:
        """Mark an interrupted URL download ``error`` and quarantine its staging."""
        operation = meta.get("input_operation")
        if not isinstance(operation, Mapping) or operation.get("state") != "downloading":
            return False
        reason = self._verify_and_clear_identity(
            operation.get("worker"), label="URL 下载进程"
        )
        message = "服务重启导致 URL 下载中断，请使用新的 input_operation_id 重试"
        if reason:
            message = f"{message}（{reason}）"
        updated = dict(operation)
        updated.update(
            {
                "state": "error",
                "finished_at": now,
                "worker": None,
                "error": {
                    "code": schemas.ErrorCode.INPUT_DOWNLOAD_FAILED.value,
                    "message": message,
                    "retryable": False,
                    "extra": {},
                },
            }
        )
        meta["input_operation"] = updated
        meta["input_state"] = schemas.InputState.ERROR.value
        meta["error"] = updated["error"]
        operation_id = str(updated.get("input_operation_id") or "")
        if operation_id:
            history = dict(meta.get("input_operations_history") or {})
            history[operation_id] = {
                "request_hash": updated.get("request_hash"),
                "state": "error",
                "url": updated.get("url"),
                "error": updated["error"],
                "finished_at": now,
            }
            meta["input_operations_history"] = history
        self._quarantine_staging(task_id, updated)
        return True

    def _quarantine_staging(self, task_id: str, operation: Mapping[str, Any]) -> None:
        try:
            task_dir = self.task_dir(task_id)
        except VlApiError:
            return
        raw = operation.get("staging_dir")
        if isinstance(raw, str) and raw:
            try:
                staging = (task_dir / raw).resolve()
            except OSError:
                return
            if not staging.is_relative_to(task_dir.resolve()):
                return
        else:
            operation_id = str(operation.get("input_operation_id") or "")
            if not operation_id:
                return
            staging = task_dir / "uploads" / "url_staging" / sanitize_segment(
                operation_id
            )
        if staging.is_symlink() or not staging.is_dir():
            return
        try:
            if not any(staging.iterdir()):
                shutil.rmtree(staging, ignore_errors=True)
                return
        except OSError:
            return
        target_root = task_dir / "uploads" / "quarantine"
        target_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        label = sanitize_segment(
            f"{operation.get('input_operation_id') or 'url'}-{uuid.uuid4().hex[:8]}"
        )
        destination = target_root / label
        try:
            os.replace(staging, destination)
        except OSError:
            shutil.rmtree(staging, ignore_errors=True)

    def recover_on_startup(self, *, secrets: Iterable[str] = ()) -> list[str]:
        """Reconcile leftover pipeline workers and interrupted URL downloads.

        A pipeline worker is verified by PID + process start time and its
        process group is killed before the attempt is declared recoverable.
        When the identity cannot be verified the node execution slot stays
        locked so a second worker is never started next to a possibly live one.
        Every ``input_operation`` still in ``downloading`` is turned into a
        clear ``error`` after its leftover process group is confirmed gone, so
        a restart never leaves a task stuck in ``downloading`` (R5).
        """
        recovered: list[str] = []
        lock_reason: str | None = None
        if not self.tasks_root.is_dir():
            return recovered
        with self._lock:
            task_ids = list(self._index.values())
        for task_id in task_ids:
            with self._lock_for(task_id):
                meta = self._load_meta(task_id)
                reason = self._verify_and_clear_worker(meta)
                if reason is not None and lock_reason is None:
                    lock_reason = reason
                now = _now(self.clock)
                changed = False
                if meta.get("worker") is not None:
                    meta["worker"] = None
                    changed = True
                if self._recover_input_operation(task_id, meta, now):
                    changed = True
                    if task_id not in recovered:
                        recovered.append(task_id)
                attempt_id = None
                close_ids: set[str] = set()
                active_attempt_ids = [
                    str(attempt.get("run_attempt_id"))
                    for attempt in (meta.get("run_attempts") or [])
                    if isinstance(attempt, Mapping)
                    and attempt.get("state") in ACTIVE_ATTEMPT_STATES
                ]
                if meta["state"] in ACTIVE_STATES or active_attempt_ids:
                    attempt_id = meta.get("active_run_attempt_id")
                    for attempt in meta.get("run_attempts") or []:
                        if (
                            isinstance(attempt, Mapping)
                            and attempt.get("state") in ACTIVE_ATTEMPT_STATES
                        ):
                            attempt["state"] = schemas.TaskState.INTERRUPTED.value
                            attempt["finished_at"] = now
                    meta.update(
                        {
                            "state": schemas.TaskState.INTERRUPTED.value,
                            "pause_state": schemas.PauseState.NONE.value,
                            "pause_kind": None,
                            "pause_message": None,
                            "worker": None,
                            "finished_at": now,
                        }
                    )
                    changed = True
                    if task_id not in recovered:
                        recovered.append(task_id)
                    close_ids.update(active_attempt_ids)
                    if attempt_id:
                        close_ids.add(str(attempt_id))
                if changed:
                    meta["remote_revision"] = int(meta["remote_revision"]) + 1
                    meta["updated_at"] = now
                    self._persist(task_id, meta)
                if meta["state"] == schemas.TaskState.INTERRUPTED.value:
                    for close_id in sorted(close_ids):
                        self._close_interrupted_log(
                            task_id,
                            close_id,
                            secrets=secrets,
                            remote_revision=int(meta["remote_revision"]),
                        )
        if lock_reason is not None:
            self.lock_execution(lock_reason)
        return recovered

    def _close_interrupted_log(
        self,
        task_id: str,
        attempt_id: str,
        *,
        secrets: Iterable[str],
        remote_revision: int,
    ) -> None:
        try:
            hub = LogHub(self.task_dir(task_id), secrets=secrets)
        except OSError:
            return
        try:
            hub.append(
                "status",
                {
                    "state": schemas.TaskState.INTERRUPTED.value,
                    "active": False,
                    "remote_revision": int(remote_revision),
                    "pause_state": schemas.PauseState.NONE.value,
                    "progress": 0.0,
                    "error": {
                        "code": schemas.ErrorCode.REMOTE_TASK_INTERRUPTED.value,
                        "message": "vl_server 重启，遗留 attempt 已中断",
                        "retryable": False,
                        "extra": {"server_boot_id": self.server_boot_id},
                    },
                    "artifacts": [],
                },
                run_attempt_id=attempt_id,
            )
        except Exception:
            pass
        try:
            hub.end_attempt(attempt_id, schemas.TaskState.INTERRUPTED.value)
        except Exception:
            pass


__all__ = [
    "ACTIVE_ATTEMPT_STATES",
    "ACTIVE_STATES",
    "META_FILE",
    "TASKS_DIRNAME",
    "TERMINAL_STATES",
    "TaskStore",
    "WorkerIdentity",
    "capture_worker_identity",
    "render_task_config",
    "sanitize_segment",
]
