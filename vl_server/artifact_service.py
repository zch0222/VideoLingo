"""Artifacts, Range downloads, SRT ZIP, dubbing cleanup and history archives (T2-3).

Every file access resolves strictly below the task ``output/`` directory (or
below the history archive directory), refuses symlinks and hidden files, and
never follows a path outside its root.  Archive operations run in a background
thread, publish a complete directory with one ``os.replace`` and persist their
operation state in ``meta.json`` so a restart never leaves a half archive.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import threading
import time
import uuid
import zipfile
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import compat, schemas
from .artifacts_meta import (
    AUDIO_SUFFIXES,
    SUBTITLE_SUFFIXES,
    VIDEO_SUFFIXES,
)
from .auth import VlApiError
from .locks import TaskBusy, TaskOperationLocks
from .settings import ServerSettings
from .task_store import ACTIVE_STATES, TaskStore, sanitize_segment

HISTORY_DIRNAME = "history"
ARCHIVE_META_FILE = ".archive.json"
PLACEHOLDER_MIN_BYTES = 1024
_CHUNK = 64 * 1024

#: Complete dubbing cleanup list (upstream ``delete_retry_dubbing.py`` gaps
#: plus its own list).  Paths are relative to ``<task_dir>``.
DUBBING_FILES: tuple[str, ...] = (
    "output/dub.wav",
    "output/dub.mp3",
    "output/dub.mp4",
    "output/dub.srt",
    "output/dub_src.srt",
    "output/output_dub.mp4",
    "output/normalized_dub.wav",
    "output/log/dub_truncated.json",
    "output/audio/tts_tasks.xlsx",
    "output/.dubbing_done",
)
DUBBING_DIRS: tuple[str, ...] = (
    "output/audio/tmp",
    "output/audio/segs",
)

_CONTENT_TYPES = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".mkv": "video/x-matroska",
    ".webm": "video/webm",
    ".avi": "video/x-msvideo",
    ".flv": "video/x-flv",
    ".wmv": "video/x-ms-wmv",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".m4a": "audio/mp4",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
    ".aac": "audio/aac",
    ".srt": "application/x-subrip",
    ".ass": "text/plain; charset=utf-8",
    ".ssa": "text/plain; charset=utf-8",
    ".vtt": "text/vtt; charset=utf-8",
    ".json": "application/json",
    ".txt": "text/plain; charset=utf-8",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".zip": "application/zip",
}


@dataclass(frozen=True)
class FileStream:
    """One opened file slice ready for a streaming HTTP response."""

    status_code: int
    headers: dict[str, str]
    handle: Any
    start: int
    length: int


def _artifact_missing(name: str, *, what: str = "产物") -> VlApiError:
    return VlApiError(
        schemas.ErrorCode.ARTIFACT_INVALID,
        f"{what}不存在：{name}",
        status_code=404,
        extra={"name": name},
    )


def _artifact_invalid(message: str, **extra: Any) -> VlApiError:
    return VlApiError(
        schemas.ErrorCode.ARTIFACT_INVALID, message, extra=dict(extra)
    )


def _conflict(message: str, **extra: Any) -> VlApiError:
    return VlApiError(
        schemas.ErrorCode.REMOTE_STATE_CONFLICT, message, extra=dict(extra)
    )


def is_safe_segment(value: object) -> bool:
    if not isinstance(value, str) or not value or len(value) > 255:
        return False
    if value in {".", ".."}:
        return False
    if "/" in value or "\\" in value:
        return False
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
        return False
    return True


def kind_for_name(name: str) -> str:
    suffix = Path(name).suffix.lower().lstrip(".")
    if suffix in SUBTITLE_SUFFIXES:
        return "subtitle"
    if suffix in VIDEO_SUFFIXES:
        return "video"
    if suffix in AUDIO_SUFFIXES:
        return "audio"
    return "log"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _content_type(name: str) -> str:
    return _CONTENT_TYPES.get(Path(name).suffix.lower(), "application/octet-stream")


def _content_disposition(disposition: str, filename: str) -> str:
    fallback = "".join(
        ch
        if 0x20 <= ord(ch) < 0x7F and ch not in '"\\;'
        else "_"
        for ch in filename
    ) or "download"
    from urllib.parse import quote

    return f'{disposition}; filename="{fallback}"; filename*=UTF-8\'\'{quote(filename, safe="")}'


class ArtifactService:
    """Serves task artifacts and owns the history archive store."""

    def __init__(
        self,
        store: TaskStore,
        settings: ServerSettings,
        *,
        locks: TaskOperationLocks | None = None,
        executor: Any = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.store = store
        self.settings = settings
        self.locks = locks or TaskOperationLocks()
        self.executor = executor
        self.clock = clock or time.time
        self.history_root = Path(settings.data_dir).resolve() / HISTORY_DIRNAME
        self._guard = threading.Lock()
        self._archive_threads: dict[str, threading.Thread] = {}

    # ---- shared helpers ----------------------------------------------------

    def _task_dir(self, task_id: str) -> Path:
        return self.store.task_dir(task_id)

    @staticmethod
    def _output_dir(task_dir: Path) -> Path | None:
        output = task_dir / "output"
        if output.is_symlink() or not output.is_dir():
            return None
        try:
            resolved = output.resolve()
        except OSError:
            return None
        if resolved != (task_dir / "output"):  # pragma: no cover - resolve mismatch
            try:
                if not resolved.is_relative_to(task_dir.resolve()):
                    return None
            except OSError:
                return None
        return output

    @staticmethod
    def _task_config(task_dir: Path) -> dict[str, Any]:
        path = task_dir / "config.yaml"
        if path.is_symlink() or not path.is_file():
            return {}
        try:
            return compat.parse_config_text(path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    @staticmethod
    def _is_placeholder(name: str, size: int, config: Mapping[str, Any]) -> bool:
        if name not in {"output_sub.mp4", "output.mp4"}:
            return False
        if config.get("burn_subtitles") is False:
            return True
        return size < PLACEHOLDER_MIN_BYTES

    def list_artifacts(self, task_id: str) -> list[dict[str, Any]]:
        task_dir = self._task_dir(task_id)
        output = self._output_dir(task_dir)
        if output is None:
            return []
        resolved_root = output.resolve()
        config = self._task_config(task_dir)
        items: list[dict[str, Any]] = []
        try:
            entries = sorted(output.iterdir(), key=lambda item: item.name)
        except OSError:
            return []
        for entry in entries:
            name = entry.name
            if name.startswith(".") or name == "input_manifest.json":
                continue
            if entry.is_symlink() or not entry.is_file():
                continue
            try:
                resolved = entry.resolve()
                stat = entry.stat()
            except OSError:
                continue
            if not resolved.is_relative_to(resolved_root):
                continue
            try:
                sha = _sha256_file(entry)
            except OSError:
                sha = None
            items.append(
                {
                    "name": name,
                    "kind": kind_for_name(name),
                    "size_bytes": int(stat.st_size),
                    "sha256": sha,
                    "mtime": float(stat.st_mtime),
                    "is_placeholder": self._is_placeholder(
                        name, int(stat.st_size), config
                    ),
                    "available": True,
                }
            )
        return items

    def get_artifacts(self, task_id: str) -> dict[str, Any]:
        return {"items": self.list_artifacts(task_id)}

    # ---- downloads / Range -------------------------------------------------

    @staticmethod
    def _resolve_in_dir(root: Path, filename: str, *, what: str) -> Path:
        if not is_safe_segment(filename) or filename.startswith("."):
            raise _artifact_invalid(
                "非法文件名", name=str(filename), field="filename"
            )
        if root.is_symlink() or not root.is_dir():
            raise _artifact_missing(filename, what=what)
        root_resolved = root.resolve()
        target = root / filename
        if target.is_symlink():
            raise _artifact_invalid(
                "拒绝下载符号链接文件", name=filename, field="filename"
            )
        try:
            resolved = target.resolve()
        except OSError:
            raise _artifact_missing(filename, what=what) from None
        if resolved.parent != root_resolved:
            raise _artifact_invalid(
                "文件路径逃逸产物目录", name=filename, field="filename"
            )
        if not resolved.is_file():
            raise _artifact_missing(filename, what=what)
        return target

    @staticmethod
    def _parse_range(range_header: str | None, size: int) -> tuple[int, int] | None:
        if range_header is None or not range_header.strip():
            return None
        text = range_header.strip()
        invalid = VlApiError(
            schemas.ErrorCode.ARTIFACT_INVALID,
            "Range 无法满足或格式非法",
            status_code=416,
            extra={"size": int(size)},
            headers={"Content-Range": f"bytes */{int(size)}"},
        )
        if not text.lower().startswith("bytes="):
            raise invalid
        spec = text[6:].strip()
        if not spec or "," in spec or "-" not in spec:
            raise invalid
        left, right = (part.strip() for part in spec.split("-", 1))
        try:
            if left == "":
                if not right.isdigit():
                    raise invalid
                suffix = int(right)
                if suffix <= 0 or size <= 0:
                    raise invalid
                start = max(0, size - suffix)
                end = size - 1
            else:
                if not left.isdigit():
                    raise invalid
                start = int(left)
                end = int(right) if right else size - 1
                if right and (not right.isdigit() or end < start):
                    raise invalid
                if size <= 0 or start >= size:
                    raise invalid
                end = min(end, size - 1)
        except ValueError:
            raise invalid from None
        if start < 0 or end < start or end >= size:
            raise invalid
        return start, end

    def _open_stream(
        self,
        path: Path,
        *,
        filename: str,
        range_header: str | None,
        disposition: str | None,
        default_inline: bool,
    ) -> FileStream:
        try:
            stat = path.stat()
        except OSError:
            raise _artifact_missing(filename) from None
        size = int(stat.st_size)
        kind = kind_for_name(filename)
        disposition_value = disposition or (
            "inline" if default_inline and kind in {"video", "audio"} else "attachment"
        )
        etag = f'"{size:x}-{stat.st_mtime_ns:x}"'
        content_range: str | None = None
        status_code = 200
        start = 0
        length = size
        parsed = self._parse_range(range_header, size)
        if parsed is not None:
            start, end = parsed
            length = end - start + 1
            status_code = 206
            content_range = f"bytes {start}-{end}/{size}"
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(path, flags)
        except OSError:
            raise _artifact_invalid("目标文件无法安全打开", name=filename) from None
        try:
            handle = os.fdopen(descriptor, "rb")
        except Exception:
            os.close(descriptor)
            raise
        headers = {
            "Content-Length": str(length),
            "Content-Type": _content_type(filename),
            "Accept-Ranges": "bytes",
            "ETag": etag,
            "Content-Disposition": _content_disposition(disposition_value, filename),
        }
        if content_range is not None:
            headers["Content-Range"] = content_range
        return FileStream(
            status_code=status_code,
            headers=headers,
            handle=handle,
            start=start,
            length=length,
        )

    def download_task_file(
        self,
        task_id: str,
        filename: str,
        *,
        range_header: str | None = None,
        disposition: str | None = None,
    ) -> FileStream:
        task_dir = self._task_dir(task_id)
        output = self._output_dir(task_dir)
        if output is None:
            raise _artifact_missing(filename)
        target = self._resolve_in_dir(output, filename, what="产物")
        return self._open_stream(
            target,
            filename=filename,
            range_header=range_header,
            disposition=disposition,
            default_inline=True,
        )

    # ---- subtitles ZIP / truncated lines -----------------------------------

    def subtitles_zip(self, task_id: str) -> tuple[dict[str, str], Any]:
        task_dir = self._task_dir(task_id)
        output = self._output_dir(task_dir)
        files: list[tuple[str, bytes]] = []
        if output is not None:
            root = output.resolve()
            try:
                entries = sorted(output.iterdir(), key=lambda item: item.name)
            except OSError:
                entries = []
            for entry in entries:
                if (
                    entry.is_symlink()
                    or not entry.is_file()
                    or entry.name.startswith(".")
                    or entry.suffix.lower() != ".srt"
                ):
                    continue
                try:
                    if not entry.resolve().is_relative_to(root):
                        continue
                    files.append((entry.name, entry.read_bytes()))
                except OSError:
                    continue
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, data in files:
                archive.writestr(name, data)
        payload = buffer.getvalue()
        headers = {
            "Content-Type": "application/zip",
            "Content-Length": str(len(payload)),
            "Content-Disposition": _content_disposition(
                "attachment", f"subtitles-{task_id}.zip"
            ),
        }
        return headers, io.BytesIO(payload)

    def dubbing_truncated(self, task_id: str) -> list[dict[str, Any]]:
        task_dir = self._task_dir(task_id)
        output = self._output_dir(task_dir)
        if output is None:
            return []
        log_dir = output / "log"
        if log_dir.is_symlink() or not log_dir.is_dir():
            return []
        path = log_dir / "dub_truncated.json"
        if path.is_symlink() or not path.is_file():
            return []
        try:
            resolved = path.resolve()
            if not resolved.is_relative_to(task_dir.resolve()):
                return []
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        if not isinstance(raw, list):
            return []
        return [item for item in raw if isinstance(item, dict)]

    # ---- dubbing cleanup ---------------------------------------------------

    @staticmethod
    def _is_task_active(meta: Mapping[str, Any]) -> bool:
        return meta.get("state") in ACTIVE_STATES or meta.get("worker") is not None

    def delete_dubbing(self, task_id: str) -> dict[str, Any]:
        meta = self.store.get(task_id)
        if self._is_task_active(meta):
            raise _conflict("任务仍在执行，不能清理配音", task_id=task_id)
        if self.executor is not None and self.executor.run_of(task_id) is not None:
            raise _conflict("任务仍在执行，不能清理配音", task_id=task_id)
        try:
            lock_context = self.locks.acquire(task_id)
        except TaskBusy:
            raise _conflict("任务有其他操作正在执行", task_id=task_id) from None
        with lock_context:
            meta = self.store.get(task_id)
            if self._is_task_active(meta):
                raise _conflict("任务仍在执行，不能清理配音", task_id=task_id)
            task_dir = self.store.task_dir(task_id)
            removed: list[str] = []
            for relative in DUBBING_FILES:
                if self._remove_relative(task_dir, relative, directory=False):
                    removed.append(relative)
            for relative in DUBBING_DIRS:
                if self._remove_relative(task_dir, relative, directory=True):
                    removed.append(relative)
            remaining = self.list_artifacts(task_id)
            if removed:
                self.store.update(task_id, artifacts=remaining)
            return {
                "task_id": task_id,
                "removed": removed,
                "artifacts": remaining,
            }

    @staticmethod
    def _remove_relative(task_dir: Path, relative: str, *, directory: bool) -> bool:
        parts = Path(relative).parts
        current = task_dir
        for part in parts[:-1]:
            current = current / part
            if current.is_symlink() or not current.is_dir():
                return False
        target = current / parts[-1]
        if target.is_symlink():
            try:
                target.unlink()
                return True
            except OSError:
                return False
        if not target.exists():
            return False
        try:
            root = (task_dir / "output").resolve()
            resolved = target.resolve()
            if not resolved.is_relative_to(root):
                return False
            if directory:
                if target.is_dir():
                    shutil.rmtree(target)
                    return True
                return False
            if target.is_file():
                target.unlink()
                return True
        except OSError:
            return False
        return False

    # ---- history archive ---------------------------------------------------

    def _ensure_history_root(self) -> Path:
        root = self.history_root
        if root.is_symlink():
            raise _artifact_invalid("history 目录不允许为符号链接")
        if not root.exists():
            root.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            root.mkdir(mode=0o700)
        elif not root.is_dir():
            raise _artifact_invalid("history 路径不是目录")
        return root

    def _archive_name_for(self, meta: Mapping[str, Any], task_id: str) -> str:
        label = meta.get("label")
        source = ""
        if isinstance(label, str) and label.strip():
            source = label.strip()
        else:
            input_info = meta.get("input")
            if isinstance(input_info, Mapping):
                title = input_info.get("title")
                name = input_info.get("name")
                candidate = title if isinstance(title, str) and title.strip() else name
                if isinstance(candidate, str) and candidate.strip():
                    source = Path(candidate.strip()).stem
        if not source:
            source = task_id
        base = sanitize_segment(source, fallback=task_id)
        base = base.lstrip(".") or task_id
        root = self.history_root
        candidate = base
        if (root / candidate).exists():
            candidate = sanitize_segment(f"{base}-{task_id[:8]}", fallback=task_id)
        if (root / candidate).exists():
            candidate = sanitize_segment(
                f"{base}-{task_id[:8]}-{uuid.uuid4().hex[:6]}", fallback=task_id
            )
        return candidate

    @staticmethod
    def _archive_payload(task_id: str, meta: Mapping[str, Any], op: Mapping[str, Any]) -> dict[str, Any]:
        raw_state = op.get("state")
        state = "archiving" if raw_state == "running" else raw_state
        return {
            "task_id": task_id,
            "archive_operation_id": op.get("archive_operation_id"),
            "archive_name": op.get("archive_name"),
            "state": state,
            "remote_revision": int(meta.get("remote_revision") or 0),
        }

    def archive_task(self, task_id: str) -> tuple[dict[str, Any], int]:
        meta = self.store.get(task_id)
        op = meta.get("archive_operation")
        if isinstance(op, Mapping) and op.get("state") in {"running", "completed"}:
            if meta.get("state") in {schemas.TaskState.ARCHIVING.value, schemas.TaskState.ARCHIVED.value}:
                return self._archive_payload(task_id, meta, op), 200
        if self._is_task_active(meta):
            raise _conflict("任务仍在执行，不能归档", task_id=task_id)
        if self.executor is not None and self.executor.run_of(task_id) is not None:
            raise _conflict("任务仍在执行，不能归档", task_id=task_id)
        try:
            lock_context = self.locks.acquire(task_id)
        except TaskBusy:
            raise _conflict("任务有其他操作正在执行", task_id=task_id) from None
        with lock_context:
            meta = self.store.get(task_id)
            existing_op = meta.get("archive_operation")
            if isinstance(existing_op, Mapping) and existing_op.get("state") in {
                "running",
                "completed",
            }:
                if meta.get("state") in {
                    schemas.TaskState.ARCHIVING.value,
                    schemas.TaskState.ARCHIVED.value,
                }:
                    return self._archive_payload(task_id, meta, existing_op), 200
            if self._is_task_active(meta):
                raise _conflict("任务仍在执行，不能归档", task_id=task_id)
            self._ensure_history_root()
            archive_name = self._archive_name_for(meta, task_id)
            operation_id = str(uuid.uuid4())
            previous_state = str(meta.get("state") or schemas.TaskState.IDLE.value)
            operation = {
                "archive_operation_id": operation_id,
                "archive_name": archive_name,
                "state": "running",
                "started_at": float(self.clock()),
                "finished_at": None,
                "error": None,
                "previous_state": previous_state,
            }
            meta = self.store.update(
                task_id,
                state=schemas.TaskState.ARCHIVING.value,
                archive_operation=operation,
            )
            thread = threading.Thread(
                target=self._run_archive,
                args=(task_id, operation_id, archive_name, previous_state),
                name=f"vl-archive-{task_id[:8]}",
                daemon=True,
            )
            with self._guard:
                self._archive_threads[operation_id] = thread
            thread.start()
            return self._archive_payload(task_id, meta, operation), 202

    @staticmethod
    def _copy_regular(src: Path, dst: Path) -> None:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        input_fd = os.open(src, flags)
        try:
            with os.fdopen(input_fd, "rb") as reader:
                output_fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(output_fd, "wb") as writer:
                    shutil.copyfileobj(reader, writer, length=1024 * 1024)
                    writer.flush()
                    os.fsync(writer.fileno())
        except BaseException:
            try:
                dst.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def _run_archive(
        self, task_id: str, operation_id: str, archive_name: str, previous_state: str
    ) -> None:
        staging = self.history_root / f".staging-{operation_id}"
        try:
            task_dir = self.store.task_dir(task_id)
            output = self._output_dir(task_dir)
            artifacts = self.list_artifacts(task_id)
            now = float(self.clock())
            self.history_root.mkdir(mode=0o700, parents=True, exist_ok=True)
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
            staging.mkdir(mode=0o700)
            copied: list[dict[str, Any]] = []
            for item in artifacts:
                name = str(item["name"])
                if not is_safe_segment(name) or name.startswith("."):
                    continue
                src = (output / name) if output is not None else None
                if src is None or src.is_symlink() or not src.is_file():
                    continue
                try:
                    resolved = src.resolve()
                    if output is None or not resolved.is_relative_to(output.resolve()):
                        continue
                    self._copy_regular(src, staging / name)
                except OSError:
                    continue
                copied.append(dict(item))
            metadata = {
                "archive_name": archive_name,
                "task_id": task_id,
                "archive_operation_id": operation_id,
                "label": self.store.get(task_id).get("label"),
                "created_at": now,
                "archived_at": now,
                "artifacts": copied,
            }
            meta_path = staging / ARCHIVE_META_FILE
            fd = os.open(meta_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(metadata, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            final = self.history_root / archive_name
            if final.exists() or final.is_symlink():
                raise RuntimeError("归档目标已存在")
            os.replace(staging, final)

            def complete(meta: dict[str, Any]) -> dict[str, Any]:
                operation = meta.get("archive_operation")
                if not isinstance(operation, dict) or operation.get(
                    "archive_operation_id"
                ) != operation_id:
                    raise _ArchiveSuperseded
                if meta.get("state") != schemas.TaskState.ARCHIVING.value:
                    raise _ArchiveSuperseded
                operation = dict(operation)
                operation.update(
                    {
                        "state": "completed",
                        "finished_at": float(self.clock()),
                        "error": None,
                    }
                )
                meta["archive_operation"] = operation
                return meta

            self.store.update(
                task_id,
                complete,
                state=schemas.TaskState.ARCHIVED.value,
            )
        except Exception as exc:  # noqa: BLE001 - persisted as operation failure
            try:
                if staging.exists() and not staging.is_symlink():
                    shutil.rmtree(staging, ignore_errors=True)
            except OSError:
                pass

            def fail(meta: dict[str, Any]) -> dict[str, Any]:
                operation = meta.get("archive_operation")
                if not isinstance(operation, dict) or operation.get(
                    "archive_operation_id"
                ) != operation_id:
                    raise _ArchiveSuperseded
                operation = dict(operation)
                operation.update(
                    {
                        "state": "failed",
                        "finished_at": float(self.clock()),
                        "error": {
                            "code": schemas.ErrorCode.CHECKPOINT_INVALID.value,
                            "message": f"归档失败：{type(exc).__name__}",
                            "retryable": True,
                            "extra": {},
                        },
                    }
                )
                meta["archive_operation"] = operation
                return meta

            try:
                self.store.update(
                    task_id,
                    fail,
                    state=previous_state
                    if previous_state not in {schemas.TaskState.ARCHIVING.value}
                    else schemas.TaskState.INTERRUPTED.value,
                )
            except Exception:
                pass
        finally:
            with self._guard:
                self._archive_threads.pop(operation_id, None)

    def recover_archives(self) -> None:
        """Settle archive operations interrupted by a service restart."""
        for meta in self.store.all_metas():
            operation = meta.get("archive_operation")
            if not isinstance(operation, Mapping) or operation.get("state") != "running":
                continue
            task_id = str(meta.get("task_id") or "")
            operation_id = str(operation.get("archive_operation_id") or "")
            archive_name = str(operation.get("archive_name") or "")
            if not task_id or not operation_id:
                continue
            staging = self.history_root / f".staging-{operation_id}"
            try:
                if staging.exists() and not staging.is_symlink():
                    shutil.rmtree(staging, ignore_errors=True)
            except OSError:
                pass
            final = self.history_root / archive_name if archive_name else None
            if (
                final is not None
                and final.is_dir()
                and not final.is_symlink()
                and (final / ARCHIVE_META_FILE).is_file()
            ):
                def settle_complete(current: dict[str, Any]) -> dict[str, Any]:
                    op = current.get("archive_operation")
                    if not isinstance(op, dict) or op.get("archive_operation_id") != operation_id:
                        raise _ArchiveSuperseded
                    op = dict(op)
                    op.update(
                        {
                            "state": "completed",
                            "finished_at": float(self.clock()),
                            "error": None,
                        }
                    )
                    current["archive_operation"] = op
                    return current

                try:
                    self.store.update(
                        task_id,
                        settle_complete,
                        state=schemas.TaskState.ARCHIVED.value,
                    )
                except Exception:
                    pass
                continue

            def settle_failed(current: dict[str, Any]) -> dict[str, Any]:
                op = current.get("archive_operation")
                if not isinstance(op, dict) or op.get("archive_operation_id") != operation_id:
                    raise _ArchiveSuperseded
                op = dict(op)
                op.update(
                    {
                        "state": "failed",
                        "finished_at": float(self.clock()),
                        "error": {
                            "code": schemas.ErrorCode.CHECKPOINT_INVALID.value,
                            "message": "服务重启导致归档中断",
                            "retryable": True,
                            "extra": {},
                        },
                    }
                )
                current["archive_operation"] = op
                previous = op.get("previous_state")
                if current.get("state") == schemas.TaskState.ARCHIVING.value:
                    current["state"] = (
                        previous
                        if isinstance(previous, str)
                        and previous
                        and previous not in ACTIVE_STATES
                        and previous != schemas.TaskState.ARCHIVING.value
                        else schemas.TaskState.INTERRUPTED.value
                    )
                return current

            try:
                self.store.update(task_id, settle_failed)
            except Exception:
                pass

    def _resolve_archive(self, archive_name: str) -> Path:
        if not is_safe_segment(archive_name) or archive_name.startswith("."):
            raise _artifact_invalid("非法归档名", name=str(archive_name))
        root = self.history_root
        if root.is_symlink() or not root.resolve().is_dir():
            raise _artifact_missing(archive_name, what="归档")
        root_resolved = root.resolve()
        target = root / archive_name
        if target.is_symlink():
            raise _artifact_invalid("拒绝访问符号链接归档", name=archive_name)
        try:
            resolved = target.resolve()
        except OSError:
            raise _artifact_missing(archive_name, what="归档") from None
        if resolved.parent != root_resolved:
            raise _artifact_invalid("归档路径逃逸 history 目录", name=archive_name)
        if not resolved.is_dir():
            raise _artifact_missing(archive_name, what="归档")
        meta_path = target / ARCHIVE_META_FILE
        if meta_path.is_symlink() or not meta_path.is_file():
            raise _artifact_missing(archive_name, what="归档")
        return target

    @staticmethod
    def _archive_files(archive_dir: Path) -> list[dict[str, Any]]:
        stored: dict[str, dict[str, Any]] = {}
        meta_path = archive_dir / ARCHIVE_META_FILE
        try:
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and isinstance(payload.get("artifacts"), list):
                for item in payload["artifacts"]:
                    if isinstance(item, Mapping) and isinstance(item.get("name"), str):
                        stored[item["name"]] = dict(item)
        except (OSError, ValueError):
            stored = {}
        root = archive_dir.resolve()
        items: list[dict[str, Any]] = []
        try:
            entries = sorted(archive_dir.iterdir(), key=lambda item: item.name)
        except OSError:
            return []
        for entry in entries:
            name = entry.name
            if name.startswith(".") or entry.is_symlink() or not entry.is_file():
                continue
            try:
                resolved = entry.resolve()
                stat = entry.stat()
            except OSError:
                continue
            if not resolved.is_relative_to(root):
                continue
            descriptor = stored.get(name, {})
            kind = descriptor.get("kind")
            if kind not in {"subtitle", "video", "audio", "log"}:
                kind = kind_for_name(name)
            sha = descriptor.get("sha256")
            if not (isinstance(sha, str) and len(sha) == 64):
                sha = None
            items.append(
                {
                    "name": name,
                    "kind": kind,
                    "size_bytes": int(stat.st_size),
                    "sha256": sha,
                    "mtime": float(stat.st_mtime),
                    "is_placeholder": bool(descriptor.get("is_placeholder", False)),
                    "available": True,
                }
            )
        return items

    def list_history(self, *, limit: int = 50, offset: int = 0) -> dict[str, Any]:
        root = self.history_root
        items: list[dict[str, Any]] = []
        if root.is_dir() and not root.is_symlink():
            try:
                entries = sorted(root.iterdir(), key=lambda item: item.name)
            except OSError:
                entries = []
            for entry in entries:
                if entry.name.startswith(".") or entry.is_symlink() or not entry.is_dir():
                    continue
                meta_path = entry / ARCHIVE_META_FILE
                if meta_path.is_symlink() or not meta_path.is_file():
                    continue
                try:
                    payload = json.loads(meta_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if not isinstance(payload, dict):
                    continue
                artifacts = self._archive_files(entry)
                archived_at = payload.get("archived_at") or payload.get("created_at")
                try:
                    archived_at = float(archived_at)
                except (TypeError, ValueError):
                    try:
                        archived_at = float(entry.stat().st_mtime)
                    except OSError:
                        archived_at = 0.0
                label = payload.get("label")
                task_id = payload.get("task_id")
                items.append(
                    {
                        "archive_name": entry.name,
                        "task_id": task_id if isinstance(task_id, str) else None,
                        "label": label if isinstance(label, str) else None,
                        "created_at": archived_at,
                        "archived_at": archived_at,
                        "size_bytes": sum(int(item["size_bytes"]) for item in artifacts),
                        "artifacts": artifacts,
                    }
                )
        items.sort(key=lambda item: (-float(item["archived_at"]), item["archive_name"]))
        total = len(items)
        start = max(0, int(offset))
        count = max(1, min(int(limit), 200))
        return {
            "items": items[start : start + count],
            "total": total,
            "limit": count,
            "offset": start,
        }

    def download_history_file(
        self,
        archive_name: str,
        filename: str,
        *,
        range_header: str | None = None,
        disposition: str | None = None,
    ) -> FileStream:
        archive_dir = self._resolve_archive(archive_name)
        target = self._resolve_in_dir(archive_dir, filename, what="归档文件")
        return self._open_stream(
            target,
            filename=filename,
            range_header=range_header,
            disposition=disposition,
            default_inline=True,
        )

    def delete_history(self, archive_name: str) -> None:
        archive_dir = self._resolve_archive(archive_name)
        try:
            resolved = archive_dir.resolve()
            root = self.history_root.resolve()
            if resolved.parent != root or archive_dir.is_symlink():
                raise _artifact_invalid("归档路径逃逸 history 目录", name=archive_name)
            shutil.rmtree(archive_dir)
        except VlApiError:
            raise
        except OSError as exc:
            raise _artifact_invalid(
                f"归档删除失败：{type(exc).__name__}", name=archive_name
            ) from None

    # ---- lifecycle ---------------------------------------------------------

    def shutdown(self, timeout: float = 5.0) -> None:
        with self._guard:
            threads = list(self._archive_threads.values())
        deadline = time.monotonic() + max(0.0, timeout)
        for thread in threads:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))


class _ArchiveSuperseded(Exception):
    pass


__all__ = [
    "ARCHIVE_META_FILE",
    "DUBBING_DIRS",
    "DUBBING_FILES",
    "FileStream",
    "HISTORY_DIRNAME",
    "ArtifactService",
    "is_safe_segment",
    "kind_for_name",
]
