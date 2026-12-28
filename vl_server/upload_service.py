"""Chunked resumable uploads and serialized input preparation (T1-3).

An upload session lives in ``<task_dir>/uploads/<upload_id>/`` as an atomically
persisted ``session.json`` plus a sparse ``data.part``.  ``received_ranges`` is
the authoritative progress record: the file size is never used to infer it.

URL downloads run in a short-lived ``vl_server.input_worker`` subprocess so the
HTTP server never imports ``core.*``.  Every asynchronous result is applied
only when its ``input_operation_id`` is still the current one; late callbacks
are quarantined instead of overwriting a newer operation.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from . import schemas
from .auth import VlApiError
from .locks import TaskBusy, TaskOperationLocks
from .settings import (
    ServerSettings,
    _atomic_write_json,
    _validated_proxy,
    collect_config_secrets,
    enforce_private_permissions,
    redact_secrets,
    validate_cookies_source,
    validate_outbound_url,
    validate_server_local_path_allowed,
)
from .task_store import (
    TaskStore,
    capture_worker_identity,
    sanitize_segment,
)

UPLOADS_DIRNAME = "uploads"
URL_STAGING_DIRNAME = "url_staging"
QUARANTINE_DIRNAME = "quarantine"
COOKIES_DIRNAME = "cookies"
SESSION_FILE = "session.json"
DATA_FILE = "data.part"
MANIFEST_FILE = "output/input_manifest.json"
DEFAULT_CHUNK_SIZE = 8 * 1024 * 1024
MAX_CHUNK_BYTES = 64 * 1024 * 1024
DOWNLOAD_TIMEOUT_S = 6 * 3600

VIDEO_FORMATS = frozenset({"mp4", "mov", "avi", "mkv", "flv", "wmv", "webm"})
AUDIO_FORMATS = frozenset({"wav", "mp3", "flac", "m4a", "ogg", "opus", "aac"})
SUBTITLE_FORMATS = frozenset({"srt"})

_TIMELINE = re.compile(
    r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*"
    r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})"
)


def sha256_file(path: Path, *, block: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(block)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def merge_ranges(ranges: Iterable[Sequence[int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted((int(item[0]), int(item[1])) for item in ranges):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _ranges_out(ranges: Iterable[Sequence[int]]) -> list[schemas.UploadRangeOut]:
    return [
        schemas.UploadRangeOut(start=int(start), end=int(end)) for start, end in ranges
    ]


def _write_at(fd: int, data: memoryview, offset: int) -> None:
    """Write all bytes at ``offset``; ``os.pwrite`` is unavailable on Windows."""
    pwrite = getattr(os, "pwrite", None)
    written = 0
    length = len(data)
    while written < length:
        position = offset + written
        if pwrite is not None:
            written += pwrite(fd, data[written:], position)
        else:
            os.lseek(fd, position, os.SEEK_SET)
            written += os.write(fd, data[written:])


def _suffix(name: str) -> str:
    return Path(name).suffix.lower().lstrip(".")


def parse_srt_cues(content: bytes) -> list[tuple[float, float, str]]:
    """A strict-but-tolerant SRT parser used before publishing a subtitle."""
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = content.decode("gb18030")
        except UnicodeDecodeError:
            raise VlApiError(
                schemas.ErrorCode.CAPABILITY_NOT_SUPPORTED,
                "字幕文件必须是 UTF-8 或 GB18030 文本",
                extra={"field": "filename"},
            ) from None
    cues: list[tuple[float, float, str]] = []
    for block in re.split(r"\r?\n\s*\r?\n", text.strip()):
        lines = [line.rstrip("\r") for line in block.split("\n")]
        timeline_index = next(
            (index for index, line in enumerate(lines) if _TIMELINE.search(line)), None
        )
        if timeline_index is None:
            continue
        match = _TIMELINE.search(lines[timeline_index])
        assert match is not None
        start = (
            int(match.group(1)) * 3600
            + int(match.group(2)) * 60
            + int(match.group(3))
            + int(match.group(4).ljust(3, "0")) / 1000.0
        )
        end = (
            int(match.group(5)) * 3600
            + int(match.group(6)) * 60
            + int(match.group(7))
            + int(match.group(8).ljust(3, "0")) / 1000.0
        )
        body = "\n".join(lines[timeline_index + 1 :]).strip()
        if end < start:
            raise VlApiError(
                schemas.ErrorCode.CAPABILITY_NOT_SUPPORTED,
                "字幕时间轴非法：结束时间早于开始时间",
                extra={"field": "filename"},
            )
        cues.append((start, end, body))
    if not cues:
        raise VlApiError(
            schemas.ErrorCode.CAPABILITY_NOT_SUPPORTED,
            "字幕文件不包含合法的时间轴条目",
            extra={"field": "filename"},
        )
    starts = [cue[0] for cue in cues]
    if starts != sorted(starts):
        raise VlApiError(
            schemas.ErrorCode.CAPABILITY_NOT_SUPPORTED,
            "字幕条目必须按开始时间升序排列",
            extra={"field": "filename"},
        )
    return cues


def _validate_cookies_content(content: bytes) -> None:
    if not content or b"\x00" in content:
        raise VlApiError(
            schemas.ErrorCode.REVIEW_INVALID,
            "cookies 文件为空或包含二进制内容",
            extra={"field": "cookies_upload_id"},
        )
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        try:
            text = content.decode("latin-1")
        except UnicodeDecodeError:
            raise VlApiError(
                schemas.ErrorCode.REVIEW_INVALID, "cookies 文件无法解码"
            ) from None
    if "Netscape HTTP Cookie File" not in text and not any(
        "\t" in line for line in text.splitlines() if line.strip()
    ):
        raise VlApiError(
            schemas.ErrorCode.REVIEW_INVALID,
            "cookies 文件必须是 Netscape 或制表符分隔格式",
            extra={"field": "cookies_upload_id"},
        )


def _operation_digest(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        {key: payload.get(key) for key in ("url", "resolution", "cookies_upload_id", "proxy")},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


Downloader = Callable[[str, Path, str | None, str | None], Mapping[str, Any]]


class UploadService:
    """Owns upload sessions, the input manifest and URL/local input gating."""

    def __init__(
        self,
        store: TaskStore,
        settings: ServerSettings,
        *,
        locks: TaskOperationLocks | None = None,
        clock: Callable[[], float] | None = None,
        downloader: Downloader | None = None,
        python: str | None = None,
        repo_root: str | os.PathLike[str] | None = None,
        secrets: Iterable[str] = (),
        disk_free_fn: Callable[[Path], int] | None = None,
        download_timeout_s: float = DOWNLOAD_TIMEOUT_S,
    ) -> None:
        self.store = store
        self.settings = settings
        self.locks = locks or TaskOperationLocks()
        self.clock = clock or time.time
        self.downloader = downloader
        self.python = python or sys.executable
        self.repo_root = Path(repo_root or Path(__file__).resolve().parents[1])
        self.secrets = tuple(str(item) for item in secrets if item)
        self.disk_free_fn = disk_free_fn or (
            lambda path: int(shutil.disk_usage(path).free)
        )
        self.download_timeout_s = max(1.0, float(download_timeout_s))
        self._threads: list[threading.Thread] = []
        self._thread_guard = threading.Lock()
        self._active_procs: dict[
            tuple[str, str], tuple[subprocess.Popen, int | None]
        ] = {}
        self._proc_guard = threading.Lock()

    # ---- helpers -----------------------------------------------------------

    def update_secrets(self, secrets: Iterable[str]) -> None:
        self.secrets = tuple(str(item) for item in secrets if item)

    @contextmanager
    def _task_lock(self, task_id: str, *, wait: bool = False) -> Iterator[None]:
        try:
            with self.locks.acquire(task_id, blocking=wait):
                yield
        except TaskBusy:
            raise VlApiError(
                schemas.ErrorCode.UPLOAD_IN_USE,
                "任务已有输入或执行操作正在进行",
                extra={"task_id": task_id},
            ) from None

    def _now(self) -> float:
        return float(self.clock())

    def _secrets_for_task(self, task_id: str) -> tuple[str, ...]:
        """Global secrets plus this task's own ``config.yaml`` credentials (S4)."""
        try:
            task_dir = self.store.task_dir(task_id)
        except Exception:
            return self.secrets
        return self.secrets + collect_config_secrets(task_dir / "config.yaml")

    def _effective_proxy(self, request_proxy: str | None) -> str | None:
        """The proxy every layer of this download must use (R2/S2).

        A controlled egress deployment locks the configured proxy; otherwise an
        already validated request proxy wins, then the configured proxy.
        """
        if self.settings.url_egress_enforced:
            return self.settings.egress_proxy_url
        if request_proxy:
            return _validated_proxy(request_proxy)
        return self.settings.egress_proxy_url

    def _check_disk_quota(self, task_dir: Path, required_bytes: int = 0) -> None:
        """Fail with ``507`` when the node would drop below its free-space floor."""
        try:
            free = int(self.disk_free_fn(task_dir))
        except Exception:
            # A probe failure must not make the whole service unusable.
            return
        required = max(0, int(required_bytes))
        if free - required < int(self.settings.min_disk_free_bytes):
            raise VlApiError(
                schemas.ErrorCode.QUOTA_EXCEEDED,
                "磁盘可用空间不足",
                status_code=507,
                extra={
                    "free_bytes": free,
                    "required_bytes": required,
                    "min_disk_free_bytes": self.settings.min_disk_free_bytes,
                },
            )

    def has_active_download(self, task_id: str) -> bool:
        with self._proc_guard:
            return any(key[0] == task_id for key in self._active_procs)

    def _clear_input_error(self, task_id: str) -> None:
        """Drop a stale input error unless the task itself is in an error state."""
        meta = self.store.get(task_id)
        if (
            meta.get("state") != schemas.TaskState.ERROR.value
            and meta.get("error") is not None
        ):
            self.store.update(task_id, error=None)

    def _valid_subtitle_rel(self, task_dir: Path, value: Any) -> str | None:
        if not isinstance(value, str) or not value:
            return None
        raw = task_dir / value
        if raw.is_symlink():
            return None
        safe = self._safe_manifest_target(task_dir, value)
        if safe is None or not safe.is_file():
            return None
        try:
            return safe.relative_to(task_dir.resolve()).as_posix()
        except ValueError:
            return None

    def _quarantine_staging(
        self, task_dir: Path, operation_id: str, staging_dir: Path | None
    ) -> None:
        if staging_dir is None:
            return
        if staging_dir.is_symlink() or not staging_dir.is_dir():
            return
        try:
            if not any(staging_dir.iterdir()):
                shutil.rmtree(staging_dir, ignore_errors=True)
                return
        except OSError:
            return
        target_root = task_dir / UPLOADS_DIRNAME / QUARANTINE_DIRNAME
        target_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        label = sanitize_segment(f"{operation_id}-{uuid.uuid4().hex[:8]}")
        try:
            os.replace(staging_dir, target_root / label)
        except OSError:
            shutil.rmtree(staging_dir, ignore_errors=True)

    @staticmethod
    def _pgid_alive(pgid: int | None) -> bool:
        if pgid is None or os.name != "posix":
            return False
        try:
            os.killpg(int(pgid), 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False
        return True

    @staticmethod
    def _terminate_process_tree(
        proc: subprocess.Popen,
        *,
        pgid: int | None = None,
        grace_s: float = 2.0,
    ) -> None:
        """Stop a download and every process it spawned (FFmpeg included).

        The leader exiting is not enough: a descendant that ignores ``SIGTERM``
        must still be killed as a group before this returns (R17).
        """
        if os.name == "posix":
            group_id = pgid
            if group_id is None:
                if proc.poll() is None:
                    try:
                        group_id = os.getpgid(proc.pid)
                    except (ProcessLookupError, OSError):
                        group_id = proc.pid
                else:
                    group_id = proc.pid
            if proc.poll() is not None and not UploadService._pgid_alive(group_id):
                return
            try:
                os.killpg(int(group_id), signal.SIGTERM)
            except (ProcessLookupError, OSError):
                pass
            deadline = time.monotonic() + max(0.0, float(grace_s))
            while time.monotonic() < deadline:
                proc.poll()
                if proc.poll() is not None and not UploadService._pgid_alive(
                    group_id
                ):
                    return
                time.sleep(0.02)
            if proc.poll() is None or UploadService._pgid_alive(group_id):
                try:
                    os.killpg(int(group_id), signal.SIGKILL)
                except (ProcessLookupError, OSError):
                    pass
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                proc.poll()
                if proc.poll() is not None and not UploadService._pgid_alive(
                    group_id
                ):
                    return
                time.sleep(0.02)
            return
        # pragma: no cover - Windows has no process groups here
        if proc.poll() is not None:
            return
        try:
            proc.terminate()
        except OSError:
            pass
        try:
            proc.wait(timeout=2.0)
            return
        except subprocess.TimeoutExpired:
            pass
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass

    def _persist_download_worker(
        self, task_id: str, operation_id: str, identity: Mapping[str, Any]
    ) -> None:
        def mutate(meta: dict[str, Any]) -> dict[str, Any] | None:
            operation = meta.get("input_operation")
            if (
                not isinstance(operation, Mapping)
                or operation.get("input_operation_id") != operation_id
            ):
                return None
            updated = dict(operation)
            updated["worker"] = dict(identity)
            meta["input_operation"] = updated
            return meta

        try:
            self.store.update(task_id, mutate)
        except Exception:
            pass

    def _history_entry(self, operation: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "request_hash": operation.get("request_hash"),
            "state": operation.get("state"),
            "url": operation.get("url"),
            "error": operation.get("error"),
            "finished_at": operation.get("finished_at"),
        }

    def _staging_paths(self, task_dir: Path, operation_id: str) -> tuple[Path, Path]:
        staging_dir = (
            task_dir / UPLOADS_DIRNAME / URL_STAGING_DIRNAME
            / sanitize_segment(operation_id)
        )
        staging_output = staging_dir / "output"
        staging_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        staging_output.mkdir(mode=0o700, parents=True, exist_ok=True)
        enforce_private_permissions(staging_dir, is_dir=True)
        enforce_private_permissions(staging_output, is_dir=True)
        return staging_dir, staging_output

    def _uploads_root(self, task_id: str) -> Path:
        root = self.store.task_dir(task_id) / UPLOADS_DIRNAME
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        return root

    def _session_dir(self, task_id: str, upload_id: str) -> Path:
        if not schemas.UUID_PATTERN.fullmatch(str(upload_id)):
            raise VlApiError(
                schemas.ErrorCode.REMOTE_TASK_MISSING,
                f"上传会话不存在：{upload_id}",
                extra={"upload_id": str(upload_id)},
            )
        return self._uploads_root(task_id) / upload_id

    def _load_session(self, task_id: str, upload_id: str) -> dict[str, Any]:
        directory = self._session_dir(task_id, upload_id)
        path = directory / SESSION_FILE
        if path.is_symlink() or not path.exists():
            raise VlApiError(
                schemas.ErrorCode.REMOTE_TASK_MISSING,
                f"上传会话不存在：{upload_id}",
                extra={"upload_id": upload_id},
            )
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise VlApiError(
                schemas.ErrorCode.UPLOAD_SESSION_EXPIRED,
                "上传会话元数据损坏，请重新初始化",
                extra={"upload_id": upload_id},
            ) from None
        if not isinstance(payload, dict) or payload.get("upload_id") != upload_id:
            raise VlApiError(
                schemas.ErrorCode.UPLOAD_SESSION_EXPIRED,
                "上传会话元数据损坏，请重新初始化",
                extra={"upload_id": upload_id},
            )
        return payload

    def _save_session(self, task_id: str, session: Mapping[str, Any]) -> None:
        directory = self._session_dir(task_id, str(session["upload_id"]))
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        enforce_private_permissions(directory, is_dir=True)
        _atomic_write_json(directory / SESSION_FILE, dict(session))

    def _sessions(self, task_id: str) -> list[dict[str, Any]]:
        root = self._uploads_root(task_id)
        sessions: list[dict[str, Any]] = []
        for entry in sorted(root.iterdir()):
            if entry.is_symlink() or not entry.is_dir():
                continue
            if not schemas.UUID_PATTERN.fullmatch(entry.name):
                continue
            try:
                payload = json.loads((entry / SESSION_FILE).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(payload, dict):
                sessions.append(payload)
        return sessions

    def _expired(self, session: Mapping[str, Any]) -> bool:
        try:
            return float(session.get("expires_at") or 0) <= self._now()
        except (TypeError, ValueError):
            return True

    def _ensure_live(self, task_id: str, session: dict[str, Any]) -> None:
        if session.get("state") == "ready":
            return
        if session.get("state") in {"expired", "corrupt"}:
            # R15: the session is already terminal; keep meta.input_state in
            # sync before reporting 410 so a valid main input is not pinned
            # at ``uploading``.
            self._sync_input_state(task_id)
            raise VlApiError(
                schemas.ErrorCode.UPLOAD_SESSION_EXPIRED,
                "上传会话已失效，请重新初始化",
                extra={"upload_id": session.get("upload_id")},
            )
        if self._expired(session):
            if session.get("state") != "expired":
                session["state"] = "expired"
                self._save_session(task_id, session)
            self._sync_input_state(task_id)
            raise VlApiError(
                schemas.ErrorCode.UPLOAD_SESSION_EXPIRED,
                "上传会话已过期，请重新初始化",
                extra={"upload_id": session.get("upload_id")},
            )

    def _response(
        self, session: Mapping[str, Any], *, replay: bool
    ) -> schemas.UploadInitResponse:
        ranges = merge_ranges(session.get("received_ranges") or [])
        return schemas.UploadInitResponse(
            upload_id=str(session["upload_id"]),
            chunk_size=int(session["chunk_size"]),
            total_bytes=int(session["total_bytes"]),
            sha256=str(session["sha256"]),
            received_ranges=_ranges_out(ranges),
            bytes_received=sum(end - start for start, end in ranges),
            expires_at=float(session["expires_at"]),
            state=str(session.get("state") or "uploading"),
            idempotent_replay=replay,
        )

    def _manifest_path(self, task_id: str) -> Path:
        return self.store.task_dir(task_id) / MANIFEST_FILE

    def _safe_manifest_target(self, task_dir: Path, value: Any) -> Path | None:
        if not isinstance(value, str) or not value:
            return None
        try:
            resolved = (task_dir / value).resolve()
        except OSError:
            return None
        if not resolved.is_relative_to(task_dir.resolve()):
            return None
        return resolved

    def read_manifest(self, task_id: str) -> dict[str, Any] | None:
        path = self._manifest_path(task_id)
        if path.is_symlink() or not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(payload, dict):
            return None
        task_dir = self.store.task_dir(task_id)
        media = payload.get("path")
        if self._safe_manifest_target(task_dir, media) is None:
            return None
        subtitle = payload.get("subtitle")
        if subtitle is not None and self._safe_manifest_target(task_dir, subtitle) is None:
            return None
        return payload

    def _write_manifest(self, task_id: str, payload: Mapping[str, Any]) -> None:
        task_dir = self.store.task_dir(task_id)
        target = task_dir / MANIFEST_FILE
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.parent / f".{target.name}.{uuid.uuid4().hex}.tmp"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(temporary, flags, 0o600)
        try:
            if hasattr(os, "fchmod"):
                os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(dict(payload), handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)

    def _remove_manifest(self, task_id: str) -> dict[str, Any] | None:
        manifest = self.read_manifest(task_id)
        try:
            self._manifest_path(task_id).unlink()
        except OSError:
            pass
        return manifest

    def _mark_expired_sessions(self, task_id: str) -> bool:
        """Mark expired ``uploading`` sessions; return whether any changed."""
        marked = False
        for session in self._sessions(task_id):
            if session.get("state") != "uploading" or not self._expired(session):
                continue
            session["state"] = "expired"
            try:
                self._save_session(task_id, session)
            except OSError:
                pass
            marked = True
        return marked

    def _unfinished_uploads(self, task_id: str) -> list[dict[str, Any]]:
        self._mark_expired_sessions(task_id)
        return [
            session
            for session in self._sessions(task_id)
            if session.get("state") == "uploading"
        ]

    def _recompute_input_state(self, meta: Mapping[str, Any]) -> str:
        task_id = str(meta["task_id"])
        operation = meta.get("input_operation")
        if isinstance(operation, Mapping) and operation.get("state") == "downloading":
            return schemas.InputState.DOWNLOADING.value
        if self._unfinished_uploads(task_id):
            return schemas.InputState.UPLOADING.value
        manifest = self.read_manifest(task_id)
        if manifest is not None:
            path = self.store.task_dir(task_id) / str(manifest["path"])
            if path.is_file():
                return schemas.InputState.READY.value
        if isinstance(operation, Mapping) and operation.get("state") == "error":
            return schemas.InputState.ERROR.value
        return schemas.InputState.EMPTY.value

    def _sync_input_state(self, task_id: str) -> dict[str, Any]:
        meta = self.store.get(task_id)
        state = self._recompute_input_state(meta)
        if state != meta.get("input_state"):
            meta = self.store.update(task_id, input_state=state)
        return meta

    def assert_ready_for_run(self, task_id: str) -> dict[str, Any]:
        """Fail closed unless a validated main input is published and idle."""
        with self._task_lock(task_id):
            # R15: always recompute; ``_sync_input_state`` only writes when the
            # value actually changed, so this is both safe and idempotent.
            meta = self._sync_input_state(task_id)
            operation = meta.get("input_operation")
            if isinstance(operation, Mapping) and operation.get("state") == "downloading":
                raise VlApiError(
                    schemas.ErrorCode.INPUT_NOT_READY,
                    "URL 下载尚未完成",
                    extra={"task_id": task_id, "input_state": meta.get("input_state")},
                )
            if self._unfinished_uploads(task_id):
                raise VlApiError(
                    schemas.ErrorCode.INPUT_NOT_READY,
                    "仍有未完成的上传会话",
                    extra={"task_id": task_id, "input_state": meta.get("input_state")},
                )
            manifest = self.read_manifest(task_id)
            if meta.get("input_state") != schemas.InputState.READY.value or manifest is None:
                raise VlApiError(
                    schemas.ErrorCode.INPUT_NOT_READY,
                    "输入尚未就绪",
                    extra={"task_id": task_id, "input_state": meta.get("input_state")},
                )
            path = self.store.task_dir(task_id) / str(manifest["path"])
            if not path.is_file() or path.is_symlink():
                raise VlApiError(
                    schemas.ErrorCode.INPUT_NOT_READY,
                    "输入文件缺失，无法运行",
                    extra={"task_id": task_id},
                )
            return manifest

    # ---- upload lifecycle --------------------------------------------------

    def init(
        self, task_id: str, request: schemas.UploadInitRequest
    ) -> tuple[schemas.UploadInitResponse, bool]:
        with self._task_lock(task_id):
            meta = self.store.get(task_id)
            if meta["state"] in {
                schemas.TaskState.RUNNING.value,
                schemas.TaskState.PAUSED.value,
                schemas.TaskState.STOPPING.value,
            }:
                raise VlApiError(
                    schemas.ErrorCode.UPLOAD_IN_USE,
                    "任务执行中不接受新的输入上传",
                    extra={"task_id": task_id},
                )
            if meta.get("run_attempts"):
                raise VlApiError(
                    schemas.ErrorCode.REMOTE_STATE_CONFLICT,
                    "任务已运行过，不能替换输入；请复制为新任务",
                    status_code=409,
                    extra={"task_id": task_id},
                )
            if int(request.total_bytes) <= 0:
                raise VlApiError(
                    schemas.ErrorCode.CAPABILITY_NOT_SUPPORTED,
                    "total_bytes 必须大于 0",
                    extra={"field": "total_bytes"},
                )
            total_bytes = int(request.total_bytes)
            if total_bytes > int(self.settings.max_upload_bytes):
                raise VlApiError(
                    schemas.ErrorCode.QUOTA_EXCEEDED,
                    "文件超过节点允许的最大上传大小",
                    extra={
                        "field": "total_bytes",
                        "max_upload_bytes": self.settings.max_upload_bytes,
                    },
                )
            if request.kind == "subtitle" and total_bytes > int(
                self.settings.max_subtitle_bytes
            ):
                raise VlApiError(
                    schemas.ErrorCode.QUOTA_EXCEEDED,
                    "字幕文件超过允许的最大大小",
                    extra={
                        "field": "total_bytes",
                        "max_subtitle_bytes": self.settings.max_subtitle_bytes,
                    },
                )
            if request.kind == "cookies" and total_bytes > int(
                self.settings.max_cookies_bytes
            ):
                raise VlApiError(
                    schemas.ErrorCode.QUOTA_EXCEEDED,
                    "cookies 文件超过允许的最大大小",
                    extra={
                        "field": "total_bytes",
                        "max_cookies_bytes": self.settings.max_cookies_bytes,
                    },
                )
            chunk_size = int(request.chunk_size or DEFAULT_CHUNK_SIZE)
            if chunk_size > MAX_CHUNK_BYTES:
                raise VlApiError(
                    schemas.ErrorCode.CAPABILITY_NOT_SUPPORTED,
                    f"chunk_size 不能超过 {MAX_CHUNK_BYTES} 字节",
                    extra={"field": "chunk_size"},
                )
            if _suffix(request.filename) == "" and request.kind != "cookies":
                raise VlApiError(
                    schemas.ErrorCode.CAPABILITY_NOT_SUPPORTED,
                    "文件名缺少扩展名",
                    extra={"field": "filename"},
                )
            directory = self._session_dir(task_id, request.upload_id)
            session_path = directory / SESSION_FILE
            if session_path.exists():
                existing = self._load_session(task_id, request.upload_id)
                same = (
                    existing.get("filename") == request.filename
                    and existing.get("kind") == request.kind
                    and int(existing.get("total_bytes", -1)) == int(request.total_bytes)
                    and existing.get("sha256") == request.sha256
                    and int(existing.get("chunk_size", -1)) == chunk_size
                )
                if not same:
                    raise VlApiError(
                        schemas.ErrorCode.IDEMPOTENCY_CONFLICT,
                        "同一 upload_id 的上传参数不一致",
                        extra={"upload_id": request.upload_id},
                    )
                self._ensure_live(task_id, existing)
                return self._response(existing, replay=True), True
            task_dir = self.store.task_dir(task_id)
            active_sessions = [
                session
                for session in self._sessions(task_id)
                if not self._expired(session)
            ]
            if len(active_sessions) >= int(
                self.settings.max_upload_sessions_per_task
            ):
                raise VlApiError(
                    schemas.ErrorCode.QUOTA_EXCEEDED,
                    "任务的上传会话数量超过上限",
                    extra={
                        "max_upload_sessions_per_task": self.settings.max_upload_sessions_per_task
                    },
                )
            self._check_disk_quota(task_dir, total_bytes)
            if directory.exists() or directory.is_symlink():
                # A directory without a readable session is a torn previous
                # initialisation; it is safe to recreate before any chunk.
                shutil.rmtree(directory, ignore_errors=True)
            directory.mkdir(mode=0o700)
            fd = os.open(
                directory / DATA_FILE,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o600,
            )
            os.close(fd)
            session = {
                "upload_id": request.upload_id,
                "filename": request.filename,
                "kind": request.kind,
                "total_bytes": int(request.total_bytes),
                "sha256": request.sha256,
                "chunk_size": chunk_size,
                "received_ranges": [],
                "chunks": [],
                "state": "uploading",
                "created_at": self._now(),
                "updated_at": self._now(),
                "expires_at": self._now() + float(self.settings.upload_idle_timeout_s),
                "published_path": None,
            }
            self._save_session(task_id, session)
            self._sync_input_state(task_id)
            return self._response(session, replay=False), False

    def get(self, task_id: str, upload_id: str) -> schemas.UploadInitResponse:
        with self._task_lock(task_id, wait=True):
            session = self._load_session(task_id, upload_id)
            if session.get("state") != "ready" and self._expired(session):
                if session.get("state") != "expired":
                    session["state"] = "expired"
                    self._save_session(task_id, session)
                    self._sync_input_state(task_id)
                raise VlApiError(
                    schemas.ErrorCode.UPLOAD_SESSION_EXPIRED,
                    "上传会话已过期，请重新初始化",
                    extra={"upload_id": upload_id},
                )
            return self._response(session, replay=False)

    def put_chunk(
        self,
        task_id: str,
        upload_id: str,
        *,
        offset: int,
        chunk_sha256: str,
        data: bytes,
    ) -> schemas.UploadChunkResponse:
        with self._task_lock(task_id, wait=True):
            session = self._load_session(task_id, upload_id)
            self._ensure_live(task_id, session)
            if session.get("state") == "ready":
                raise VlApiError(
                    schemas.ErrorCode.UPLOAD_IN_USE,
                    "上传已完成，不能再写入分片",
                    extra={"upload_id": upload_id},
                )
            self._check_disk_quota(self.store.task_dir(task_id), len(data))
            chunk_size = int(session["chunk_size"])
            total = int(session["total_bytes"])
            offset = int(offset)
            length = len(data)
            if length <= 0:
                raise VlApiError(
                    schemas.ErrorCode.UPLOAD_OFFSET_CONFLICT,
                    "分片不能为空",
                    extra={"upload_id": upload_id},
                )
            if length > chunk_size:
                raise VlApiError(
                    schemas.ErrorCode.QUOTA_EXCEEDED,
                    "分片长度超过 chunk_size",
                    extra={"field": "Content-Length", "chunk_size": chunk_size},
                )
            if offset < 0 or offset % chunk_size != 0:
                raise VlApiError(
                    schemas.ErrorCode.UPLOAD_OFFSET_CONFLICT,
                    "分片 offset 必须按 chunk_size 对齐",
                    extra={"upload_id": upload_id, "offset": offset},
                )
            end = offset + length
            if end > total:
                raise VlApiError(
                    schemas.ErrorCode.UPLOAD_OFFSET_CONFLICT,
                    "分片越界",
                    extra={"upload_id": upload_id, "offset": offset},
                )
            if end < total and length != chunk_size:
                raise VlApiError(
                    schemas.ErrorCode.UPLOAD_OFFSET_CONFLICT,
                    "非末片长度必须等于 chunk_size",
                    extra={"upload_id": upload_id, "offset": offset},
                )
            digest = hashlib.sha256(data).hexdigest()
            if digest != str(chunk_sha256).lower():
                raise VlApiError(
                    schemas.ErrorCode.UPLOAD_HASH_MISMATCH,
                    "分片 SHA256 校验失败",
                    extra={"upload_id": upload_id, "offset": offset},
                )
            for record in session.get("chunks") or []:
                if (
                    int(record[0]) == offset
                    and int(record[1]) == length
                    and str(record[2]) == digest
                ):
                    ranges = merge_ranges(session.get("received_ranges") or [])
                    return schemas.UploadChunkResponse(
                        upload_id=upload_id,
                        offset=offset,
                        bytes_received=sum(item[1] - item[0] for item in ranges),
                        received_ranges=_ranges_out(ranges),
                        complete_eligible=ranges == [(0, total)],
                    )
            for start, stop in merge_ranges(session.get("received_ranges") or []):
                if offset < stop and start < end:
                    raise VlApiError(
                        schemas.ErrorCode.UPLOAD_OFFSET_CONFLICT,
                        "分片与已接收区间重叠且摘要不同",
                        extra={"upload_id": upload_id, "offset": offset},
                    )
            directory = self._session_dir(task_id, upload_id)
            data_path = directory / DATA_FILE
            if directory.is_symlink() or data_path.is_symlink():
                raise ValueError("上传会话目录或 data.part 不允许为符号链接")
            fd = os.open(
                data_path,
                os.O_WRONLY
                | os.O_CREAT
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_BINARY", 0),
                0o600,
            )
            try:
                _write_at(fd, memoryview(data), offset)
                os.fsync(fd)
            finally:
                os.close(fd)
            session["received_ranges"] = [
                [start, stop]
                for start, stop in merge_ranges(
                    list(session.get("received_ranges") or []) + [[offset, end]]
                )
            ]
            session.setdefault("chunks", []).append([offset, length, digest])
            session["updated_at"] = self._now()
            session["expires_at"] = self._now() + float(
                self.settings.upload_idle_timeout_s
            )
            self._save_session(task_id, session)
            ranges = merge_ranges(session["received_ranges"])
            return schemas.UploadChunkResponse(
                upload_id=upload_id,
                offset=offset,
                bytes_received=sum(item[1] - item[0] for item in ranges),
                received_ranges=_ranges_out(ranges),
                complete_eligible=ranges == [(0, total)],
            )

    def complete(self, task_id: str, upload_id: str) -> schemas.UploadInitResponse:
        with self._task_lock(task_id):
            session = self._load_session(task_id, upload_id)
            self._ensure_live(task_id, session)
            if session.get("state") == "ready":
                return self._response(session, replay=True)
            total = int(session["total_bytes"])
            ranges = merge_ranges(session.get("received_ranges") or [])
            if ranges != [(0, total)]:
                raise VlApiError(
                    schemas.ErrorCode.UPLOAD_INCOMPLETE,
                    "上传范围尚未覆盖完整文件",
                    extra={"upload_id": upload_id, "received_ranges": ranges},
                )
            directory = self._session_dir(task_id, upload_id)
            data_path = directory / DATA_FILE
            if not data_path.is_file() or data_path.is_symlink():
                raise VlApiError(
                    schemas.ErrorCode.UPLOAD_INCOMPLETE,
                    "上传数据文件缺失",
                    extra={"upload_id": upload_id},
                )
            actual = sha256_file(data_path)
            if actual != str(session["sha256"]).lower():
                session["state"] = "corrupt"
                self._save_session(task_id, session)
                # R15: keep meta.input_state consistent before reporting 422.
                self._sync_input_state(task_id)
                raise VlApiError(
                    schemas.ErrorCode.UPLOAD_HASH_MISMATCH,
                    "全文件 SHA256 校验失败",
                    extra={"upload_id": upload_id},
                )
            kind = str(session["kind"])
            self._validate_published_content(kind, session["filename"], data_path)
            meta = self.store.get(task_id)
            if meta.get("run_attempts"):
                raise VlApiError(
                    schemas.ErrorCode.REMOTE_STATE_CONFLICT,
                    "任务已运行过，不能替换输入；请复制为新任务",
                    status_code=409,
                    extra={"task_id": task_id},
                )
            operation = meta.get("input_operation")
            if (
                kind in {"media", "subtitle"}
                and isinstance(operation, Mapping)
                and operation.get("state") == "downloading"
            ):
                raise VlApiError(
                    schemas.ErrorCode.UPLOAD_IN_USE,
                    "URL 下载进行中，不能发布新的主输入",
                    extra={"task_id": task_id},
                )
            published = self._publish(task_id, meta, session)
            session["state"] = "ready"
            session["published_path"] = published
            session["updated_at"] = self._now()
            self._save_session(task_id, session)
            # S5: the published copy is authoritative; the staging data.part
            # must not keep doubling the disk footprint.
            data_path.unlink(missing_ok=True)
            self._clear_input_error(task_id)
            self._sync_input_state(task_id)
            return self._response(session, replay=False)

    def _validate_published_content(self, kind: str, filename: str, path: Path) -> None:
        suffix = _suffix(filename)
        if kind == "media":
            if suffix not in VIDEO_FORMATS | AUDIO_FORMATS:
                raise VlApiError(
                    schemas.ErrorCode.CAPABILITY_NOT_SUPPORTED,
                    f"不支持的媒体格式：{suffix or '无扩展名'}",
                    extra={"field": "filename"},
                )
        elif kind == "subtitle":
            if suffix not in SUBTITLE_FORMATS:
                raise VlApiError(
                    schemas.ErrorCode.CAPABILITY_NOT_SUPPORTED,
                    "字幕仅支持 SRT",
                    extra={"field": "filename"},
                )
            parse_srt_cues(path.read_bytes())
        else:
            _validate_cookies_content(path.read_bytes())

    def _publish(
        self, task_id: str, meta: Mapping[str, Any], session: Mapping[str, Any]
    ) -> str:
        task_dir = self.store.task_dir(task_id)
        kind = str(session["kind"])
        filename = sanitize_segment(str(session["filename"]))
        if kind == "cookies":
            target_dir = task_dir / COOKIES_DIRNAME
            target_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            relative = f"{COOKIES_DIRNAME}/{filename}"
        else:
            target_dir = task_dir / "output" / "input"
            target_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            relative = f"output/input/{filename}"
        if target_dir.is_symlink():
            raise VlApiError(
                schemas.ErrorCode.UPLOAD_IN_USE,
                "目标输入目录是符号链接，拒绝发布",
                extra={"task_id": task_id},
            )
        enforce_private_permissions(target_dir, is_dir=True)
        target = task_dir / relative
        if target.is_symlink():
            raise VlApiError(
                schemas.ErrorCode.UPLOAD_IN_USE,
                "目标输入文件是符号链接，拒绝覆盖",
                extra={"task_id": task_id},
            )
        temporary = target_dir / f".{filename}.{uuid.uuid4().hex}.tmp"
        source = self._session_dir(task_id, str(session["upload_id"])) / DATA_FILE
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        try:
            with source.open("rb") as reader:
                fd = os.open(temporary, flags, 0o600)
                if hasattr(os, "fchmod"):
                    os.fchmod(fd, 0o600)
                with os.fdopen(fd, "wb") as writer:
                    shutil.copyfileobj(reader, writer, length=1024 * 1024)
                    writer.flush()
                    os.fsync(writer.fileno())
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        if kind == "cookies":
            return relative
        manifest = self.read_manifest(task_id) or {}
        suffix = _suffix(filename)
        media_type = "video" if suffix in VIDEO_FORMATS else "audio"
        if kind == "media":
            payload: dict[str, Any] = {"path": relative, "type": media_type}
            subtitle = manifest.get("subtitle")
            if isinstance(subtitle, str) and (task_dir / subtitle).is_file():
                payload["subtitle"] = subtitle
            self._write_manifest(task_id, payload)
            self.store.update(
                task_id,
                input={
                    "kind": media_type,
                    "name": filename,
                    "title": Path(filename).stem,
                    "duration_s": None,
                    "sha256": session["sha256"],
                },
            )
        else:
            if (
                isinstance(manifest.get("path"), str)
                and manifest.get("type") in {"video", "audio"}
            ):
                payload = {
                    "path": manifest["path"],
                    "type": manifest["type"],
                    "subtitle": relative,
                }
                self._write_manifest(task_id, payload)
            else:
                payload = {"path": relative, "type": "subtitle", "subtitle": relative}
                self._write_manifest(task_id, payload)
                self.store.update(
                    task_id,
                    input={
                        "kind": "subtitle",
                        "name": filename,
                        "title": Path(filename).stem,
                        "duration_s": None,
                        "sha256": session["sha256"],
                    },
                )
        return relative

    # ---- URL input ---------------------------------------------------------

    def start_url(
        self, task_id: str, request: schemas.UrlInputRequest
    ) -> tuple[dict[str, Any], bool]:
        operation_id = request.input_operation_id
        digest = _operation_digest(
            {
                "url": request.url,
                "resolution": request.resolution,
                "cookies_upload_id": request.cookies_upload_id,
                "proxy": request.proxy,
            }
        )
        with self._task_lock(task_id):
            meta = self.store.get(task_id)
            if meta["state"] in {
                schemas.TaskState.RUNNING.value,
                schemas.TaskState.PAUSED.value,
                schemas.TaskState.STOPPING.value,
            }:
                raise VlApiError(
                    schemas.ErrorCode.UPLOAD_IN_USE,
                    "任务执行中不接受新的输入操作",
                    extra={"task_id": task_id},
                )
            task_dir = self.store.task_dir(task_id)
            self._check_disk_quota(task_dir, 0)
            validate_outbound_url(request.url, self.settings)
            if request.proxy:
                if self.settings.url_egress_enforced and (
                    request.proxy != self.settings.egress_proxy_url
                ):
                    raise VlApiError(
                        schemas.ErrorCode.PRIVATE_URL_DISABLED,
                        "受控 egress 模式禁止任务级代理覆写",
                        extra={"field": "proxy"},
                    )
                try:
                    _validated_proxy(request.proxy)
                except ValueError as exc:
                    raise VlApiError(
                        schemas.ErrorCode.CAPABILITY_NOT_SUPPORTED,
                        f"proxy 非法：{exc}",
                        extra={"field": "proxy"},
                    ) from None
            effective_proxy = self._effective_proxy(request.proxy)
            cookies: dict[str, Any] | None = None
            if request.cookies_upload_id is not None:
                validate_cookies_source(
                    self.settings, cookies_upload_id=request.cookies_upload_id
                )
                try:
                    cookies = self._load_session(task_id, request.cookies_upload_id)
                except VlApiError:
                    raise VlApiError(
                        schemas.ErrorCode.REVIEW_INVALID,
                        "cookies_upload_id 必须引用本任务已完成上传的 cookies",
                        extra={"field": "cookies_upload_id"},
                    ) from None
                if cookies.get("kind") != "cookies" or cookies.get("state") != "ready":
                    raise VlApiError(
                        schemas.ErrorCode.REVIEW_INVALID,
                        "cookies_upload_id 必须引用本任务已完成上传的 cookies",
                        extra={"field": "cookies_upload_id"},
                    )
            current = meta.get("input_operation")
            if isinstance(current, Mapping):
                if current.get("input_operation_id") == operation_id:
                    if current.get("request_hash") != digest:
                        raise VlApiError(
                            schemas.ErrorCode.IDEMPOTENCY_CONFLICT,
                            "同一 input_operation_id 的 URL 或参数不一致",
                            extra={"input_operation_id": operation_id},
                        )
                    return {
                        "task_id": task_id,
                        "input_operation_id": operation_id,
                        "input_state": meta.get("input_state"),
                        "remote_revision": meta["remote_revision"],
                        "idempotent_replay": True,
                    }, True
            history = meta.get("input_operations_history")
            if isinstance(history, Mapping):
                used = history.get(operation_id)
                if isinstance(used, Mapping):
                    if used.get("request_hash") != digest:
                        raise VlApiError(
                            schemas.ErrorCode.IDEMPOTENCY_CONFLICT,
                            "历史 input_operation_id 不能重新绑定不同 URL",
                            extra={"input_operation_id": operation_id},
                        )
                    state = str(used.get("state") or meta.get("input_state") or "")
                    return {
                        "task_id": task_id,
                        "input_operation_id": operation_id,
                        "input_state": (
                            state
                            if state in {item.value for item in schemas.InputState}
                            else meta.get("input_state")
                        ),
                        "remote_revision": meta["remote_revision"],
                        "idempotent_replay": True,
                    }, True
            if isinstance(current, Mapping):
                if current.get("state") == "downloading":
                    raise VlApiError(
                        schemas.ErrorCode.UPLOAD_IN_USE,
                        "已有 URL 下载进行中",
                        extra={"task_id": task_id},
                    )
                if current.get("state") != "error":
                    raise VlApiError(
                        schemas.ErrorCode.REMOTE_STATE_CONFLICT,
                        "当前输入已就绪；请先删除输入再更换 URL",
                        extra={"task_id": task_id},
                    )
            if meta.get("run_attempts"):
                raise VlApiError(
                    schemas.ErrorCode.REMOTE_STATE_CONFLICT,
                    "任务已运行过，失败输入不可就地替换；请复制为新任务",
                    extra={"task_id": task_id},
                )
            preserved_subtitle = self._valid_subtitle_rel(
                task_dir, (self.read_manifest(task_id) or {}).get("subtitle")
            )
            if preserved_subtitle is None and isinstance(current, Mapping):
                preserved_subtitle = self._valid_subtitle_rel(
                    task_dir, current.get("preserved_subtitle")
                )
            if isinstance(current, Mapping) and current.get("state") == "error":
                self._quarantine_failed_input(task_id, str(current.get("input_operation_id")))
            self._prepare_url_replacement(task_id)
            staging_dir, staging_output = self._staging_paths(task_dir, operation_id)
            operation = {
                "input_operation_id": operation_id,
                "kind": "url",
                "request_hash": digest,
                "url": request.url,
                "resolution": request.resolution,
                "cookies_upload_id": request.cookies_upload_id,
                "state": "downloading",
                "error": None,
                "worker": None,
                "started_at": self._now(),
                "finished_at": None,
                "staging_dir": str(staging_dir.relative_to(task_dir)),
                "preserved_subtitle": preserved_subtitle,
            }
            history_update = dict(meta.get("input_operations_history") or {})
            history_update[operation_id] = self._history_entry(operation)
            update_fields: dict[str, Any] = {
                "input_operation": operation,
                "input_state": "downloading",
                "input_operations_history": history_update,
            }
            if meta.get("state") != schemas.TaskState.ERROR.value:
                update_fields["error"] = None
            meta = self.store.update(task_id, **update_fields)
        cookies_path = (
            str(cookies.get("published_path") or "") or None
            if cookies is not None
            else None
        )
        thread = threading.Thread(
            target=self._download_worker,
            args=(
                task_id,
                operation_id,
                request.url,
                request.resolution,
                cookies_path,
                effective_proxy,
                staging_dir,
                staging_output,
            ),
            name=f"vl-input-{task_id[:8]}-{operation_id[:8]}",
            daemon=True,
        )
        with self._thread_guard:
            self._threads.append(thread)
        thread.start()
        return {
            "task_id": task_id,
            "input_operation_id": operation_id,
            "input_state": "downloading",
            "remote_revision": meta["remote_revision"],
            "idempotent_replay": False,
        }, False

    def _prepare_url_replacement(self, task_id: str) -> None:
        """Drop the previous main media but keep its uploaded subtitle file."""
        task_dir = self.store.task_dir(task_id)
        manifest = self.read_manifest(task_id)
        if manifest is None:
            return
        if manifest.get("type") in {"video", "audio"}:
            media = task_dir / str(manifest["path"])
            # The subtitle file itself stays on disk and is carried in
            # ``operation["preserved_subtitle"]``; the manifest is removed so a
            # failed download is not mistaken for a ready subtitle-only input.
            self._quarantine_paths(task_dir, [media])
            self._remove_manifest(task_id)
        # A pure-subtitle manifest stays: it is a valid main subtitle input.

    def _quarantine_failed_input(self, task_id: str, operation_id: str) -> None:
        task_dir = self.store.task_dir(task_id)
        manifest = self.read_manifest(task_id)
        paths: list[Path] = []
        if manifest is not None and manifest.get("type") in {"video", "audio"}:
            media = task_dir / str(manifest["path"])
            paths.append(media)
            for extra in task_dir.joinpath("output").glob(media.stem + ".*"):
                if extra.is_file() and extra.suffix.lower() in {
                    ".webp",
                    ".jpg",
                    ".jpeg",
                    ".png",
                }:
                    paths.append(extra)
        self._quarantine_paths(task_dir, paths, operation_id=operation_id)
        self._remove_manifest(task_id)

    def _quarantine_paths(
        self, task_dir: Path, paths: Sequence[Path], *, operation_id: str | None = None
    ) -> None:
        existing = [path for path in paths if path.exists() and not path.is_symlink()]
        if not existing:
            return
        label = sanitize_segment(operation_id or uuid.uuid4().hex)
        target = task_dir / "uploads" / "quarantine" / label
        target.mkdir(mode=0o700, parents=True, exist_ok=True)
        for path in existing:
            try:
                destination = target / path.name
                if destination.exists():
                    destination = target / f"{uuid.uuid4().hex[:8]}-{path.name}"
                os.replace(path, destination)
            except OSError:
                continue

    def _download_worker(
        self,
        task_id: str,
        operation_id: str,
        url: str,
        resolution: str | None,
        cookies_path: str | None = None,
        effective_proxy: str | None = None,
        staging_dir: Path | None = None,
        staging_output: Path | None = None,
    ) -> None:
        task_dir: Path | None = None
        published_target: Path | None = None
        try:
            task_dir = self.store.task_dir(task_id)
            result = self._run_downloader(
                task_id,
                operation_id,
                url,
                task_dir,
                resolution,
                cookies_path,
                effective_proxy,
                staging_output,
            )
            relative = str(result.get("path") or "")
            media_type = str(result.get("type") or "")
            title = str(result.get("title") or Path(relative).stem)
            duration = result.get("duration_s")
            safe_target = self._safe_manifest_target(task_dir, relative)
            if (
                media_type not in {"video", "audio"}
                or not relative
                or safe_target is None
                or (task_dir / relative).is_symlink()
            ):
                raise ValueError("下载结果缺少合法 path/type")
            with self._task_lock(task_id, wait=True):
                meta = self.store.get(task_id)
                operation = meta.get("input_operation")
                if (
                    not isinstance(operation, Mapping)
                    or operation.get("input_operation_id") != operation_id
                ):
                    # R11: a late callback must not publish anything.
                    self._quarantine_staging(task_dir, operation_id, staging_dir)
                    self._quarantine_paths(
                        task_dir, [safe_target], operation_id=operation_id
                    )
                    return
                published_relative, published_target = self._publish_downloaded_media(
                    task_dir,
                    safe_target,
                    staging_output,
                    operation_id,
                )
                if not published_target.is_file():
                    raise ValueError("下载结果文件不存在")
                subtitle = self._valid_subtitle_rel(
                    task_dir, operation.get("preserved_subtitle")
                )
                if subtitle is None:
                    subtitle = self._valid_subtitle_rel(
                        task_dir,
                        (self.read_manifest(task_id) or {}).get("subtitle"),
                    )
                payload: dict[str, Any] = {
                    "path": published_relative,
                    "type": media_type,
                }
                if subtitle:
                    payload["subtitle"] = subtitle
                self._write_manifest(task_id, payload)
                updated = dict(operation)
                updated.update(
                    {
                        "state": "ready",
                        "error": None,
                        "finished_at": self._now(),
                        "published_path": published_relative,
                        "worker": None,
                        "staging_dir": None,
                        "preserved_subtitle": subtitle,
                    }
                )
                history = dict(meta.get("input_operations_history") or {})
                history[operation_id] = self._history_entry(updated)
                fields: dict[str, Any] = {
                    "input_operation": updated,
                    "input_operations_history": history,
                    "input": {
                        "kind": media_type,
                        "name": Path(published_relative).name,
                        "title": title,
                        "duration_s": float(duration) if duration else None,
                        "sha256": None,
                    },
                }
                if meta.get("state") != schemas.TaskState.ERROR.value:
                    fields["error"] = None
                self.store.update(task_id, **fields)
                if staging_dir is not None:
                    shutil.rmtree(staging_dir, ignore_errors=True)
                self._sync_input_state(task_id)
        except BaseException as exc:  # noqa: BLE001 - persisted as structured error
            if task_dir is not None:
                if published_target is not None:
                    self._quarantine_paths(
                        task_dir, [published_target], operation_id=operation_id
                    )
                self._quarantine_staging(task_dir, operation_id, staging_dir)
            with self._task_lock(task_id, wait=True):
                meta = self.store.get(task_id)
                operation = meta.get("input_operation")
                if (
                    not isinstance(operation, Mapping)
                    or operation.get("input_operation_id") != operation_id
                ):
                    return
                code = (
                    exc.code.value
                    if isinstance(exc, VlApiError)
                    else schemas.ErrorCode.INPUT_DOWNLOAD_FAILED.value
                )
                message = (
                    exc.message
                    if isinstance(exc, VlApiError)
                    else f"URL 下载失败：{type(exc).__name__}"
                )
                secrets = self._secrets_for_task(task_id)
                if effective_proxy:
                    secrets = secrets + (effective_proxy,)
                message = redact_secrets(message, secrets)
                error_detail = {
                    "code": code,
                    "message": message,
                    "retryable": False,
                    "extra": {},
                }
                updated = dict(operation)
                updated.update(
                    {
                        "state": "error",
                        "error": error_detail,
                        "finished_at": self._now(),
                        "worker": None,
                        "staging_dir": None,
                    }
                )
                history = dict(meta.get("input_operations_history") or {})
                history[operation_id] = self._history_entry(updated)
                fields: dict[str, Any] = {
                    "input_operation": updated,
                    "input_operations_history": history,
                    "input_state": "error",
                }
                # R13: expose the asynchronous input failure through the
                # public TaskStatusOut.error unless an execution error owns it.
                if meta.get("state") != schemas.TaskState.ERROR.value:
                    fields["error"] = error_detail
                self.store.update(task_id, **fields)

    def _publish_downloaded_media(
        self,
        task_dir: Path,
        safe_target: Path,
        staging_output: Path | None,
        operation_id: str,
    ) -> tuple[str, Path]:
        """Move a staging download into ``output/`` and return its manifest path."""
        output_root = (task_dir / "output").resolve()
        in_staging = False
        if staging_output is not None:
            try:
                in_staging = safe_target.is_relative_to(staging_output.resolve())
            except OSError:
                in_staging = False
        if in_staging:
            name = sanitize_segment(safe_target.name)
            output_dir = task_dir / "output"
            output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            enforce_private_permissions(output_dir, is_dir=True)
            final_target = output_dir / name
            if final_target.exists() or final_target.is_symlink():
                self._quarantine_paths(
                    task_dir, [final_target], operation_id=operation_id
                )
            os.replace(safe_target, final_target)
            return f"output/{name}", final_target
        if not safe_target.is_relative_to(output_root):
            raise ValueError("下载结果不在 output 目录")
        try:
            relative = safe_target.relative_to(task_dir.resolve()).as_posix()
        except ValueError:
            raise ValueError("下载结果路径非法") from None
        return relative, safe_target

    def _run_downloader(
        self,
        task_id: str,
        operation_id: str,
        url: str,
        task_dir: Path,
        resolution: str | None,
        cookies_path: str | None = None,
        effective_proxy: str | None = None,
        staging_output: Path | None = None,
    ) -> Mapping[str, Any]:
        if self.downloader is not None:
            return self.downloader(url, task_dir, resolution, cookies_path)
        uploads_dir = task_dir / "uploads"
        uploads_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        enforce_private_permissions(uploads_dir, is_dir=True)
        result_path = uploads_dir / f"download-{uuid.uuid4().hex}.result.json"
        spec_path = uploads_dir / f"download-{uuid.uuid4().hex}.spec.json"
        log_path = uploads_dir / f"download-{uuid.uuid4().hex}.log"
        spec = {
            "task_dir": str(task_dir),
            "url": url,
            "resolution": resolution,
            "cookies_path": cookies_path,
            "result": str(result_path),
            "proxy": effective_proxy,
            "allow_private_urls": bool(self.settings.allow_private_urls),
            "url_egress_enforced": bool(self.settings.url_egress_enforced),
            "output_dir": str(staging_output or (task_dir / "output")),
            "max_filesize": int(self.settings.max_upload_bytes),
        }
        _atomic_write_json(spec_path, spec)
        env = dict(os.environ)
        for key in list(env):
            if key == "VL_API_TOKEN" or key.startswith("VL_SERVER_"):
                env.pop(key, None)
        proxy_keys = (
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "http_proxy",
            "https_proxy",
            "all_proxy",
            "NO_PROXY",
            "no_proxy",
        )
        if effective_proxy:
            for key in proxy_keys:
                env[key] = effective_proxy
            # A derived FFmpeg fragment fetch must never bypass the egress proxy.
            env["NO_PROXY"] = ""
            env["no_proxy"] = ""
        else:
            for key in proxy_keys:
                env.pop(key, None)
        env["PYTHONPATH"] = str(self.repo_root) + (
            os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )
        env["PYTHONUNBUFFERED"] = "1"
        log_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        proc: subprocess.Popen | None = None
        pgid: int | None = None
        try:
            log_fd = os.open(log_path, log_flags, 0o600)
            if hasattr(os, "fchmod"):
                os.fchmod(log_fd, 0o600)
            with os.fdopen(log_fd, "wb") as log:
                proc = subprocess.Popen(
                    [self.python, "-m", "vl_server.input_worker", str(spec_path)],
                    cwd=str(task_dir),
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=(os.name != "nt"),
                )
                identity = capture_worker_identity(proc.pid, clock=self.clock)
                pgid = int(identity.pgid)
                with self._proc_guard:
                    self._active_procs[(task_id, operation_id)] = (proc, pgid)
                self._persist_download_worker(
                    task_id, operation_id, identity.as_dict()
                )
                try:
                    proc.wait(timeout=self.download_timeout_s)
                except subprocess.TimeoutExpired:
                    self._terminate_process_tree(proc, pgid=pgid)
                    raise VlApiError(
                        schemas.ErrorCode.NODE_TIMEOUT, "URL 下载超时"
                    ) from None
            if proc.returncode != 0:
                tail = ""
                try:
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[-800:]
                except OSError:
                    pass
                secrets = self._secrets_for_task(task_dir.name)
                if effective_proxy:
                    secrets = secrets + (effective_proxy,)
                tail = redact_secrets(tail, secrets)
                raise VlApiError(
                    schemas.ErrorCode.INPUT_DOWNLOAD_FAILED,
                    f"URL 下载进程失败（exit={proc.returncode}）{('：' + tail) if tail else ''}",
                )
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("input worker 结果不是对象")
            return payload
        finally:
            if proc is not None and (
                proc.poll() is None or self._pgid_alive(pgid)
            ):
                # R17: the leader may have exited while a same-group descendant
                # still runs; confirm the whole group is gone.
                self._terminate_process_tree(proc, pgid=pgid)
            with self._proc_guard:
                self._active_procs.pop((task_id, operation_id), None)
            spec_path.unlink(missing_ok=True)
            result_path.unlink(missing_ok=True)
            log_path.unlink(missing_ok=True)

    # ---- local input / delete ---------------------------------------------

    def _copy_local_private(self, source: Path, target_dir: Path, name: str) -> Path:
        target_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        if target_dir.is_symlink():
            raise VlApiError(
                schemas.ErrorCode.UPLOAD_IN_USE,
                "目标输入目录是符号链接，拒绝覆盖",
                extra={"path": str(target_dir)},
            )
        enforce_private_permissions(target_dir, is_dir=True)
        target = target_dir / name
        if target.is_symlink():
            raise VlApiError(
                schemas.ErrorCode.UPLOAD_IN_USE,
                "目标输入路径是符号链接，拒绝覆盖",
                extra={"path": str(target)},
            )
        temporary = target_dir / f".{name}.{uuid.uuid4().hex}.tmp"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        try:
            with source.open("rb") as reader:
                fd = os.open(temporary, flags, 0o600)
                if hasattr(os, "fchmod"):
                    os.fchmod(fd, 0o600)
                with os.fdopen(fd, "wb") as writer:
                    shutil.copyfileobj(reader, writer, length=1024 * 1024)
                    writer.flush()
                    os.fsync(writer.fileno())
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        return target

    def _import_local_subtitle(
        self, task_id: str, task_dir: Path, source: Path
    ) -> str:
        if source.is_symlink() or not source.is_file():
            raise VlApiError(
                schemas.ErrorCode.CAPABILITY_NOT_SUPPORTED,
                "附属字幕必须是存在的普通文件",
                extra={"field": "subtitle_path"},
            )
        size = source.stat().st_size
        if size <= 0 or size > int(self.settings.max_subtitle_bytes):
            raise VlApiError(
                schemas.ErrorCode.QUOTA_EXCEEDED,
                "附属字幕大小非法或超过配额",
                extra={"field": "subtitle_path"},
            )
        parse_srt_cues(source.read_bytes())
        self._check_disk_quota(task_dir, size)
        target = self._copy_local_private(
            source, task_dir / "output" / "input", sanitize_segment(source.name)
        )
        relative = f"output/input/{target.name}"
        manifest = self.read_manifest(task_id) or {}
        if (
            isinstance(manifest.get("path"), str)
            and manifest.get("type") in {"video", "audio"}
        ):
            self._write_manifest(
                task_id,
                {
                    "path": manifest["path"],
                    "type": manifest["type"],
                    "subtitle": relative,
                },
            )
        else:
            self._write_manifest(
                task_id,
                {"path": relative, "type": "subtitle", "subtitle": relative},
            )
            self.store.update(
                task_id,
                input={
                    "kind": "subtitle",
                    "name": target.name,
                    "title": target.stem,
                    "duration_s": None,
                    "sha256": sha256_file(target),
                },
            )
        return relative

    def _import_local_cookies(
        self, task_id: str, task_dir: Path, source: Path
    ) -> tuple[str, str]:
        if source.is_symlink() or not source.is_file():
            raise VlApiError(
                schemas.ErrorCode.CAPABILITY_NOT_SUPPORTED,
                "cookies 必须是存在的普通文件",
                extra={"field": "cookies_path"},
            )
        size = source.stat().st_size
        if size <= 0 or size > int(self.settings.max_cookies_bytes):
            raise VlApiError(
                schemas.ErrorCode.QUOTA_EXCEEDED,
                "cookies 大小非法或超过配额",
                extra={"field": "cookies_path"},
            )
        _validate_cookies_content(source.read_bytes())
        self._check_disk_quota(task_dir, size)
        active_sessions = [
            session for session in self._sessions(task_id) if not self._expired(session)
        ]
        if len(active_sessions) >= int(self.settings.max_upload_sessions_per_task):
            raise VlApiError(
                schemas.ErrorCode.QUOTA_EXCEEDED,
                "任务的上传会话数量超过上限",
                extra={
                    "max_upload_sessions_per_task": self.settings.max_upload_sessions_per_task
                },
            )
        target = self._copy_local_private(
            source, task_dir / COOKIES_DIRNAME, sanitize_segment(source.name)
        )
        relative = f"{COOKIES_DIRNAME}/{target.name}"
        upload_id = str(uuid.uuid4())
        now = self._now()
        session = {
            "upload_id": upload_id,
            "filename": target.name,
            "kind": "cookies",
            "total_bytes": size,
            "sha256": sha256_file(target),
            "chunk_size": DEFAULT_CHUNK_SIZE,
            "received_ranges": [[0, size]],
            "chunks": [],
            "state": "ready",
            "created_at": now,
            "updated_at": now,
            "expires_at": now + float(self.settings.upload_idle_timeout_s),
            "published_path": relative,
        }
        self._save_session(task_id, session)
        return relative, upload_id

    def local_input(
        self, task_id: str, request: schemas.LocalInputRequest
    ) -> dict[str, Any]:
        validate_server_local_path_allowed(self.settings)
        with self._task_lock(task_id):
            meta = self.store.get(task_id)
            if meta["state"] in {
                schemas.TaskState.RUNNING.value,
                schemas.TaskState.PAUSED.value,
                schemas.TaskState.STOPPING.value,
            }:
                raise VlApiError(
                    schemas.ErrorCode.UPLOAD_IN_USE,
                    "任务执行中不接受新的输入操作",
                    extra={"task_id": task_id},
                )
            if meta.get("run_attempts"):
                raise VlApiError(
                    schemas.ErrorCode.REMOTE_STATE_CONFLICT,
                    "任务已运行过，不能替换输入；请复制为新任务",
                    status_code=409,
                    extra={"task_id": task_id},
                )
            if request.kind == "subtitle" and request.subtitle_path:
                raise VlApiError(
                    schemas.ErrorCode.CAPABILITY_NOT_SUPPORTED,
                    "主输入已经是字幕，不能再指定附属 subtitle_path",
                    extra={"field": "subtitle_path"},
                )
            if request.kind == "cookies" and request.cookies_path:
                raise VlApiError(
                    schemas.ErrorCode.CAPABILITY_NOT_SUPPORTED,
                    "主输入已经是 cookies，不能再指定附属 cookies_path",
                    extra={"field": "cookies_path"},
                )
            # Validate auxiliary sources before publishing the main input so a
            # bad subtitle/cookies file cannot leave a half-applied request.
            if request.subtitle_path:
                aux = Path(request.subtitle_path)
                if aux.is_symlink() or not aux.is_file():
                    raise VlApiError(
                        schemas.ErrorCode.CAPABILITY_NOT_SUPPORTED,
                        "附属字幕必须是存在的普通文件",
                        extra={"field": "subtitle_path"},
                    )
                aux_size = aux.stat().st_size
                if aux_size <= 0 or aux_size > int(self.settings.max_subtitle_bytes):
                    raise VlApiError(
                        schemas.ErrorCode.QUOTA_EXCEEDED,
                        "附属字幕大小非法或超过配额",
                        extra={"field": "subtitle_path"},
                    )
                parse_srt_cues(aux.read_bytes())
            if request.cookies_path:
                aux = Path(request.cookies_path)
                if aux.is_symlink() or not aux.is_file():
                    raise VlApiError(
                        schemas.ErrorCode.CAPABILITY_NOT_SUPPORTED,
                        "cookies 必须是存在的普通文件",
                        extra={"field": "cookies_path"},
                    )
                aux_size = aux.stat().st_size
                if aux_size <= 0 or aux_size > int(self.settings.max_cookies_bytes):
                    raise VlApiError(
                        schemas.ErrorCode.QUOTA_EXCEEDED,
                        "cookies 大小非法或超过配额",
                        extra={"field": "cookies_path"},
                    )
                _validate_cookies_content(aux.read_bytes())
            source = Path(request.path)
            if source.is_symlink() or not source.is_file():
                raise VlApiError(
                    schemas.ErrorCode.CAPABILITY_NOT_SUPPORTED,
                    "本地输入必须是存在的普通文件",
                    extra={"field": "path"},
                )
            size = source.stat().st_size
            if size <= 0 or size > self.settings.max_upload_bytes:
                raise VlApiError(
                    schemas.ErrorCode.QUOTA_EXCEEDED,
                    "本地输入大小非法或超过配额",
                    extra={"field": "path"},
                )
            if request.kind == "cookies":
                if size > int(self.settings.max_cookies_bytes):
                    raise VlApiError(
                        schemas.ErrorCode.QUOTA_EXCEEDED,
                        "cookies 大小超过配额",
                        extra={"field": "path"},
                    )
                _validate_cookies_content(source.read_bytes())
            elif request.kind == "subtitle":
                if size > int(self.settings.max_subtitle_bytes):
                    raise VlApiError(
                        schemas.ErrorCode.QUOTA_EXCEEDED,
                        "字幕大小超过配额",
                        extra={"field": "path"},
                    )
                parse_srt_cues(source.read_bytes())
            else:
                suffix = _suffix(source.name)
                if suffix not in VIDEO_FORMATS | AUDIO_FORMATS:
                    raise VlApiError(
                        schemas.ErrorCode.CAPABILITY_NOT_SUPPORTED,
                        f"不支持的媒体格式：{suffix or '无扩展名'}",
                        extra={"field": "path"},
                    )
            task_dir = self.store.task_dir(task_id)
            self._check_disk_quota(task_dir, size)
            if request.kind == "cookies":
                target_dir = task_dir / COOKIES_DIRNAME
                relative = f"{COOKIES_DIRNAME}/{sanitize_segment(source.name)}"
            else:
                target_dir = task_dir / "output" / "input"
                relative = f"output/input/{sanitize_segment(source.name)}"
            target = self._copy_local_private(
                source, target_dir, sanitize_segment(source.name)
            )
            manifest = self.read_manifest(task_id) or {}
            if request.kind == "subtitle":
                if (
                    isinstance(manifest.get("path"), str)
                    and manifest.get("type") in {"video", "audio"}
                ):
                    self._write_manifest(
                        task_id,
                        {
                            "path": manifest["path"],
                            "type": manifest["type"],
                            "subtitle": relative,
                        },
                    )
                else:
                    self._write_manifest(
                        task_id,
                        {"path": relative, "type": "subtitle", "subtitle": relative},
                    )
                    self.store.update(
                        task_id,
                        input={
                            "kind": "subtitle",
                            "name": target.name,
                            "title": target.stem,
                            "duration_s": None,
                            "sha256": sha256_file(target),
                        },
                    )
            elif request.kind != "cookies":
                media_type = "video" if _suffix(target.name) in VIDEO_FORMATS else "audio"
                payload: dict[str, Any] = {"path": relative, "type": media_type}
                subtitle = self._valid_subtitle_rel(task_dir, manifest.get("subtitle"))
                if subtitle:
                    payload["subtitle"] = subtitle
                self._write_manifest(task_id, payload)
                self.store.update(
                    task_id,
                    input={
                        "kind": media_type,
                        "name": target.name,
                        "title": target.stem,
                        "duration_s": None,
                        "sha256": sha256_file(target),
                    },
                )
            response: dict[str, Any] = {
                "task_id": task_id,
                "input_state": meta["input_state"],
                "remote_revision": meta["remote_revision"],
                "path": relative,
            }
            if request.subtitle_path:
                response["subtitle_path"] = self._import_local_subtitle(
                    task_id, task_dir, Path(request.subtitle_path)
                )
            if request.cookies_path:
                cookies_relative, cookies_upload_id = self._import_local_cookies(
                    task_id, task_dir, Path(request.cookies_path)
                )
                response["cookies_path"] = cookies_relative
                response["cookies_upload_id"] = cookies_upload_id
            self._clear_input_error(task_id)
            meta = self._sync_input_state(task_id)
            response["input_state"] = meta["input_state"]
            response["remote_revision"] = meta["remote_revision"]
            return response

    def delete_input(self, task_id: str) -> dict[str, Any]:
        with self._task_lock(task_id):
            meta = self.store.get(task_id)
            if meta["state"] in {
                schemas.TaskState.RUNNING.value,
                schemas.TaskState.PAUSED.value,
                schemas.TaskState.STOPPING.value,
            } or meta.get("worker") is not None:
                raise VlApiError(
                    schemas.ErrorCode.REMOTE_STATE_CONFLICT,
                    "存在活跃 Worker，不能清空输入",
                    extra={"task_id": task_id},
                )
            operation = meta.get("input_operation")
            if (
                isinstance(operation, Mapping)
                and operation.get("state") == "downloading"
            ) or self.has_active_download(task_id):
                raise VlApiError(
                    schemas.ErrorCode.REMOTE_STATE_CONFLICT,
                    "URL 下载进行中，不能清空输入",
                    status_code=409,
                    extra={"task_id": task_id},
                )
            if meta.get("run_attempts"):
                raise VlApiError(
                    schemas.ErrorCode.REMOTE_STATE_CONFLICT,
                    "任务已运行过；请复制为新任务或使用 from_scratch 重置",
                    extra={"task_id": task_id},
                )
            task_dir = self.store.task_dir(task_id)
            manifest = self._remove_manifest(task_id)
            if manifest is not None:
                for key in ("path", "subtitle"):
                    value = manifest.get(key)
                    if isinstance(value, str):
                        try:
                            (task_dir / value).unlink(missing_ok=True)
                        except OSError:
                            pass
            for entry in (task_dir / UPLOADS_DIRNAME).iterdir():
                if entry.is_symlink():
                    continue
                if entry.is_dir() and schemas.UUID_PATTERN.fullmatch(entry.name):
                    shutil.rmtree(entry, ignore_errors=True)
            cookies = task_dir / COOKIES_DIRNAME
            if cookies.is_dir():
                for entry in cookies.iterdir():
                    if entry.is_file() and not entry.is_symlink():
                        entry.unlink(missing_ok=True)
            updated = self.store.update(
                task_id,
                input_operation=None,
                input_state=schemas.InputState.EMPTY.value,
                input={
                    "kind": None,
                    "name": None,
                    "title": None,
                    "duration_s": None,
                    "sha256": None,
                },
                **(
                    {"error": None}
                    if meta.get("state") != schemas.TaskState.ERROR.value
                    else {}
                ),
            )
            return {
                "task_id": task_id,
                "input_state": updated["input_state"],
                "remote_revision": updated["remote_revision"],
            }

    def shutdown(self, timeout: float = 5.0) -> None:
        with self._proc_guard:
            procs = list(self._active_procs.values())
        for proc, pgid in procs:
            self._terminate_process_tree(proc, pgid=pgid)
        with self._thread_guard:
            threads = list(self._threads)
        for thread in threads:
            thread.join(timeout)


__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "Downloader",
    "UploadService",
    "merge_ranges",
    "parse_srt_cues",
    "sha256_file",
]
