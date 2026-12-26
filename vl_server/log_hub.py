"""Append-only event hub used by the VideoLingo worker and SSE endpoint.

All content events share one monotonically increasing sequence per task and are
written to ``<task_dir>/events.ndjson`` before any subscriber sees them.  The
in-memory ring is only an optimisation; evicted frames are re-read from disk.
"""

from __future__ import annotations

import codecs
import json
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from . import schemas

EVENTS_FILE = "events.ndjson"
CONTENT_EVENTS = frozenset({item.value for item in schemas.ContentEventType})
_READ_BLOCK = 64 * 1024


class LogHubError(RuntimeError):
    pass


class AttemptEnded(LogHubError):
    """A content event was written after that attempt's ``end`` barrier."""


@dataclass(frozen=True)
class Frame:
    seq: int
    event: str
    data: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {"seq": self.seq, "event": self.event, "data": dict(self.data)}


class LogHub:
    """Sequential event log with disk-first persistence and replay."""

    def __init__(
        self,
        task_dir: str | os.PathLike[str],
        *,
        max_frames: int = 5000,
        max_bytes: int = 2 * 1024 * 1024,
        secrets: Iterable[str] = (),
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.task_dir = Path(task_dir).resolve()
        self.path = self.task_dir / EVENTS_FILE
        self.task_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            os.chmod(self.task_dir, 0o700)
        except OSError:
            pass
        self.max_frames = max(1, int(max_frames))
        self.max_bytes = max(1, int(max_bytes))
        self.secrets = tuple(
            sorted({str(secret) for secret in secrets if secret}, key=len, reverse=True)
        )
        self._max_secret = max((len(secret) for secret in self.secrets), default=0)
        self._pattern = (
            re.compile("|".join(re.escape(secret) for secret in self.secrets))
            if self.secrets
            else None
        )
        self._clock = clock or time.time
        self._lock = threading.RLock()
        self._frames: deque[Frame] = deque()
        self._frame_bytes = 0
        self._latest_seq = 0
        self._ended: set[str] = set()
        self._subscribers: list[Callable[[Frame], None]] = []
        self._broadcast_queue: deque[Frame] = deque()
        self._broadcast_lock = threading.Lock()
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._pending = ""
        self._tail_attempt: str | None = None
        self._last_attempt = ""
        self._load()
        self._ensure_file_mode()

    # ---- persistence / loading --------------------------------------------

    def _ensure_file_mode(self) -> None:
        if not self.path.exists():
            try:
                fd = os.open(
                    self.path,
                    os.O_WRONLY | os.O_CREAT | os.O_APPEND,
                    0o600,
                )
                os.close(fd)
            except OSError:
                return
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    def _load(self) -> None:
        """Read the log line by line; repair a truncated first/last line."""
        if not self.path.exists():
            return
        with self.path.open("r+b") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            if size and self._tail_byte(handle) != b"\n":
                pos = self._last_newline(handle)
                handle.truncate(0 if pos < 0 else pos + 1)
                handle.flush()
                os.fsync(handle.fileno())
            handle.seek(0)
            for raw in handle:
                if not raw.endswith(b"\n"):
                    continue
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    continue
                if not isinstance(payload, Mapping):
                    continue
                seq = payload.get("seq")
                event = payload.get("event")
                body = payload.get("data")
                if not isinstance(seq, int) or seq < 1 or not isinstance(event, str):
                    continue
                if not isinstance(body, dict):
                    body = {}
                frame = Frame(seq=seq, event=event, data=body)
                self._remember(frame)
                self._latest_seq = max(self._latest_seq, seq)
                if event == "end":
                    attempt = body.get("run_attempt_id")
                    if isinstance(attempt, str) and attempt:
                        self._ended.add(attempt)

    @staticmethod
    def _tail_byte(handle: Any) -> bytes:
        handle.seek(-1, os.SEEK_END)
        return handle.read(1)

    @staticmethod
    def _last_newline(handle: Any) -> int:
        handle.seek(0, os.SEEK_END)
        position = handle.tell()
        while position > 0:
            start = max(0, position - _READ_BLOCK)
            handle.seek(start)
            block = handle.read(position - start)
            index = block.rfind(b"\n")
            if index >= 0:
                return start + index
            position = start
        return -1

    def _remember(self, frame: Frame) -> None:
        self._frames.append(frame)
        self._frame_bytes += self._frame_size(frame)
        while self._frames and (
            len(self._frames) > self.max_frames or self._frame_bytes > self.max_bytes
        ):
            old = self._frames.popleft()
            self._frame_bytes -= self._frame_size(old)

    @staticmethod
    def _frame_size(frame: Frame) -> int:
        return len(
            json.dumps(frame.as_dict(), ensure_ascii=False, separators=(",", ":")).encode(
                "utf-8"
            )
        )

    def _persist(self, frame: Frame) -> None:
        line = json.dumps(
            {"seq": frame.seq, "event": frame.event, "data": frame.data},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(fd, line.encode("utf-8") + b"\n")
            os.fsync(fd)
        finally:
            os.close(fd)

    # ---- redaction ---------------------------------------------------------

    def update_secrets(self, secrets: Iterable[str]) -> None:
        """Replace the redaction set (``PUT /config`` may introduce new keys)."""
        cleaned = tuple(
            sorted({str(secret) for secret in secrets if secret}, key=len, reverse=True)
        )
        pattern = (
            re.compile("|".join(re.escape(secret) for secret in cleaned))
            if cleaned
            else None
        )
        with self._lock:
            self.secrets = cleaned
            self._max_secret = max((len(secret) for secret in cleaned), default=0)
            self._pattern = pattern

    def redact(self, value: Any) -> Any:
        if not self._pattern:
            return value
        if isinstance(value, str):
            return self._pattern.sub("***", value)
        if isinstance(value, Mapping):
            return {key: self.redact(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.redact(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self.redact(item) for item in value)
        return value

    # ---- public API --------------------------------------------------------

    @property
    def latest_seq(self) -> int:
        with self._lock:
            return self._latest_seq

    def add_subscriber(self, callback: Callable[[Frame], None]) -> None:
        with self._lock:
            self._subscribers.append(callback)

    def remove_subscriber(self, callback: Callable[[Frame], None]) -> None:
        with self._lock:
            try:
                self._subscribers.remove(callback)
            except ValueError:
                pass

    def snapshot(
        self,
        *,
        last_event_id: int | None = None,
        since_seq: int | None = None,
        task: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        base = self._baseline(last_event_id, since_seq)
        with self._lock:
            latest = self._latest_seq
        return {
            "seq": base,
            "event": "snapshot",
            "data": {
                "seq": base,
                "task": self.redact(dict(task or {})),
                "replay_from_seq": base + 1,
                "latest_seq": latest,
            },
        }

    @staticmethod
    def _baseline(last_event_id: int | None, since_seq: int | None) -> int:
        value = last_event_id if last_event_id is not None else since_seq
        try:
            return max(0, int(value)) if value is not None else 0
        except (TypeError, ValueError):
            return 0

    def iter_frames_since(
        self,
        *,
        last_event_id: int | None = None,
        since_seq: int | None = None,
        limit: int | None = None,
    ):
        base = self._baseline(last_event_id, since_seq)
        with self._lock:
            target = self._latest_seq
            if target <= base:
                return
            ring = [frame for frame in self._frames if base < frame.seq <= target]
            ring_first = self._frames[0].seq if self._frames else None
        count = 0
        if ring_first is not None and ring_first <= base + 1:
            for frame in ring:
                if limit is not None and count >= limit:
                    return
                count += 1
                yield frame.as_dict()
            return
        last_yielded = base
        if self.path.exists():
            with self.path.open("rb") as handle:
                for raw in handle:
                    if not raw.endswith(b"\n"):
                        continue
                    try:
                        payload = json.loads(raw.decode("utf-8"))
                    except (UnicodeDecodeError, ValueError):
                        continue
                    if not isinstance(payload, Mapping):
                        continue
                    seq = payload.get("seq")
                    if (
                        not isinstance(seq, int)
                        or seq <= last_yielded
                        or seq > target
                    ):
                        continue
                    if limit is not None and count >= limit:
                        return
                    body = payload.get("data")
                    if not isinstance(body, dict):
                        body = {}
                    count += 1
                    last_yielded = seq
                    yield {"seq": seq, "event": str(payload.get("event") or ""), "data": body}
        for frame in ring:
            if frame.seq <= last_yielded:
                continue
            if limit is not None and count >= limit:
                return
            count += 1
            last_yielded = frame.seq
            yield frame.as_dict()

    def frames_since(
        self,
        *,
        last_event_id: int | None = None,
        since_seq: int | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        return list(
            self.iter_frames_since(
                last_event_id=last_event_id,
                since_seq=since_seq,
                limit=limit,
            )
        )

    def _event_defaults(self, event: str) -> dict[str, Any]:
        return {
            "terminal": {"chunk": ""},
            "step": {
                "step_index": 0,
                "total_steps": 0,
                "label": "",
                "progress": 0.0,
                "stage": "",
            },
            "checkpoint": {"kind": "", "message": ""},
            "status": {
                "state": "idle",
                "active": False,
                "remote_revision": 0,
                "pause_state": "none",
                "progress": 0.0,
                "error": None,
                "artifacts": [],
            },
            "end": {"final_state": "stopped"},
        }.get(event, {})

    def append(
        self,
        event: str,
        data: Mapping[str, Any] | None = None,
        *,
        run_attempt_id: str | None = None,
    ) -> Frame:
        if event not in CONTENT_EVENTS:
            raise LogHubError(f"未知内容事件：{event!r}")
        if event == "end":
            raise LogHubError("end 必须通过 end_attempt() 发布")
        body = dict(data or {})
        attempt = run_attempt_id if isinstance(run_attempt_id, str) and run_attempt_id else None
        if attempt is None and isinstance(body.get("run_attempt_id"), str) and body["run_attempt_id"]:
            attempt = body["run_attempt_id"]
        if attempt is None and self._last_attempt:
            attempt = self._last_attempt
        if attempt is None:
            attempt = ""
        with self._lock:
            if attempt and attempt in self._ended:
                raise AttemptEnded(
                    f"attempt {attempt} 已发布 end，拒绝迟到内容事件"
                )
            seq = self._latest_seq + 1
            body = self.redact(body)
            required = schemas.CONTENT_EVENT_DATA_FIELDS[
                schemas.ContentEventType(event)
            ]
            defaults = self._event_defaults(event)
            body["seq"] = seq
            ts_value = body.get("ts")
            if (
                isinstance(ts_value, bool)
                or not isinstance(ts_value, (int, float))
                or float(ts_value) <= 0
            ):
                body["ts"] = float(self._clock())
            else:
                body["ts"] = float(ts_value)
            if attempt:
                body["run_attempt_id"] = attempt
                self._last_attempt = attempt
            elif not isinstance(body.get("run_attempt_id"), str):
                body["run_attempt_id"] = ""
            for key in required:
                if key in {"seq", "ts", "run_attempt_id"}:
                    continue
                if key not in body or (
                    body[key] is None and key in defaults and defaults[key] is not None
                ):
                    body[key] = defaults[key] if key in defaults else ""
            frame = Frame(seq=seq, event=event, data=body)
            self._persist(frame)
            self._latest_seq = seq
            self._remember(frame)
            self._broadcast_queue.append(frame)
        self._drain_broadcast()
        return frame

    def emit_terminal(
        self, text: str, *, run_attempt_id: str | None = None
    ) -> Frame | None:
        if not text:
            return None
        return self.append("terminal", {"chunk": text}, run_attempt_id=run_attempt_id)

    def _take_safe_prefix(self) -> str | None:
        if not self._pending:
            return None
        keep = self._max_secret - 1 if self._max_secret > 1 else 0
        cut = len(self._pending) - keep
        if cut <= 0:
            return None
        if self._pattern is not None:
            for match in self._pattern.finditer(self._pending):
                if match.start() < cut < match.end():
                    cut = match.start()
                    break
        if cut <= 0:
            return None
        prefix, self._pending = self._pending[:cut], self._pending[cut:]
        return prefix

    def feed_terminal(
        self, chunk: bytes, *, run_attempt_id: str | None = None
    ) -> Frame | None:
        old_text = ""
        old_attempt: str | None = None
        with self._lock:
            if run_attempt_id != self._tail_attempt and self._pending:
                old_text, self._pending = self._pending, ""
                old_attempt = self._tail_attempt
            self._tail_attempt = run_attempt_id
            self._pending += self._decoder.decode(bytes(chunk), final=False)
            emit_text = self._take_safe_prefix()
        frame = None
        if old_text:
            frame = self.emit_terminal(self.redact(old_text), run_attempt_id=old_attempt)
        if emit_text:
            frame = self.emit_terminal(self.redact(emit_text), run_attempt_id=run_attempt_id)
        return frame

    def flush_decoder(self, *, run_attempt_id: str | None = None) -> Frame | None:
        with self._lock:
            try:
                self._pending += self._decoder.decode(b"", final=False)
            except Exception:
                pass
            text, self._pending = self._pending, ""
        if not text:
            return None
        return self.emit_terminal(self.redact(text), run_attempt_id=run_attempt_id)

    def close_decoder(self, *, run_attempt_id: str | None = None) -> Frame | None:
        with self._lock:
            try:
                tail = self._decoder.decode(b"", final=True)
            except Exception:
                tail = ""
            if tail:
                self._pending += tail
            text, self._pending = self._pending, ""
        if not text:
            return None
        return self.emit_terminal(self.redact(text), run_attempt_id=run_attempt_id)

    def end_attempt(
        self,
        run_attempt_id: str,
        final_state: str,
        *,
        data: Mapping[str, Any] | None = None,
    ) -> Frame:
        attempt = str(run_attempt_id)
        if not attempt:
            raise LogHubError("end 需要 run_attempt_id")
        with self._lock:
            if attempt in self._ended:
                for frame in reversed(self._frames):
                    if frame.event == "end" and frame.data.get("run_attempt_id") == attempt:
                        return frame
                raise LogHubError(f"attempt {attempt} 已结束但 end 帧不在缓冲中")
            seq = self._latest_seq + 1
            body = dict(data or {})
            body = self.redact(body)
            body.update(
                {
                    "seq": seq,
                    "ts": float(self._clock()),
                    "run_attempt_id": attempt,
                    "final_state": final_state,
                }
            )
            frame = Frame(seq=seq, event="end", data=body)
            self._persist(frame)
            self._latest_seq = seq
            self._remember(frame)
            self._ended.add(attempt)
            self._broadcast_queue.append(frame)
        self._drain_broadcast()
        return frame

    # ---- broadcast ---------------------------------------------------------

    def _drain_broadcast(self) -> None:
        # Frames are enqueued under ``_lock`` in seq order.  A single drainer
        # lock makes callbacks strictly increasing without calling user code
        # while the persistence lock is held.
        with self._broadcast_lock:
            while True:
                with self._lock:
                    if not self._broadcast_queue:
                        return
                    item = self._broadcast_queue.popleft()
                    subscribers = list(self._subscribers)
                for callback in subscribers:
                    try:
                        callback(item)
                    except Exception:
                        continue


class LogHubRegistry:
    """One shared :class:`LogHub` per task directory (worker + SSE subscribers)."""

    def __init__(
        self,
        *,
        secrets: Iterable[str] = (),
        factory: Callable[..., LogHub] | None = None,
    ) -> None:
        self.secrets = tuple(str(item) for item in secrets if item)
        self._factory = factory
        self._hubs: dict[str, LogHub] = {}
        self._lock = threading.Lock()

    def get(self, task_dir: str | os.PathLike[str]) -> LogHub:
        key = str(Path(task_dir).resolve())
        with self._lock:
            hub = self._hubs.get(key)
            if hub is None:
                if self._factory is not None:
                    hub = self._factory(task_dir, secrets=self.secrets)
                else:
                    hub = LogHub(task_dir, secrets=self.secrets)
                self._hubs[key] = hub
            return hub

    def forget(self, task_dir: str | os.PathLike[str]) -> None:
        key = str(Path(task_dir).resolve())
        with self._lock:
            self._hubs.pop(key, None)

    def forget_all(self) -> None:
        with self._lock:
            self._hubs.clear()

    def update_secrets(self, secrets: Iterable[str]) -> None:
        cleaned = tuple(str(item) for item in secrets if item)
        with self._lock:
            self.secrets = cleaned
            hubs = list(self._hubs.values())
        for hub in hubs:
            hub.update_secrets(cleaned)


__all__ = [
    "AttemptEnded",
    "CONTENT_EVENTS",
    "EVENTS_FILE",
    "Frame",
    "LogHub",
    "LogHubError",
    "LogHubRegistry",
]
