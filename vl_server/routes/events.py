"""VideoLingo task SSE: snapshot, disk-first replay and bounded live fan-out.

The first frame is always a ``snapshot`` control frame whose ``id`` equals the
client's confirmed baseline (``Last-Event-ID`` wins over ``?since_seq=``).
Replay then streams every persisted content frame with a larger ``seq``; live
frames follow from the shared :class:`~vl_server.log_hub.LogHub` subscriber.

The route is fully asynchronous: worker threads only hand frames to the event
loop through a bounded queue, a slow consumer is disconnected instead of
growing memory, and an ``end`` for an older attempt never closes a newer
attempt's stream (R25/S6).
"""

from __future__ import annotations

import asyncio
import json
import threading
from typing import Any

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import StreamingResponse

from .. import schemas
from ..auth import VlApiError, require_auth
from ..log_hub import Frame, LogHub
from ..task_store import TaskStore

router = APIRouter(prefix="/api/v1", dependencies=[Depends(require_auth)])
KEEPALIVE = b": keep-alive\n\n"
KEEPALIVE_INTERVAL_S = 15.0


class SseConnectionTracker:
    """Thread-safe per-task and global SSE connection limits."""

    def __init__(self, max_per_task: int, max_total: int) -> None:
        self.max_per_task = max(1, int(max_per_task))
        self.max_total = max(1, int(max_total))
        self._lock = threading.Lock()
        self._per_task: dict[str, int] = {}
        self._total = 0

    def acquire(self, task_id: str) -> None:
        with self._lock:
            if self._total >= self.max_total:
                raise VlApiError(
                    schemas.ErrorCode.NODE_BUSY,
                    "SSE 并发连接数已达上限",
                    retryable=True,
                    extra={"task_id": task_id, "scope": "total"},
                )
            if self._per_task.get(task_id, 0) >= self.max_per_task:
                raise VlApiError(
                    schemas.ErrorCode.NODE_BUSY,
                    "SSE 并发连接数已达上限",
                    retryable=True,
                    extra={"task_id": task_id, "scope": "per_task"},
                )
            self._per_task[task_id] = self._per_task.get(task_id, 0) + 1
            self._total += 1

    def release(self, task_id: str) -> None:
        with self._lock:
            count = self._per_task.get(task_id, 0)
            if count <= 1:
                self._per_task.pop(task_id, None)
            else:
                self._per_task[task_id] = count - 1
            if self._total > 0:
                self._total -= 1

    def active_total(self) -> int:
        with self._lock:
            return self._total

    def active_for_task(self, task_id: str) -> int:
        with self._lock:
            return self._per_task.get(task_id, 0)


def _tracker(request: Request) -> SseConnectionTracker:
    tracker = getattr(request.app.state, "sse_tracker", None)
    if tracker is None:
        settings = request.app.state.settings
        tracker = SseConnectionTracker(
            settings.max_sse_connections_per_task,
            settings.max_sse_connections_total,
        )
        request.app.state.sse_tracker = tracker
    return tracker


def _keepalive_interval(settings: Any) -> float:
    return float(getattr(settings, "sse_keepalive_interval_s", KEEPALIVE_INTERVAL_S))


def _baseline(last_event_id: str | None, since_seq: int | None) -> int:
    for value in (last_event_id, since_seq):
        if value is None:
            continue
        try:
            return max(0, int(value))
        except (TypeError, ValueError):
            return 0
    return 0


def _frame_bytes(frame: dict[str, Any]) -> bytes:
    payload = json.dumps(frame, ensure_ascii=False, separators=(",", ":"))
    return (
        f"id: {int(frame['seq'])}\nevent: {frame['event']}\ndata: {payload}\n\n"
    ).encode("utf-8")


def _should_close(
    store: TaskStore, task_id: str, current_attempt: str, end_attempt: str
) -> bool:
    """R25: only an ``end`` for the current attempt closes the live stream."""
    if current_attempt and end_attempt and end_attempt != current_attempt:
        return False
    try:
        meta = store.get(task_id)
    except Exception:
        return True
    active_attempt = str(meta.get("active_run_attempt_id") or "")
    if active_attempt and end_attempt and end_attempt != active_attempt:
        return False
    return True


@router.get("/tasks/{task_id}/events")
async def task_events(
    task_id: str,
    request: Request,
    since_seq: int | None = Query(default=None, ge=0),
) -> StreamingResponse:
    store: TaskStore = request.app.state.task_store
    meta = store.get(task_id)
    hub: LogHub = request.app.state.log_hubs.get(store.task_dir(task_id))
    tracker = _tracker(request)
    tracker.acquire(task_id)
    try:
        baseline = _baseline(request.headers.get("last-event-id"), since_seq)
        snapshot = hub.snapshot(
            last_event_id=baseline,
            task=store.status_out(meta).model_dump(mode="json"),
        )
    except BaseException:
        tracker.release(task_id)
        raise

    settings = request.app.state.settings
    queue_maxsize = max(1, int(getattr(settings, "sse_queue_maxsize", 256)))
    keepalive = _keepalive_interval(settings)
    current_attempt = str(
        snapshot["data"]["task"].get("active_run_attempt_id") or ""
    )

    async def generate():
        nonlocal current_attempt
        loop = asyncio.get_running_loop()
        frames: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=queue_maxsize)
        overflow_event = asyncio.Event()

        def _enqueue(payload: dict[str, Any]) -> None:
            if overflow_event.is_set():
                return
            try:
                frames.put_nowait(payload)
            except asyncio.QueueFull:
                overflow_event.set()

        def _on_frame(frame: Frame) -> None:
            payload = frame.as_dict()
            try:
                loop.call_soon_threadsafe(_enqueue, payload)
            except RuntimeError:
                pass

        hub.add_subscriber(_on_frame)
        last_seq = baseline
        try:
            yield _frame_bytes(snapshot)
            for frame in hub.iter_frames_since(last_event_id=baseline):
                if await request.is_disconnected():
                    return
                seq = int(frame["seq"])
                if seq <= last_seq:
                    continue
                last_seq = seq
                yield _frame_bytes(frame)
            while True:
                if overflow_event.is_set():
                    return
                get_task = asyncio.create_task(frames.get())
                overflow_task = asyncio.create_task(overflow_event.wait())
                done, pending = await asyncio.wait(
                    {get_task, overflow_task},
                    timeout=keepalive,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                for task in pending:
                    try:
                        await task
                    except (asyncio.CancelledError, Exception):
                        pass
                if overflow_event.is_set():
                    return
                if get_task in done:
                    frame = get_task.result()
                else:
                    if await request.is_disconnected():
                        return
                    yield KEEPALIVE
                    continue
                seq = int(frame["seq"])
                if seq <= last_seq:
                    continue
                last_seq = seq
                attempt = str(frame["data"].get("run_attempt_id") or "")
                if frame["event"] != "end" and attempt:
                    current_attempt = attempt
                yield _frame_bytes(frame)
                if frame["event"] == "end" and _should_close(
                    store, task_id, current_attempt, attempt
                ):
                    return
        finally:
            hub.remove_subscriber(_on_frame)
            tracker.release(task_id)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


__all__ = ["router", "SseConnectionTracker"]
