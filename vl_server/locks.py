"""Per-task operation locks shared by input preparation and execution (T1-3/T1-4).

One logical task may only run one input-preparation or pipeline operation at a
time.  The lock is held for the short state-transition critical section, never
for a whole download or pipeline run; long operations are guarded by the
persisted ``input_state`` / ``state`` fields instead.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager


class TaskBusy(RuntimeError):
    """The task already has an operation inside a critical section."""


class TaskOperationLocks:
    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._locks: dict[str, threading.RLock] = {}
        self._owners: dict[str, int] = {}

    def _lock_for(self, task_id: str) -> threading.RLock:
        with self._guard:
            lock = self._locks.get(task_id)
            if lock is None:
                lock = threading.RLock()
                self._locks[task_id] = lock
            return lock

    @contextmanager
    def acquire(self, task_id: str, *, blocking: bool = False) -> Iterator[None]:
        lock = self._lock_for(task_id)
        if not lock.acquire(blocking=blocking):
            raise TaskBusy(task_id)
        with self._guard:
            self._owners[task_id] = self._owners.get(task_id, 0) + 1
        try:
            yield
        finally:
            with self._guard:
                remaining = self._owners.get(task_id, 1) - 1
                if remaining > 0:
                    self._owners[task_id] = remaining
                else:
                    self._owners.pop(task_id, None)
            lock.release()

    def is_busy(self, task_id: str) -> bool:
        with self._guard:
            return task_id in self._owners

    def forget(self, task_id: str) -> None:
        with self._guard:
            if task_id not in self._owners:
                self._locks.pop(task_id, None)


__all__ = ["TaskBusy", "TaskOperationLocks"]
