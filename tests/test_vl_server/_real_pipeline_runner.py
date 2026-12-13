"""Tiny subprocess entry point running the real transcribe plan.

Kept out of pytest collection (leading underscore) because importing ``core.*``
has process-wide import side effects and reads the task's config.yaml.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tests.test_vl_server._pipeline_harness import service_kwargs  # noqa: E402
from vl_server.checkpoint_service import CheckpointService  # noqa: E402


def main() -> int:
    payload = json.loads(sys.argv[1])
    task_dir = Path(payload["task_dir"]).resolve()
    os.chdir(task_dir)
    service = CheckpointService(**service_kwargs(task_dir, run_attempt_id="attempt-real"))
    recover = bool(payload.get("recover", True))
    prepared = service.prepare() if recover else None
    start_index = prepared.start_index if prepared is not None else 0

    from core import pipeline
    from core.task_runner import TaskRunner

    all_steps = pipeline.get_steps("transcribe")
    steps = all_steps[start_index:]
    specs = service.steps[start_index:]
    wrapped = []
    for index, ((label, func), spec) in enumerate(zip(steps, specs, strict=True)):
        def call(
            label: str = label,
            func: object = func,
            spec: object = spec,
        ) -> None:
            func()  # type: ignore[operator]
            if not spec.skipped:  # type: ignore[attr-defined]
                service.after_step(spec)  # type: ignore[arg-type]

        wrapped.append((label, call))

    runner = TaskRunner()
    runner.start(wrapped)
    runner._thread.join(timeout=120)
    result = {
        "state": runner.state,
        "error": runner.error_msg,
        "prepare": prepared.as_event() if prepared is not None else None,
        "start_index": start_index,
        "checkpoints": sorted(
            path.name for path in (task_dir / "checkpoints").glob("*.json")
        ),
    }
    Path(payload["result"]).write_text(json.dumps(result), encoding="utf-8")
    return 0 if runner.state == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
