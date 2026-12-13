"""Test-only worker entry point.

The production :mod:`vl_server.worker` has no test hooks.  This wrapper keeps
all deterministic delays/reviews/child-process scenarios in the test tree and
launches the real production Worker with its normal whitelist spec.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping

from vl_server.worker import ALLOWED_SPEC_KEYS, Worker, _Sideband


class TestWorker(Worker):
    def __init__(self, spec: Mapping[str, Any], sideband: _Sideband) -> None:
        options = dict(spec.get("test") or {})
        base = {key: value for key, value in spec.items() if key in ALLOWED_SPEC_KEYS}
        super().__init__(base, sideband)
        self.test = options
        self._spawned_child = False
        probe = options.get("env_probe_path")
        if probe:
            fd = self.sideband.sock.fileno()
            Path(str(probe)).write_text(
                json.dumps(
                    {
                        "VL_API_TOKEN": os.environ.get("VL_API_TOKEN"),
                        "VL_SIDEBAND_FD": os.environ.get("VL_SIDEBAND_FD"),
                        "VL_WORKER_SPEC": os.environ.get("VL_WORKER_SPEC"),
                        "fd_inheritable": os.get_inheritable(fd),
                    }
                ),
                encoding="utf-8",
            )

    def _step_body(self, index: int, spec: Any, func: Any) -> dict[str, Any] | None:
        if self.test.get("echo_text"):
            print(str(self.test["echo_text"]), flush=True)
        if self.test.get("spawn_child_pid_file") and not self._spawned_child:
            self._spawned_child = True
            child = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(120)"],
                start_new_session=False,
            )
            Path(str(self.test["spawn_child_pid_file"])).write_text(
                str(child.pid), encoding="utf-8"
            )
        delay = float(self.test.get("step_delay", 0.0))
        if delay > 0:
            time.sleep(delay)
        if int(self.test.get("exit_step", -1)) == index:
            sys.exit(1)
        if int(self.test.get("fail_step", -1)) == index:
            raise RuntimeError("SECRET-API-KEY-777")
        if int(self.test.get("internal_pause_step", -1)) == index:
            time.sleep(float(self.test.get("internal_pause_delay", 0.5)))
            self.runner.check_cancel()
        if int(self.test.get("review_step", -1)) == index:
            runner = self.runner
            message = str(self.test.get("review_message") or "Review checkpoint")
            runner.pause(message)
            runner.check_cancel()
            if self.test.get("review_repeat"):
                runner.pause("INVALID_TERMINOLOGY")
                runner.check_cancel()
        if self.test.get("tail_text"):
            for _ in range(20):
                print(str(self.test["tail_text"]), flush=True)
        result = super()._step_body(index, spec, func)
        if self.test.get("checkpoint_error_step") is not None and int(
            self.test["checkpoint_error_step"]
        ) == index:
            from vl_server.checkpoint_service import CheckpointInvalidError

            raise CheckpointInvalidError("synthetic checkpoint failure")
        return result


def main(argv: list[str] | None = None) -> int:
    # The production main() builds Worker directly; duplicate its small setup
    # so the subclass receives the same inherited FD and cleaned environment.
    spec_path = os.environ.get("VL_WORKER_SPEC")
    fd_text = os.environ.get("VL_SIDEBAND_FD")
    if not spec_path or not fd_text:
        print("VL_WORKER_SPEC and VL_SIDEBAND_FD are required", file=sys.stderr)
        return 2
    import socket

    try:
        sock = socket.socket(fileno=int(fd_text))
    except OSError as exc:
        print(f"sideband socket failed: {exc}", file=sys.stderr)
        return 2
    os.set_inheritable(sock.fileno(), False)
    os.environ.pop("VL_SIDEBAND_FD", None)
    os.environ.pop("VL_WORKER_SPEC", None)
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    os.chdir(Path(str(spec["task_dir"])).resolve())
    worker = TestWorker(spec, _Sideband(sock))
    try:
        return worker.run()
    except BaseException as exc:
        worker._send(
            "error",
            {"code": "WORKER_CRASH", "message": f"{type(exc).__name__}: {exc}"},
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
