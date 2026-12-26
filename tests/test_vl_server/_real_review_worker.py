"""Test-only worker entry that runs the real pipeline with stubbed LLM calls.

Only the external LLM answers (``get_summary`` and ``translate_lines``) are
deterministic stubs; the production ``vl_server.worker``, real ``TaskRunner``,
real ``core.pipeline`` review checkpoints and real file formats all run.
"""

from __future__ import annotations

import json
import os
import socket
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _install_llm_stubs() -> None:
    import core._4_1_summarize as summarize
    import core._4_2_translate as translate

    def fake_summary_ask_gpt(prompt, resp_type=None, valid_def=None, log_title="default"):
        return {
            "theme": "stubbed theme",
            "terms": [{"src": "Hello", "tgt": "你好", "note": "greeting"}],
        }

    def fake_translate_lines(
        lines,
        previous_content_prompt,
        after_content_prompt,
        things_to_note_prompt,
        summary_prompt,
        index=0,
    ):
        count = len(str(lines).split("\n"))
        return "\n".join(f"译文{i + 1}" for i in range(count)), lines

    summarize.ask_gpt = fake_summary_ask_gpt
    translate.translate_lines = fake_translate_lines


def main(argv: list[str] | None = None) -> int:
    spec_path = os.environ.get("VL_WORKER_SPEC")
    fd_text = os.environ.get("VL_SIDEBAND_FD")
    if not spec_path or not fd_text:
        print("VL_WORKER_SPEC and VL_SIDEBAND_FD are required", file=sys.stderr)
        return 2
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
    _install_llm_stubs()
    from vl_server.worker import Worker, _Sideband

    worker = Worker(spec, _Sideband(sock))
    try:
        return worker.run()
    except BaseException as exc:  # noqa: BLE001 - worker crash diagnostics
        worker._send(
            "error",
            {"code": "WORKER_CRASH", "message": f"{type(exc).__name__}: {exc}"},
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
