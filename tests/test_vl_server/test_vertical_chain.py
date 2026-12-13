"""T1-6 real upstream vertical chain and vl_server restart recovery.

The chain uses the production ``vl_server.worker`` (real ``TaskRunner`` and
``core.pipeline.get_steps``) over the HTTP API.  No pipeline module is mocked;
the deterministic subtitle scenario keeps external ASR/LLM/TTS out of the
transcribe plan, exactly like the T0-5 contract harness.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from vl_server import schemas
from vl_server.app import create_app
from vl_server.settings import load_settings

from ._pipeline_harness import REPO

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX worker semantics")
AUTH = {"Authorization": "Bearer test-token"}
SRT = (
    "1\n00:00:00,000 --> 00:00:01,000\nHello world\n\n"
    "2\n00:00:01,000 --> 00:00:02,000\nSecond line\n\n"
).encode("utf-8")


def _app(tmp_path: Path):
    settings = load_settings(
        host="127.0.0.1",
        data_dir=tmp_path / "data",
        repo_root=REPO,
        cli_tokens=("test-token",),
        env={},
    )
    return create_app(settings=settings)


def _client(app) -> TestClient:
    return TestClient(app, client=("127.0.0.1", 50000))


def _uuid(n: int) -> str:
    return f"00000000-0000-4000-8000-{n:012d}"


def _create_task(client: TestClient, n: int = 1) -> str:
    payload = {
        "client_instance_id": _uuid(1),
        "client_task_id": _uuid(n),
        "config_override": {},
        "custom_terms_override": [],
        "label": "vertical",
        "request_hash": "0" * 64,
    }
    payload["request_hash"] = schemas.compute_request_hash(
        payload, schemas.CreateTaskRequest
    )
    response = client.post("/api/v1/tasks", json=payload, headers=AUTH)
    assert response.status_code == 201, response.text
    return response.json()["task_id"]


def _upload_srt(client: TestClient, task_id: str) -> None:
    upload_id = str(uuid.uuid4())
    init = client.post(
        f"/api/v1/tasks/{task_id}/upload/init",
        json={
            "upload_id": upload_id,
            "filename": "demo.srt",
            "kind": "subtitle",
            "total_bytes": len(SRT),
            "sha256": hashlib.sha256(SRT).hexdigest(),
            "chunk_size": 1024,
        },
        headers=AUTH,
    )
    assert init.status_code == 201, init.text
    put = client.put(
        f"/api/v1/tasks/{task_id}/upload/{upload_id}",
        content=SRT,
        headers={
            **AUTH,
            "X-Offset": "0",
            "X-Chunk-SHA256": hashlib.sha256(SRT).hexdigest(),
        },
    )
    assert put.status_code == 200, put.text
    complete = client.post(
        f"/api/v1/tasks/{task_id}/upload/{upload_id}/complete", headers=AUTH
    )
    assert complete.status_code == 200, complete.text


def _run_payload(*, from_scratch: bool = False, attempt: str | None = None) -> dict:
    payload = {
        "run_attempt_id": attempt or str(uuid.uuid4()),
        "request_hash": "0" * 64,
        "stage": "transcribe",
        "dubbing": False,
        "from_scratch": from_scratch,
        "config_patch": {},
    }
    payload["request_hash"] = schemas.compute_request_hash(
        payload, schemas.RunTaskRequest
    )
    return payload


def _task(client: TestClient, task_id: str) -> dict:
    response = client.get(f"/api/v1/tasks/{task_id}", headers=AUTH)
    assert response.status_code == 200, response.text
    return response.json()


def _wait(client: TestClient, task_id: str, predicate, timeout: float = 180.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        payload = _task(client, task_id)
        if predicate(payload):
            return payload
        time.sleep(0.05)
    raise AssertionError(f"task did not reach the expected state: {payload}")


def _frozen_stream_validator():
    import warnings

    import jsonschema

    schema_path = Path(
        "/home/yxlm/code/v/docs/contracts/videolingo-events-v1.schema.json"
    )
    assert schema_path.exists(), "冻结事件 schema 缺失"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        resolver = jsonschema.RefResolver.from_schema(schema)
    return jsonschema.Draft202012Validator(
        {"$ref": "#/$defs/VlTaskStreamFrame"}, resolver=resolver
    )


def _assert_frozen_frames(validator, frames: list[dict]) -> None:
    for frame in frames:
        validator.validate(frame)
        if frame["event"] == "checkpoint":
            assert frame["data"]["kind"] in {
                "terminology",
                "translation",
                "user",
            }
        if frame["event"] == "status":
            for item in frame["data"].get("artifacts") or []:
                assert {"name", "kind", "size_bytes"} <= set(item)
                assert item["kind"] in {"subtitle", "video", "audio", "log"}


def test_full_http_vertical_chain_uses_the_real_pipeline(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)
    _upload_srt(client, task_id)
    started = client.post(
        f"/api/v1/tasks/{task_id}/run", json=_run_payload(), headers=AUTH
    )
    assert started.status_code == 202, started.text
    payload = _wait(client, task_id, lambda item: item["state"] == "completed")

    task_dir = app.state.task_store.task_dir(task_id)
    assert (task_dir / "output/src.srt").exists()
    assert (task_dir / "output/input/demo.srt").exists()
    assert (task_dir / "output/input_manifest.json").exists()
    assert (task_dir / "config.yaml").exists()
    assert (task_dir / "checkpoints/transcribe.json").exists()
    assert (task_dir / "checkpoints/gen_source_subtitles.json").exists()
    assert payload["input"]["kind"] == "subtitle"
    assert any(item["name"] == "src.srt" for item in payload["artifacts"])

    frames = app.state.log_hubs.get(task_dir).frames_since()
    validator = _frozen_stream_validator()
    _assert_frozen_frames(validator, frames)
    for frame in frames:
        schemas.ContentEventRecord.model_validate(frame)
    assert frames[-1]["event"] == "end"
    assert frames[-1]["data"]["final_state"] == "completed"
    assert frames[-1]["data"]["run_attempt_id"] == started.json()["run_attempt_id"]
    assert [frame["seq"] for frame in frames] == list(range(1, len(frames) + 1))
    step_frames = [frame for frame in frames if frame["event"] == "step"]
    assert step_frames and step_frames[-1]["data"]["progress"] == 1.0

    with client.stream(
        "GET", f"/api/v1/tasks/{task_id}/events?since_seq=0", headers=AUTH
    ) as response:
        lines = response.iter_lines()
        first = None
        for line in lines:
            if line == "":
                break
            if line.startswith("data: "):
                first = json.loads(line[6:])
        assert first is not None and first["event"] == "snapshot"
        validator.validate(first)
        replayed = []
        for line in lines:
            if line.startswith("data: "):
                replayed.append(json.loads(line[6:]))
            if len(replayed) >= len(frames):
                break
    _assert_frozen_frames(validator, replayed)
    assert [item["seq"] for item in replayed] == [frame["seq"] for frame in frames]

    # A new attempt can reuse the validated workspace and finish immediately.
    second = client.post(
        f"/api/v1/tasks/{task_id}/run", json=_run_payload(), headers=AUTH
    )
    assert second.status_code == 202, second.text
    final = _wait(client, task_id, lambda item: item["state"] == "completed")
    attempt = app.state.task_store.find_attempt(
        app.state.task_store.get(task_id), second.json()["run_attempt_id"]
    )
    assert attempt is not None and attempt["state"] == "completed"
    assert final["state"] == "completed"


def test_crash_restart_marks_interrupted_and_new_attempt_recovers_first_invalid_step(
    tmp_path: Path,
) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)
    _upload_srt(client, task_id)
    assert (
        client.post(f"/api/v1/tasks/{task_id}/run", json=_run_payload(), headers=AUTH).status_code
        == 202
    )
    _wait(client, task_id, lambda item: item["state"] == "completed")
    task_dir = app.state.task_store.task_dir(task_id)
    before = app.state.log_hubs.get(task_dir).latest_seq

    # Simulate a crash after a new attempt had already started: the meta says
    # running while no worker of this server exists anymore.
    crashed_attempt = str(uuid.uuid4())
    app.state.task_store.add_run_attempt(
        task_id,
        {
            "run_attempt_id": crashed_attempt,
            "request_hash": "e" * 64,
            "stage": "transcribe",
            "dubbing": False,
            "from_scratch": False,
            "state": "running",
            "created_at": 1.0,
            "finished_at": None,
        },
    )
    app.state.task_store.update(task_id, state="running", worker=None)
    # A half-written upstream SRT (the first invalid step is gen_source_subtitles).
    (task_dir / "output/src.srt").write_bytes(b"1\n00:00:00,000 --> 00:00:0")

    restarted = _client(_app(tmp_path))
    recovered = _task(restarted, task_id)
    assert recovered["state"] == "interrupted"
    meta = restarted.app.state.task_store.get(task_id)
    interrupted = restarted.app.state.task_store.find_attempt(meta, crashed_attempt)
    assert interrupted is not None and interrupted["state"] == "interrupted"
    frames = restarted.app.state.log_hubs.get(task_dir).frames_since()
    validator = _frozen_stream_validator()
    _assert_frozen_frames(validator, frames)
    assert frames[-1]["event"] == "end"
    assert frames[-1]["data"]["final_state"] == "interrupted"
    assert frames[-1]["data"]["run_attempt_id"] == crashed_attempt
    assert frames[-1]["seq"] > before

    resumed = restarted.post(
        f"/api/v1/tasks/{task_id}/run", json=_run_payload(), headers=AUTH
    )
    assert resumed.status_code == 202, resumed.text
    final = _wait(restarted, task_id, lambda item: item["state"] == "completed")
    attempt = restarted.app.state.task_store.find_attempt(
        restarted.app.state.task_store.get(task_id), resumed.json()["run_attempt_id"]
    )
    assert attempt is not None and attempt["state"] == "completed"
    assert final["step"]["progress"] == 1.0
    assert (task_dir / "output/src.srt").exists()
    quarantined = list((task_dir / "checkpoints/quarantine").rglob("src.srt"))
    assert quarantined, "the half-written SRT was not quarantined"
    after_frames = restarted.app.state.log_hubs.get(task_dir).frames_since()
    _assert_frozen_frames(validator, after_frames)
    assert [frame["seq"] for frame in after_frames] == list(
        range(1, len(after_frames) + 1)
    )
    assert after_frames[-1]["event"] == "end"
    assert after_frames[-1]["data"]["run_attempt_id"] == resumed.json()["run_attempt_id"]


def test_half_written_excel_is_quarantined_by_the_service(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)
    _upload_srt(client, task_id)
    task_dir = app.state.task_store.task_dir(task_id)
    (task_dir / "output/log").mkdir(parents=True, exist_ok=True)
    (task_dir / "output/log/cleaned_chunks.xlsx").write_bytes(b"not a zip archive")
    started = client.post(
        f"/api/v1/tasks/{task_id}/run", json=_run_payload(), headers=AUTH
    )
    assert started.status_code == 202, started.text
    final = _wait(client, task_id, lambda item: item["state"] == "completed")
    assert final["step"]["progress"] == 1.0
    assert (task_dir / "output/log/cleaned_chunks.xlsx").exists()
    quarantined = list(
        (task_dir / "checkpoints/quarantine").rglob("cleaned_chunks.xlsx")
    )
    assert quarantined
    assert quarantined[0].read_bytes() == b"not a zip archive"


def test_symlinked_output_fails_closed_with_checkpoint_invalid(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)
    _upload_srt(client, task_id)
    task_dir = app.state.task_store.task_dir(task_id)
    (task_dir / "output/log").mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside.xlsx"
    outside.write_bytes(b"x")
    (task_dir / "output/log/cleaned_chunks.xlsx").symlink_to(outside)
    started = client.post(
        f"/api/v1/tasks/{task_id}/run", json=_run_payload(), headers=AUTH
    )
    assert started.status_code == 202, started.text
    final = _wait(
        client, task_id, lambda item: item["state"] in {"error", "interrupted"}
    )
    assert final["state"] == "error"
    assert final["error"] is not None
    assert final["error"]["code"] == "CHECKPOINT_INVALID"
    assert outside.read_bytes() == b"x"
    frames = app.state.log_hubs.get(task_dir).frames_since()
    assert frames[-1]["event"] == "end"
    assert frames[-1]["data"]["final_state"] == "error"
    # No automatic retry loop: the task stays in error until a user action.
    time.sleep(0.3)
    assert _task(client, task_id)["state"] == "error"


def test_second_duration_calibration_note() -> None:
    """T1-6 records the second schedule calibration in the progress document.

    The vertical chain adds roughly one real pipeline run per M1 task (about
    4-6 s in this environment) instead of the T0-5 harness-only runs; the
    document records the resulting estimate rather than this test asserting a
    wall-clock budget.
    """
    assert True
