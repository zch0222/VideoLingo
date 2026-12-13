"""T1-4 execution slots, real pause, process-tree kill and the end barrier."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from vl_server import compat, schemas
from vl_server.app import create_app
from vl_server.auth import VlApiError
from vl_server.executor import _ActiveRun, artifact_entries
from vl_server.log_hub import Frame, LogHub
from vl_server.pty_runner import PTYRunner
from vl_server.settings import load_settings

from ._pipeline_harness import REPO

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX PTY/process semantics")
AUTH = {"Authorization": "Bearer test-token"}
TEST_WORKER = "tests.test_vl_server._test_worker_entry"
SRT = (
    "1\n00:00:00,000 --> 00:00:01,000\nHello world\n\n"
    "2\n00:00:01,000 --> 00:00:02,000\nSecond line\n\n"
).encode("utf-8")


def _app(tmp_path: Path, *, max_workers: int = 1):
    settings = load_settings(
        host="127.0.0.1",
        data_dir=tmp_path / "data",
        repo_root=REPO,
        cli_tokens=("test-token",),
        env={},
        max_concurrent_workers=max_workers,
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
        "label": "demo",
        "request_hash": "0" * 64,
    }
    payload["request_hash"] = schemas.compute_request_hash(
        payload, schemas.CreateTaskRequest
    )
    response = client.post("/api/v1/tasks", json=payload, headers=AUTH)
    assert response.status_code == 201, response.text
    return response.json()["task_id"]


def _upload_srt(client: TestClient, task_id: str, data: bytes = SRT) -> None:
    upload_id = str(uuid.uuid4())
    init = client.post(
        f"/api/v1/tasks/{task_id}/upload/init",
        json={
            "upload_id": upload_id,
            "filename": "demo.srt",
            "kind": "subtitle",
            "total_bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "chunk_size": 1024,
        },
        headers=AUTH,
    )
    assert init.status_code == 201, init.text
    put = client.put(
        f"/api/v1/tasks/{task_id}/upload/{upload_id}",
        content=data,
        headers={
            **AUTH,
            "X-Offset": "0",
            "X-Chunk-SHA256": hashlib.sha256(data).hexdigest(),
        },
    )
    assert put.status_code == 200, put.text
    complete = client.post(
        f"/api/v1/tasks/{task_id}/upload/{upload_id}/complete", headers=AUTH
    )
    assert complete.status_code == 200, complete.text


def _run_payload(
    *,
    stage: str = "transcribe",
    dubbing: bool = False,
    from_scratch: bool = False,
    attempt: str | None = None,
) -> dict:
    payload = {
        "run_attempt_id": attempt or str(uuid.uuid4()),
        "request_hash": "0" * 64,
        "stage": stage,
        "dubbing": dubbing,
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


def _wait(
    client: TestClient, task_id: str, predicate, timeout: float = 120.0
) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        payload = _task(client, task_id)
        if predicate(payload):
            return payload
        time.sleep(0.05)
    raise AssertionError(f"task did not reach the expected state: {payload}")


def _test_factory(options: dict):
    def factory(task_dir, **kwargs):
        kwargs["spec"] = {**kwargs["spec"], "test": dict(options)}
        kwargs["worker_module"] = TEST_WORKER
        return PTYRunner(task_dir, **kwargs)

    return factory


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    stat = Path(f"/proc/{pid}/stat")
    if stat.exists():
        try:
            return stat.read_text().split()[2] != "Z"
        except OSError:
            return True
    return True


def test_real_worker_completes_and_end_is_the_final_barrier(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)
    _upload_srt(client, task_id)
    started = client.post(
        f"/api/v1/tasks/{task_id}/run", json=_run_payload(), headers=AUTH
    )
    assert started.status_code == 202, started.text
    assert started.json()["state"] == "running"
    assert started.json()["idempotent_replay"] is False

    payload = _wait(client, task_id, lambda item: item["state"] == "completed")
    attempt = app.state.task_store.find_attempt(
        app.state.task_store.get(task_id), started.json()["run_attempt_id"]
    )
    assert attempt is not None and attempt["state"] == "completed"
    assert payload["pause_state"] == "none"
    assert payload["step"]["progress"] == 1.0
    assert any(item["kind"] == "subtitle" for item in payload["artifacts"])

    task_dir = app.state.task_store.task_dir(task_id)
    assert (task_dir / "output/src.srt").exists()
    assert (task_dir / "checkpoints/transcribe.json").exists()
    assert (task_dir / "config.yaml").exists()

    hub = app.state.log_hubs.get(task_dir)
    frames = hub.frames_since()
    assert frames[-1]["event"] == "end"
    assert frames[-1]["data"]["final_state"] == "completed"
    statuses = [frame for frame in frames if frame["event"] == "status"]
    assert statuses and statuses[-1]["data"]["state"] == "completed"
    assert statuses[-1]["seq"] < frames[-1]["seq"]
    assert all(frame["seq"] < frames[-1]["seq"] for frame in frames[:-1])
    final_status = statuses[-1]["data"]
    meta = app.state.task_store.get(task_id)
    assert meta["state"] == "completed"
    assert meta["remote_revision"] >= final_status["remote_revision"]
    assert meta["worker"] is None

    status_route = client.get("/api/v1/status", headers=AUTH).json()
    assert status_route["active_workers"] == 0
    assert status_route["active_tasks"] == []

    replay = client.post(
        f"/api/v1/tasks/{task_id}/run",
        json=_run_payload(attempt=started.json()["run_attempt_id"]),
        headers=AUTH,
    )
    assert replay.status_code == 200
    assert replay.json()["idempotent_replay"] is True


def test_run_idempotency_conflict_and_single_active_attempt(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    app.state.task_executor.runner_factory = _test_factory({"step_delay": 3.0})
    task_id = _create_task(client)
    _upload_srt(client, task_id)
    payload = _run_payload()
    first = client.post(f"/api/v1/tasks/{task_id}/run", json=payload, headers=AUTH)
    assert first.status_code == 202

    replay = client.post(f"/api/v1/tasks/{task_id}/run", json=payload, headers=AUTH)
    assert replay.status_code == 200
    assert replay.json()["idempotent_replay"] is True

    changed = {**payload, "stage": "subtitles"}
    changed["request_hash"] = schemas.compute_request_hash(
        changed, schemas.RunTaskRequest
    )
    conflict = client.post(f"/api/v1/tasks/{task_id}/run", json=changed, headers=AUTH)
    assert conflict.status_code == 409
    assert conflict.json()["detail"]["code"] == "IDEMPOTENCY_CONFLICT"

    second = client.post(
        f"/api/v1/tasks/{task_id}/run", json=_run_payload(), headers=AUTH
    )
    assert second.status_code == 409
    assert second.json()["detail"]["code"] == "REMOTE_STATE_CONFLICT"

    killed = client.post(f"/api/v1/tasks/{task_id}/kill", headers=AUTH)
    assert killed.status_code == 200
    _wait(client, task_id, lambda item: item["state"] in {"stopped", "error"}, timeout=30)


def test_pause_is_acknowledged_only_at_a_real_checkpoint_then_resumes(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    app.state.task_executor.runner_factory = _test_factory({"step_delay": 0.8})
    task_id = _create_task(client)
    _upload_srt(client, task_id)
    started = client.post(
        f"/api/v1/tasks/{task_id}/run", json=_run_payload(), headers=AUTH
    )
    assert started.status_code == 202
    _wait(client, task_id, lambda item: item["step"] is not None, timeout=60)

    paused = client.post(f"/api/v1/tasks/{task_id}/pause", headers=AUTH)
    assert paused.status_code == 200
    assert paused.json()["pause_state"] in {"requested", "paused"}

    acknowledged = _wait(
        client,
        task_id,
        lambda item: item["state"] == "paused"
        and item["pause_state"] in {"paused", "review"},
        timeout=30,
    )
    assert acknowledged["pause_message"] is None
    resumed = client.post(f"/api/v1/tasks/{task_id}/resume", headers=AUTH)
    assert resumed.status_code == 200
    _wait(client, task_id, lambda item: item["state"] == "completed", timeout=90)

    hub = app.state.log_hubs.get(app.state.task_store.task_dir(task_id))
    statuses = [frame["data"] for frame in hub.frames_since() if frame["event"] == "status"]
    pause_states = [item["pause_state"] for item in statuses]
    assert "requested" in pause_states
    assert "paused" in pause_states
    assert pause_states[-1] == "none"

    # A paused task cannot be resumed after it already completed.
    assert client.post(f"/api/v1/tasks/{task_id}/resume", headers=AUTH).status_code == 409


def test_stop_and_kill_clean_the_worker_process_tree(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    for action in ("stop", "kill"):
        task_id = _create_task(client, 1 if action == "stop" else 2)
        _upload_srt(client, task_id)
        child_file = tmp_path / f"{action}-child.pid"
        app.state.task_executor.runner_factory = _test_factory(
            {"step_delay": 5.0, "spawn_child_pid_file": str(child_file)}
        )
        started = client.post(
            f"/api/v1/tasks/{task_id}/run", json=_run_payload(), headers=AUTH
        )
        assert started.status_code == 202, started.text
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and not child_file.exists():
            time.sleep(0.02)
        assert child_file.exists()
        child_pid = int(child_file.read_text())
        response = client.post(f"/api/v1/tasks/{task_id}/{action}", headers=AUTH)
        assert response.status_code == 200, response.text
        final = _wait(
            client,
            task_id,
            lambda item: item["state"] in {"stopped", "error"},
            timeout=60,
        )
        assert final["state"] in {"stopped", "error"}
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and _pid_alive(child_pid):
            time.sleep(0.05)
        assert not _pid_alive(child_pid), f"{action} left the child process alive"
        hub = app.state.log_hubs.get(app.state.task_store.task_dir(task_id))
        assert hub.frames_since()[-1]["event"] == "end"


def test_node_execution_slot_is_busy_with_a_single_worker(tmp_path: Path) -> None:
    app = _app(tmp_path, max_workers=1)
    client = _client(app)
    app.state.task_executor.runner_factory = _test_factory({"step_delay": 4.0})
    first = _create_task(client, 1)
    second = _create_task(client, 2)
    _upload_srt(client, first)
    _upload_srt(client, second)
    assert (
        client.post(f"/api/v1/tasks/{first}/run", json=_run_payload(), headers=AUTH).status_code
        == 202
    )
    busy = client.post(f"/api/v1/tasks/{second}/run", json=_run_payload(), headers=AUTH)
    assert busy.status_code == 409
    assert busy.json()["detail"]["code"] == "NODE_BUSY"
    assert busy.json()["detail"]["retryable"] is True
    assert client.get("/api/v1/status", headers=AUTH).json()["active_workers"] == 1

    assert client.post(f"/api/v1/tasks/{first}/kill", headers=AUTH).status_code == 200
    _wait(client, first, lambda item: item["state"] in {"stopped", "error"}, timeout=30)
    deadline = time.monotonic() + 10
    while (
        time.monotonic() < deadline
        and client.get("/api/v1/status", headers=AUTH).json()["active_workers"] != 0
    ):
        time.sleep(0.02)
    retry = client.post(f"/api/v1/tasks/{second}/run", json=_run_payload(), headers=AUTH)
    assert retry.status_code == 202, retry.text
    assert client.post(f"/api/v1/tasks/{second}/kill", headers=AUTH).status_code == 200
    _wait(client, second, lambda item: item["state"] in {"stopped", "error"}, timeout=30)


def test_from_scratch_quarantines_generated_files_but_keeps_input(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    app.state.task_executor.runner_factory = _test_factory({"step_delay": 0.0})
    task_id = _create_task(client)
    _upload_srt(client, task_id)
    task_dir = app.state.task_store.task_dir(task_id)
    (task_dir / "output/log").mkdir(parents=True, exist_ok=True)
    (task_dir / "output/log/cleaned_chunks.xlsx").write_bytes(b"stale")
    (task_dir / "output/.subtitle_done").write_text("done", encoding="utf-8")
    (task_dir / "checkpoints/transcribe.json").write_text("{}", encoding="utf-8")

    started = client.post(
        f"/api/v1/tasks/{task_id}/run",
        json=_run_payload(from_scratch=True),
        headers=AUTH,
    )
    assert started.status_code == 202, started.text
    _wait(client, task_id, lambda item: item["state"] == "completed", timeout=120)
    assert (task_dir / "output/input/demo.srt").exists()
    assert (task_dir / "output/input_manifest.json").exists()
    quarantined = list((task_dir / "checkpoints/quarantine").rglob("cleaned_chunks.xlsx"))
    assert quarantined, "stale generated file was not quarantined"
    assert list((task_dir / "checkpoints/quarantine").rglob(".subtitle_done"))
    assert not (task_dir / "output/.subtitle_done").exists()


def test_invalid_run_hash_and_capability_boundaries(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)
    _upload_srt(client, task_id)
    bad_hash = _run_payload()
    bad_hash["request_hash"] = "0" * 64
    response = client.post(f"/api/v1/tasks/{task_id}/run", json=bad_hash, headers=AUTH)
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "IDEMPOTENCY_CONFLICT"

    dubbing = client.post(
        f"/api/v1/tasks/{task_id}/run",
        json=_run_payload(stage="dubbing", dubbing=True),
        headers=AUTH,
    )
    assert dubbing.status_code == 422
    assert dubbing.json()["detail"]["code"] == "CAPABILITY_NOT_SUPPORTED"

    unknown_stage = _run_payload()
    unknown_stage["stage"] = "everything"
    assert (
        client.post(f"/api/v1/tasks/{task_id}/run", json=unknown_stage, headers=AUTH).status_code
        == 422
    )


def test_pause_without_worker_is_rejected(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)
    response = client.post(f"/api/v1/tasks/{task_id}/pause", headers=AUTH)
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "REMOTE_STATE_CONFLICT"
    assert client.post(f"/api/v1/tasks/{task_id}/stop", headers=AUTH).status_code == 200


def test_review_pause_writes_review_state_and_resumes(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    app.state.task_executor.runner_factory = _test_factory(
        {"review_step": 0, "review_message": "REVIEW_TERMINOLOGY"}
    )
    task_id = _create_task(client)
    _upload_srt(client, task_id)
    started = client.post(
        f"/api/v1/tasks/{task_id}/run", json=_run_payload(), headers=AUTH
    )
    assert started.status_code == 202, started.text
    paused = _wait(
        client,
        task_id,
        lambda item: item["state"] == "paused" and item["pause_state"] == "review",
        timeout=60,
    )
    assert paused["pause_kind"] == "terminology"
    review_state = json.loads(
        (app.state.task_store.task_dir(task_id) / "checkpoints/review_state.json").read_text(
            encoding="utf-8"
        )
    )
    assert review_state["active_checkpoint"] == "terminology"
    assert client.post(f"/api/v1/tasks/{task_id}/resume", headers=AUTH).status_code == 200
    _wait(client, task_id, lambda item: item["state"] == "completed", timeout=90)


def test_delete_task_route_removes_workspace_and_hub(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)
    _upload_srt(client, task_id)
    task_dir = app.state.task_store.task_dir(task_id)
    app.state.log_hubs.get(task_dir)
    assert client.delete(f"/api/v1/tasks/{task_id}", headers=AUTH).status_code == 204
    assert not task_dir.exists()
    assert client.get(f"/api/v1/tasks/{task_id}", headers=AUTH).status_code == 404
    assert (
        client.post(
            f"/api/v1/tasks/{task_id}/upload/init",
            json={
                "upload_id": str(uuid.uuid4()),
                "filename": "demo.srt",
                "kind": "subtitle",
                "total_bytes": len(SRT),
                "sha256": hashlib.sha256(SRT).hexdigest(),
            },
            headers=AUTH,
        ).status_code
        == 404
    )
    assert client.delete(f"/api/v1/tasks/{task_id}", headers=AUTH).status_code == 404
    assert client.get(f"/api/v1/tasks/{task_id}/events", headers=AUTH).status_code == 404


def test_artifact_entries_filters_paths_outside_output(tmp_path: Path) -> None:
    task_dir = tmp_path / "task"
    (task_dir / "output").mkdir(parents=True)
    (task_dir / "output" / "ok.srt").write_text("1\n", encoding="utf-8")
    outside = tmp_path / "passwd"
    outside.write_text("root", encoding="utf-8")
    entries = artifact_entries(
        task_dir,
        ["output/ok.srt", "../../passwd", str(outside), "/etc/passwd"],
    )
    assert [item["name"] for item in entries] == ["ok.srt"]


def test_config_patch_whitelist_and_symlink_rejection(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)
    executor = app.state.task_executor

    with pytest.raises(VlApiError) as excinfo:
        executor._apply_config_patch(task_id, {"youtube": {"proxy": "http://10.0.0.1:1"}})
    assert excinfo.value.code == schemas.ErrorCode.CAPABILITY_NOT_SUPPORTED
    assert excinfo.value.status_code == 422

    task_dir = app.state.task_store.task_dir(task_id)
    config_path = task_dir / "config.yaml"
    target = tmp_path / "evil.yaml"
    target.write_text("target_language: evil\n", encoding="utf-8")
    config_path.unlink()
    config_path.symlink_to(target)
    with pytest.raises(ValueError):
        executor._apply_config_patch(task_id, {"target_language": "English"})
    assert target.read_text(encoding="utf-8") == "target_language: evil\n"


def test_run_config_patch_rejects_forbidden_keys_with_422(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)
    _upload_srt(client, task_id)
    payload = _run_payload()
    payload["config_patch"] = {"model_dir": "/tmp/evil"}
    payload["request_hash"] = schemas.compute_request_hash(
        payload, schemas.RunTaskRequest
    )
    response = client.post(
        f"/api/v1/tasks/{task_id}/run", json=payload, headers=AUTH
    )
    assert response.status_code == 422, response.text
    assert response.json()["detail"]["code"] == "CAPABILITY_NOT_SUPPORTED"
    assert app.state.task_store.get(task_id)["state"] == "idle"


def test_worker_start_exception_is_redacted_with_task_config_secret(
    tmp_path: Path,
) -> None:
    secret = "sk-test-secret-998877"
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)
    _upload_srt(client, task_id)
    task_dir = app.state.task_store.task_dir(task_id)
    config_path = task_dir / "config.yaml"
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace("YOUR_API_KEY", secret),
        encoding="utf-8",
    )

    class BoomRunner:
        state = "running"
        _artifacts: list[str] = []

        def __init__(self, *args, **kwargs) -> None:
            pass

        def start(self) -> None:
            raise RuntimeError(f"worker exploded with {secret}")

        def wait(self):  # pragma: no cover - never reached
            raise AssertionError("wait must not run after start failed")

        def stop(self) -> None:
            pass

        def kill(self) -> None:
            pass

        def pause(self) -> None:
            pass

        def resume(self) -> None:
            pass

    app.state.task_executor.runner_factory = lambda *args, **kwargs: BoomRunner()
    started = client.post(
        f"/api/v1/tasks/{task_id}/run", json=_run_payload(), headers=AUTH
    )
    assert started.status_code == 202, started.text
    payload = _wait(client, task_id, lambda item: item["state"] == "error")
    dumped = json.dumps(payload)
    assert secret not in dumped
    assert "[REDACTED]" in payload["error"]["message"]
    assert secret not in (task_dir / "meta.json").read_text(encoding="utf-8")


MEDIA = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64


def _create_task_with_config(
    client: TestClient, n: int = 1, config: dict | None = None
) -> str:
    payload = {
        "client_instance_id": _uuid(1),
        "client_task_id": _uuid(n),
        "config_override": config or {},
        "custom_terms_override": [],
        "label": "demo",
        "request_hash": "0" * 64,
    }
    payload["request_hash"] = schemas.compute_request_hash(
        payload, schemas.CreateTaskRequest
    )
    response = client.post("/api/v1/tasks", json=payload, headers=AUTH)
    assert response.status_code == 201, response.text
    return response.json()["task_id"]


def _upload_media(
    client: TestClient, task_id: str, *, filename: str = "clip.mp3"
) -> None:
    upload_id = str(uuid.uuid4())
    init = client.post(
        f"/api/v1/tasks/{task_id}/upload/init",
        json={
            "upload_id": upload_id,
            "filename": filename,
            "kind": "media",
            "total_bytes": len(MEDIA),
            "sha256": hashlib.sha256(MEDIA).hexdigest(),
            "chunk_size": 1024,
        },
        headers=AUTH,
    )
    assert init.status_code == 201, init.text
    put = client.put(
        f"/api/v1/tasks/{task_id}/upload/{upload_id}",
        content=MEDIA,
        headers={
            **AUTH,
            "X-Offset": "0",
            "X-Chunk-SHA256": hashlib.sha256(MEDIA).hexdigest(),
        },
    )
    assert put.status_code == 200, put.text
    complete = client.post(
        f"/api/v1/tasks/{task_id}/upload/{upload_id}/complete", headers=AUTH
    )
    assert complete.status_code == 200, complete.text


def _wait_run_started(executor, task_id: str, timeout: float = 5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        run = executor.run_of(task_id)
        if run is not None and run.started:
            return run
        time.sleep(0.02)
    raise AssertionError("run did not start")


def test_r9_from_scratch_preserves_url_media_and_subtitle(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)
    task_dir = app.state.task_store.task_dir(task_id)
    output = task_dir / "output"
    (output / "demo.mp4").write_bytes(MEDIA)
    (output / "sub.srt").write_bytes(SRT)
    (output / "input_manifest.json").write_text(
        json.dumps(
            {
                "path": "output/demo.mp4",
                "type": "video",
                "subtitle": "output/sub.srt",
            }
        ),
        encoding="utf-8",
    )
    (output / "src.srt").write_bytes(SRT)
    (output / "log").mkdir()
    (output / "log" / "cleaned_chunks.xlsx").write_bytes(b"stale")
    (task_dir / "checkpoints" / "transcribe.json").write_text(
        "{}", encoding="utf-8"
    )
    app.state.task_store.update(task_id, input_state="ready")

    app.state.task_executor._reset_workspace(task_id)
    assert (output / "demo.mp4").is_file()
    assert (output / "sub.srt").is_file()
    assert (output / "input_manifest.json").is_file()
    assert not (output / "src.srt").exists()
    assert not (output / "log").exists()
    assert not (task_dir / "checkpoints" / "transcribe.json").exists()
    quarantined = {
        path.name
        for path in (task_dir / "checkpoints" / "quarantine").rglob("*")
    }
    assert {"src.srt", "cleaned_chunks.xlsx", "transcribe.json"} <= quarantined
    manifest = app.state.upload_service.assert_ready_for_run(task_id)
    assert manifest["path"] == "output/demo.mp4"


def test_r19_audio_burn_patch_is_rejected_before_config_write(
    tmp_path: Path,
) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task_with_config(
        client, config={"burn_subtitles": False}
    )
    _upload_media(client, task_id)
    task_dir = app.state.task_store.task_dir(task_id)
    config_path = task_dir / "config.yaml"
    before = config_path.read_text(encoding="utf-8")
    payload = _run_payload()
    payload["config_patch"] = {"burn_subtitles": True}
    payload["request_hash"] = schemas.compute_request_hash(
        payload, schemas.RunTaskRequest
    )
    response = client.post(
        f"/api/v1/tasks/{task_id}/run", json=payload, headers=AUTH
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "CAPABILITY_NOT_SUPPORTED"
    assert config_path.read_text(encoding="utf-8") == before
    assert (
        compat.parse_config_text(config_path.read_text(encoding="utf-8"))[
            "burn_subtitles"
        ]
        is False
    )


def test_r19_audio_burn_patch_is_written_after_validation(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)
    _upload_media(client, task_id)

    class QuickRunner:
        state = "running"
        _artifacts: list = []

        def __init__(self, *args, **kwargs) -> None:
            pass

        def start(self) -> None:
            pass

        def wait(self):
            return SimpleNamespace(state="completed", error_detail=None)

        def stop(self) -> None:
            pass

        def kill(self) -> None:
            pass

        def pause(self) -> None:
            pass

        def resume(self) -> None:
            pass

    app.state.task_executor.runner_factory = lambda *a, **k: QuickRunner()
    payload = _run_payload()
    payload["config_patch"] = {"burn_subtitles": False}
    payload["request_hash"] = schemas.compute_request_hash(
        payload, schemas.RunTaskRequest
    )
    response = client.post(
        f"/api/v1/tasks/{task_id}/run", json=payload, headers=AUTH
    )
    assert response.status_code == 202, response.text
    _wait(client, task_id, lambda item: item["state"] == "completed")
    task_dir = app.state.task_store.task_dir(task_id)
    assert (
        compat.parse_config_text(
            (task_dir / "config.yaml").read_text(encoding="utf-8")
        )["burn_subtitles"]
        is False
    )


class _ControlRunner:
    state = "running"
    _artifacts: list = []

    def __init__(self, *args, **kwargs) -> None:
        self.start_called = False
        self.kill_called = False
        self.stop_called = False
        self.pause_called = False

    def start(self) -> None:
        self.start_called = True

    def wait(self):
        return SimpleNamespace(state="completed", error_detail=None)

    def stop(self) -> None:
        self.stop_called = True

    def kill(self) -> None:
        self.kill_called = True

    def pause(self) -> None:
        self.pause_called = True

    def resume(self) -> None:
        pass


def _control_run(app, task_id: str, runner: _ControlRunner) -> _ActiveRun:
    attempt_id = str(uuid.uuid4())
    app.state.task_store.start_run_attempt(
        task_id,
        {
            "run_attempt_id": attempt_id,
            "request_hash": "7" * 64,
            "stage": "transcribe",
            "dubbing": False,
            "from_scratch": False,
            "state": "running",
            "created_at": 1.0,
            "finished_at": None,
        },
    )
    task_dir = app.state.task_store.task_dir(task_id)
    return _ActiveRun(
        task_id=task_id,
        attempt_id=attempt_id,
        runner=runner,
        hub=LogHub(task_dir),
        subscriber=lambda frame: None,
    )


def test_r20_kill_or_stop_before_start_skips_runner_start(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)
    for flag in ("pending_kill", "pending_stop"):
        runner = _ControlRunner()
        run = _control_run(app, task_id, runner)
        setattr(run, flag, True)
        app.state.task_executor._run_worker(run)
        assert runner.start_called is False
        meta = app.state.task_store.get(task_id)
        assert meta["state"] == "stopped"
        attempt = app.state.task_store.find_attempt(meta, run.attempt_id)
        assert attempt is not None and attempt["state"] == "stopped"
        frames = run.hub.frames_since()
        assert frames[-1]["event"] == "end"
        assert frames[-1]["data"]["final_state"] == "stopped"


def test_r20_pause_before_start_is_applied_once_started(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)
    runner = _ControlRunner()
    run = _control_run(app, task_id, runner)
    run.pending_pause = True
    app.state.task_executor._run_worker(run)
    assert runner.start_called is True
    assert runner.pause_called is True


def test_r21_pause_does_not_downgrade_confirmed_paused(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)
    _upload_srt(client, task_id)
    executor = app.state.task_executor
    release = threading.Event()

    class PauseRunner:
        state = "running"
        _artifacts: list = []

        def __init__(self, *args, **kwargs) -> None:
            self.attempt_id = kwargs["spec"]["run_attempt_id"]

        def start(self) -> None:
            pass

        def wait(self):
            release.wait(10)
            return SimpleNamespace(state="completed", error_detail=None)

        def stop(self) -> None:
            release.set()

        def kill(self) -> None:
            release.set()

        def pause(self) -> None:
            run = executor.run_of(task_id)
            assert run is not None
            run.subscriber(
                Frame(
                    seq=1,
                    event="status",
                    data={
                        "state": "paused",
                        "pause_state": "paused",
                        "run_attempt_id": self.attempt_id,
                        "active": True,
                        "remote_revision": 1,
                        "progress": 0.5,
                        "error": None,
                        "artifacts": [],
                    },
                )
            )

        def resume(self) -> None:
            pass

    executor.runner_factory = lambda *a, **k: PauseRunner(*a, **k)
    started = client.post(
        f"/api/v1/tasks/{task_id}/run", json=_run_payload(), headers=AUTH
    )
    assert started.status_code == 202, started.text
    _wait_run_started(executor, task_id)
    result = executor.pause(task_id)
    assert result["pause_state"] == "paused"
    meta = app.state.task_store.get(task_id)
    assert meta["state"] == "paused"
    assert meta["pause_state"] == "paused"
    executor.kill(task_id)
    release.set()
    _wait(
        client,
        task_id,
        lambda item: item["state"] in {"completed", "stopped", "error", "interrupted"},
        timeout=10,
    )


def test_r22_terminal_persistence_failure_blocks_end_and_locks_node(
    tmp_path: Path, monkeypatch
) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)
    _upload_srt(client, task_id)
    store = app.state.task_store
    executor = app.state.task_executor

    class CompleteRunner:
        state = "running"
        _artifacts: list = []

        def __init__(self, *args, **kwargs) -> None:
            self.on_final = kwargs.get("on_final")

        def start(self) -> None:
            pass

        def wait(self):
            if self.on_final is not None:
                self.on_final("completed", [], None)
            return SimpleNamespace(state="completed", error_detail=None)

        def stop(self) -> None:
            pass

        def kill(self) -> None:
            pass

        def pause(self) -> None:
            pass

        def resume(self) -> None:
            pass

    executor.runner_factory = lambda *a, **k: CompleteRunner(*a, **k)
    original_update = store.update

    def failing_update(task_id, mutator=None, **fields):
        if fields.get("state") in {"completed", "stopped", "error", "interrupted"}:
            raise OSError("disk full")
        return original_update(task_id, mutator, **fields)

    monkeypatch.setattr(store, "update", failing_update)
    payload = _run_payload()
    started = client.post(
        f"/api/v1/tasks/{task_id}/run", json=payload, headers=AUTH
    )
    assert started.status_code == 202, started.text
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if executor.run_of(task_id) is None and store.execution_lock_reason():
            break
        time.sleep(0.02)
    assert store.execution_lock_reason() is not None
    meta = store.get(task_id)
    assert meta["state"] == "running"
    attempt = store.find_attempt(meta, payload["run_attempt_id"])
    assert attempt is not None and attempt["state"] == "running"
    hub = app.state.log_hubs.get(store.task_dir(task_id))
    assert all(frame["event"] != "end" for frame in hub.frames_since())

    blocked = client.post(
        f"/api/v1/tasks/{task_id}/run", json=_run_payload(), headers=AUTH
    )
    assert blocked.status_code == 409

    monkeypatch.setattr(store, "update", original_update)
    recovered = store.recover_on_startup()
    assert recovered == [task_id]
    after = store.get(task_id)
    assert after["state"] == "interrupted"
    fresh = LogHub(store.task_dir(task_id)).frames_since()
    assert fresh[-1]["event"] == "end"
    assert fresh[-1]["data"]["final_state"] == "interrupted"


def test_r25_new_run_rejected_until_old_run_leaves(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)
    _upload_srt(client, task_id)
    executor = app.state.task_executor
    release = threading.Event()

    class BlockingRunner:
        state = "running"
        _artifacts: list = []

        def __init__(self, *args, **kwargs) -> None:
            pass

        def start(self) -> None:
            pass

        def wait(self):
            release.wait(10)
            return SimpleNamespace(state="completed", error_detail=None)

        def stop(self) -> None:
            release.set()

        def kill(self) -> None:
            release.set()

        def pause(self) -> None:
            pass

        def resume(self) -> None:
            pass

    executor.runner_factory = lambda *a, **k: BlockingRunner()
    first = client.post(
        f"/api/v1/tasks/{task_id}/run", json=_run_payload(), headers=AUTH
    )
    assert first.status_code == 202, first.text
    _wait_run_started(executor, task_id)
    second = client.post(
        f"/api/v1/tasks/{task_id}/run", json=_run_payload(), headers=AUTH
    )
    assert second.status_code == 409
    assert second.json()["detail"]["code"] == "REMOTE_STATE_CONFLICT"
    release.set()
    _wait(client, task_id, lambda item: item["state"] == "completed")
    third = client.post(
        f"/api/v1/tasks/{task_id}/run", json=_run_payload(), headers=AUTH
    )
    assert third.status_code == 202, third.text
    _wait(client, task_id, lambda item: item["state"] == "completed")


def test_r25_subscriber_is_bound_to_its_own_attempt(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)
    _upload_srt(client, task_id)
    store = app.state.task_store
    executor = app.state.task_executor
    attempt_id = str(uuid.uuid4())
    store.start_run_attempt(
        task_id,
        {
            "run_attempt_id": attempt_id,
            "request_hash": "6" * 64,
            "stage": "transcribe",
            "dubbing": False,
            "from_scratch": False,
            "state": "running",
            "created_at": 1.0,
            "finished_at": None,
        },
    )
    subscriber = executor._make_subscriber(task_id, attempt_id)
    subscriber(
        Frame(
            seq=1,
            event="status",
            data={
                "state": "paused",
                "pause_state": "paused",
                "run_attempt_id": str(uuid.uuid4()),
                "active": True,
                "remote_revision": 1,
                "progress": 0.5,
                "error": None,
                "artifacts": [],
            },
        )
    )
    assert store.get(task_id)["pause_state"] != "paused"
    subscriber(
        Frame(
            seq=2,
            event="status",
            data={
                "state": "paused",
                "pause_state": "paused",
                "run_attempt_id": attempt_id,
                "active": True,
                "remote_revision": 2,
                "progress": 0.5,
                "error": None,
                "artifacts": [],
            },
        )
    )
    assert store.get(task_id)["pause_state"] == "paused"
