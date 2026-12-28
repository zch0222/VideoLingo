"""T1-3 chunked uploads, URL/local input gating and serialized operations."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import stat
import sys
import threading
import time
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from vl_server import schemas
from vl_server.app import create_app
from vl_server.auth import VlApiError
from vl_server.settings import EgressCheckResult, load_settings

from ._pipeline_harness import REPO

AUTH = {"Authorization": "Bearer test-token"}


def _app(tmp_path: Path, *, max_workers: int = 1, **overrides):
    values = {
        "host": "127.0.0.1",
        "data_dir": tmp_path / "data",
        "repo_root": REPO,
        "cli_tokens": ("test-token",),
        "env": {},
        "max_concurrent_workers": max_workers,
        "min_disk_free_bytes": 0,
    }
    values.update(overrides)
    settings = load_settings(**values)
    return create_app(settings=settings)


def _client(app) -> TestClient:
    return TestClient(app, client=("127.0.0.1", 50000))


def _uuid(n: int) -> str:
    return f"00000000-0000-4000-8000-{n:012d}"


def _create_task(client: TestClient, n: int = 1, *, config: dict | None = None) -> dict:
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
    return response.json()


def _init_upload(
    client: TestClient,
    task_id: str,
    data: bytes,
    *,
    filename: str = "demo.srt",
    kind: str = "subtitle",
    chunk_size: int = 1024,
    upload_id: str | None = None,
) -> dict:
    upload_id = upload_id or str(uuid.uuid4())
    response = client.post(
        f"/api/v1/tasks/{task_id}/upload/init",
        json={
            "upload_id": upload_id,
            "filename": filename,
            "kind": kind,
            "total_bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "chunk_size": chunk_size,
        },
        headers=AUTH,
    )
    assert response.status_code in (200, 201), response.text
    payload = response.json()
    payload["_status"] = response.status_code
    payload["_upload_id"] = upload_id
    return payload


def _put(
    client: TestClient, task_id: str, upload_id: str, data: bytes, offset: int
) -> object:
    return client.put(
        f"/api/v1/tasks/{task_id}/upload/{upload_id}",
        content=data,
        headers={
            **AUTH,
            "X-Offset": str(offset),
            "X-Chunk-SHA256": hashlib.sha256(data).hexdigest(),
            "Content-Type": "application/octet-stream",
        },
    )


def _upload_all(
    client: TestClient,
    task_id: str,
    data: bytes,
    *,
    filename: str = "demo.srt",
    kind: str = "subtitle",
    chunk_size: int = 1024,
) -> dict:
    init = _init_upload(
        client, task_id, data, filename=filename, kind=kind, chunk_size=chunk_size
    )
    upload_id = init["_upload_id"]
    for offset in range(0, len(data), chunk_size):
        response = _put(client, task_id, upload_id, data[offset : offset + chunk_size], offset)
        assert response.status_code == 200, response.text
    response = client.post(
        f"/api/v1/tasks/{task_id}/upload/{upload_id}/complete", headers=AUTH
    )
    assert response.status_code == 200, response.text
    return response.json()


def _task(client: TestClient, task_id: str) -> dict:
    response = client.get(f"/api/v1/tasks/{task_id}", headers=AUTH)
    assert response.status_code == 200, response.text
    return response.json()


def _wait_input_state(client: TestClient, task_id: str, state: str, timeout: float = 15.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        payload = _task(client, task_id)
        if payload["input_state"] == state:
            return payload
        time.sleep(0.02)
    raise AssertionError(f"input_state did not become {state}: {payload}")


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    stat = Path(f"/proc/{int(pid)}/stat")
    if stat.exists():
        try:
            return stat.read_text(encoding="utf-8").split()[2] != "Z"
        except OSError:
            return True
    return True


def _wait_dead(pid: int, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and _pid_alive(pid):
        time.sleep(0.02)
    assert not _pid_alive(pid)


SRT = (
    "1\n00:00:00,000 --> 00:00:01,000\nHello world\n\n"
    "2\n00:00:01,000 --> 00:00:02,000\nSecond line\n\n"
).encode("utf-8")


def test_put_chunk_positional_binary_write_without_pwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delattr(os, "pwrite", raising=False)
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    payload = (
        MEDIA
        + b"\n\r\n" * 700
        + b"\x1a\n"
        + bytes(range(256)) * 8
        + b"\n\x00\x0d\x1a" * 120
    )
    chunk_size = 1024
    init = _init_upload(
        client,
        task_id,
        payload,
        filename="clip.mp4",
        kind="media",
        chunk_size=chunk_size,
    )
    upload_id = init["_upload_id"]
    offsets = list(range(0, len(payload), chunk_size))
    for offset in reversed(offsets):
        response = _put(
            client, task_id, upload_id, payload[offset : offset + chunk_size], offset
        )
        assert response.status_code == 200, response.text

    part = next(tmp_path.rglob("data.part")).read_bytes()
    assert len(part) == len(payload)
    assert part == payload

    completed = client.post(
        f"/api/v1/tasks/{task_id}/upload/{upload_id}/complete", headers=AUTH
    )
    assert completed.status_code == 200, completed.text


def test_out_of_order_chunks_replay_conflict_and_complete(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task = _create_task(client)
    task_id = task["task_id"]
    data = SRT + b"\n" * 3000  # > 3 chunks of 1024 bytes
    init = _init_upload(client, task_id, data, chunk_size=1024)
    upload_id = init["_upload_id"]
    assert init["_status"] == 201
    assert init["chunk_size"] == 1024
    assert init["received_ranges"] == []
    assert _task(client, task_id)["input_state"] == "uploading"

    chunks = [data[offset : offset + 1024] for offset in range(0, len(data), 1024)]
    order = [2, 0, 1] + list(range(3, len(chunks)))
    for index in order:
        response = _put(client, task_id, upload_id, chunks[index], index * 1024)
        assert response.status_code == 200, response.text
    replay = _put(client, task_id, upload_id, chunks[1], 1024)
    assert replay.status_code == 200
    assert replay.json()["bytes_received"] == len(data)
    assert replay.json()["complete_eligible"] is True

    conflict = client.put(
        f"/api/v1/tasks/{task_id}/upload/{upload_id}",
        content=b"x" * 1024,
        headers={
            **AUTH,
            "X-Offset": "1024",
            "X-Chunk-SHA256": hashlib.sha256(b"x" * 1024).hexdigest(),
        },
    )
    assert conflict.status_code == 409
    assert conflict.json()["detail"]["code"] == "UPLOAD_OFFSET_CONFLICT"

    hash_task = _create_task(client, 2)["task_id"]
    bad_sha = _init_upload(
        client,
        hash_task,
        b"a" * 2048,
        filename="hash.srt",
        upload_id=str(uuid.uuid4()),
        chunk_size=1024,
    )
    wrong = client.put(
        f"/api/v1/tasks/{hash_task}/upload/{bad_sha['_upload_id']}",
        content=b"y" * 1024,
        headers={
            **AUTH,
            "X-Offset": "0",
            "X-Chunk-SHA256": "0" * 64,
        },
    )
    assert wrong.status_code == 422
    assert wrong.json()["detail"]["code"] == "UPLOAD_HASH_MISMATCH"

    unaligned = client.put(
        f"/api/v1/tasks/{task_id}/upload/{upload_id}",
        content=b"z" * 10,
        headers={
            **AUTH,
            "X-Offset": "100",
            "X-Chunk-SHA256": hashlib.sha256(b"z" * 10).hexdigest(),
        },
    )
    assert unaligned.status_code == 409
    assert unaligned.json()["detail"]["code"] == "UPLOAD_OFFSET_CONFLICT"

    completed = client.post(
        f"/api/v1/tasks/{task_id}/upload/{upload_id}/complete", headers=AUTH
    )
    assert completed.status_code == 200, completed.text
    assert completed.json()["state"] == "ready"
    task_dir = app.state.task_store.task_dir(task_id)
    assert (task_dir / "output/input/demo.srt").read_bytes() == data
    manifest = json.loads((task_dir / "output/input_manifest.json").read_text())
    assert manifest == {
        "path": "output/input/demo.srt",
        "type": "subtitle",
        "subtitle": "output/input/demo.srt",
    }
    payload = _task(client, task_id)
    assert payload["input_state"] == "ready"
    assert payload["input"]["kind"] == "subtitle"

    repeat = client.post(
        f"/api/v1/tasks/{task_id}/upload/{upload_id}/complete", headers=AUTH
    )
    assert repeat.status_code == 200
    assert repeat.json()["state"] == "ready"

    restarted = _client(_app(tmp_path))
    recovered = restarted.get(
        f"/api/v1/tasks/{task_id}/upload/{upload_id}", headers=AUTH
    )
    assert recovered.status_code == 200
    assert recovered.json()["state"] == "ready"
    assert _task(restarted, task_id)["input_state"] == "ready"


def test_incomplete_and_full_hash_mismatch_are_fail_closed(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    data = SRT * 2
    init = _init_upload(client, task_id, data, chunk_size=64)
    upload_id = init["_upload_id"]
    first = data[:64]
    assert _put(client, task_id, upload_id, first, 0).status_code == 200
    incomplete = client.post(
        f"/api/v1/tasks/{task_id}/upload/{upload_id}/complete", headers=AUTH
    )
    assert incomplete.status_code == 409
    assert incomplete.json()["detail"]["code"] == "UPLOAD_INCOMPLETE"

    # A full-file digest that does not match the declared one is rejected and
    # the session is marked corrupt (410 on later use).
    other = _init_upload(
        client,
        task_id,
        b"x" * 100,
        filename="bad.srt",
        upload_id=str(uuid.uuid4()),
        chunk_size=100,
    )
    bad_id = other["_upload_id"]
    # The per-chunk digest is valid but the bytes differ from the declared
    # full-file digest.
    response = client.put(
        f"/api/v1/tasks/{task_id}/upload/{bad_id}",
        content=b"y" * 100,
        headers={
            **AUTH,
            "X-Offset": "0",
            "X-Chunk-SHA256": hashlib.sha256(b"y" * 100).hexdigest(),
        },
    )
    assert response.status_code == 200
    mismatch = client.post(
        f"/api/v1/tasks/{task_id}/upload/{bad_id}/complete", headers=AUTH
    )
    assert mismatch.status_code == 422
    assert mismatch.json()["detail"]["code"] == "UPLOAD_HASH_MISMATCH"
    corrupt = client.get(f"/api/v1/tasks/{task_id}/upload/{bad_id}", headers=AUTH)
    assert corrupt.status_code == 200
    assert corrupt.json()["state"] == "corrupt"


def test_media_then_auxiliary_subtitle_blocks_run_until_complete(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    video = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 500
    _upload_all(client, task_id, video, filename="clip.mp4", kind="media")
    payload = _task(client, task_id)
    assert payload["input_state"] == "ready"
    assert payload["input"]["kind"] == "video"
    manifest = json.loads(
        (app.state.task_store.task_dir(task_id) / "output/input_manifest.json").read_text()
    )
    assert manifest == {"path": "output/input/clip.mp4", "type": "video"}

    subtitle = SRT
    init = _init_upload(
        client, task_id, subtitle, filename="sub.srt", kind="subtitle", chunk_size=512
    )
    aux_id = init["_upload_id"]
    assert _task(client, task_id)["input_state"] == "uploading"
    for offset in range(0, len(subtitle), 512):
        assert (
            _put(client, task_id, aux_id, subtitle[offset : offset + 512], offset).status_code
            == 200
        )
    run = client.post(
        f"/api/v1/tasks/{task_id}/run",
        json=_run_payload(),
        headers=AUTH,
    )
    assert run.status_code == 409
    assert run.json()["detail"]["code"] == "INPUT_NOT_READY"
    assert (
        client.post(
            f"/api/v1/tasks/{task_id}/upload/{aux_id}/complete", headers=AUTH
        ).status_code
        == 200
    )
    payload = _task(client, task_id)
    assert payload["input_state"] == "ready"
    manifest = json.loads(
        (app.state.task_store.task_dir(task_id) / "output/input_manifest.json").read_text()
    )
    assert manifest == {
        "path": "output/input/clip.mp4",
        "type": "video",
        "subtitle": "output/input/sub.srt",
    }


def _run_payload(
    *, stage: str = "transcribe", dubbing: bool = False, from_scratch: bool = False,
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


def test_url_input_gating_idempotency_and_failure_replacement(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)["task_id"]

    disabled = _app(tmp_path / "disabled", url_download_requested=False)
    disabled_client = _client(disabled)
    disabled_task = _create_task(disabled_client)["task_id"]
    blocked = disabled_client.post(
        f"/api/v1/tasks/{disabled_task}/input/url",
        json={"input_operation_id": str(uuid.uuid4()), "url": "https://example.com/v"},
        headers=AUTH,
    )
    assert blocked.status_code == 403
    assert blocked.json()["detail"]["code"] == "URL_DOWNLOAD_DISABLED"

    private = client.post(
        f"/api/v1/tasks/{task_id}/input/url",
        json={"input_operation_id": str(uuid.uuid4()), "url": "http://127.0.0.1/x"},
        headers=AUTH,
    )
    assert private.status_code == 403
    assert private.json()["detail"]["code"] == "PRIVATE_URL_DISABLED"

    def fake_download(
        url: str, task_dir: Path, resolution: str | None, cookies_path: str | None
    ) -> dict:
        target = task_dir / "output" / "downloaded.mp4"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)
        return {"path": "output/downloaded.mp4", "type": "video", "title": "Downloaded"}

    app.state.upload_service.downloader = fake_download
    operation_id = str(uuid.uuid4())
    started = client.post(
        f"/api/v1/tasks/{task_id}/input/url",
        json={"input_operation_id": operation_id, "url": "https://example.com/v"},
        headers=AUTH,
    )
    assert started.status_code == 202, started.text
    payload = _wait_input_state(client, task_id, "ready")
    assert app.state.task_store.get(task_id)["input_operation"]["state"] == "ready"
    assert payload["input"]["title"] == "Downloaded"

    replay = client.post(
        f"/api/v1/tasks/{task_id}/input/url",
        json={"input_operation_id": operation_id, "url": "https://example.com/v"},
        headers=AUTH,
    )
    assert replay.status_code == 200
    assert replay.json()["idempotent_replay"] is True
    conflict = client.post(
        f"/api/v1/tasks/{task_id}/input/url",
        json={"input_operation_id": operation_id, "url": "https://example.com/other"},
        headers=AUTH,
    )
    assert conflict.status_code == 409
    assert conflict.json()["detail"]["code"] == "IDEMPOTENCY_CONFLICT"

    # A ready URL input cannot be replaced in place.
    replace = client.post(
        f"/api/v1/tasks/{task_id}/input/url",
        json={"input_operation_id": str(uuid.uuid4()), "url": "https://example.com/new"},
        headers=AUTH,
    )
    assert replace.status_code == 409
    assert replace.json()["detail"]["code"] == "REMOTE_STATE_CONFLICT"


def test_url_failure_allows_new_operation_and_quarantines_old_media(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)["task_id"]

    def failing(
        url: str, task_dir: Path, resolution: str | None, cookies_path: str | None
    ) -> dict:
        raise RuntimeError("boom")

    app.state.upload_service.downloader = failing
    first_op = str(uuid.uuid4())
    assert (
        client.post(
            f"/api/v1/tasks/{task_id}/input/url",
            json={"input_operation_id": first_op, "url": "https://example.com/fail"},
            headers=AUTH,
        ).status_code
        == 202
    )
    payload = _wait_input_state(client, task_id, "error")
    assert (
        app.state.task_store.get(task_id)["input_operation"]["error"]["code"]
        == "INPUT_DOWNLOAD_FAILED"
    )

    def ok(
        url: str, task_dir: Path, resolution: str | None, cookies_path: str | None
    ) -> dict:
        target = task_dir / "output" / "second.mp4"
        target.write_bytes(b"\x00\x00\x00\x18ftypmp42")
        return {"path": "output/second.mp4", "type": "video", "title": "Second"}

    app.state.upload_service.downloader = ok
    second = client.post(
        f"/api/v1/tasks/{task_id}/input/url",
        json={"input_operation_id": str(uuid.uuid4()), "url": "https://example.com/ok"},
        headers=AUTH,
    )
    assert second.status_code == 202, second.text
    payload = _wait_input_state(client, task_id, "ready")
    assert payload["input"]["title"] == "Second"

    # Once a run attempt exists, a failed input cannot be replaced in place.
    app.state.task_store.add_run_attempt(
        task_id,
        {
            "run_attempt_id": str(uuid.uuid4()),
            "request_hash": "a" * 64,
            "stage": "transcribe",
            "dubbing": False,
            "from_scratch": False,
            "state": "completed",
            "created_at": 1.0,
            "finished_at": 2.0,
        },
    )
    app.state.task_store.update(task_id, input_operation={"state": "error", "input_operation_id": "x"})
    blocked = client.post(
        f"/api/v1/tasks/{task_id}/input/url",
        json={"input_operation_id": str(uuid.uuid4()), "url": "https://example.com/again"},
        headers=AUTH,
    )
    assert blocked.status_code == 409
    assert blocked.json()["detail"]["code"] == "REMOTE_STATE_CONFLICT"


def test_cookies_reference_and_late_callback_isolation(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    unknown = client.post(
        f"/api/v1/tasks/{task_id}/input/url",
        json={
            "input_operation_id": str(uuid.uuid4()),
            "url": "https://example.com/v",
            "cookies_upload_id": str(uuid.uuid4()),
        },
        headers=AUTH,
    )
    assert unknown.status_code == 422
    assert unknown.json()["detail"]["code"] == "REVIEW_INVALID"

    cookies = b"# Netscape HTTP Cookie File\n.example.com\tTRUE\t/\tFALSE\t0\tsid\tx\n"
    _upload_all(
        client, task_id, cookies, filename="cookies.txt", kind="cookies", chunk_size=1024
    )
    cookie_sessions = app.state.upload_service._sessions(task_id)
    cookie_id = [item["upload_id"] for item in cookie_sessions if item["kind"] == "cookies"][0]

    release = threading.Event()

    def slow(
        url: str, task_dir: Path, resolution: str | None, cookies_path: str | None
    ) -> dict:
        release.wait(10)
        target = task_dir / "output" / "late.mp4"
        target.write_bytes(b"\x00\x00\x00\x18ftypmp42")
        return {"path": "output/late.mp4", "type": "video", "title": "Late"}

    app.state.upload_service.downloader = slow
    op_id = str(uuid.uuid4())
    started = client.post(
        f"/api/v1/tasks/{task_id}/input/url",
        json={
            "input_operation_id": op_id,
            "url": "https://example.com/v",
            "cookies_upload_id": cookie_id,
        },
        headers=AUTH,
    )
    assert started.status_code == 202, started.text
    # Simulate a newer operation superseding the in-flight callback.
    app.state.task_store.update(
        task_id,
        input_operation={
            "input_operation_id": str(uuid.uuid4()),
            "kind": "url",
            "state": "downloading",
            "request_hash": "b" * 64,
        },
        input_state="downloading",
    )
    release.set()
    deadline = time.monotonic() + 10
    task_dir = app.state.task_store.task_dir(task_id)
    while time.monotonic() < deadline and not (task_dir / "output/late.mp4").exists():
        time.sleep(0.02)
    time.sleep(0.2)
    assert not (task_dir / "output/late.mp4").exists()
    assert list((task_dir / "uploads" / "quarantine").rglob("late.mp4"))
    meta = app.state.task_store.get(task_id)
    assert meta["input_operation"]["state"] == "downloading"


def test_local_input_and_delete(tmp_path: Path) -> None:
    app = _app(tmp_path, allow_server_local_paths=True)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    source = tmp_path / "local.srt"
    source.write_bytes(SRT)
    response = client.post(
        f"/api/v1/tasks/{task_id}/input/local",
        json={"path": str(source), "kind": "subtitle"},
        headers=AUTH,
    )
    assert response.status_code == 200, response.text
    assert response.json()["input_state"] == "ready"
    manifest = json.loads(
        (app.state.task_store.task_dir(task_id) / "output/input_manifest.json").read_text()
    )
    assert manifest["path"] == "output/input/local.srt"

    deleted = client.delete(f"/api/v1/tasks/{task_id}/input", headers=AUTH)
    assert deleted.status_code == 200
    assert deleted.json()["input_state"] == "empty"
    assert not (
        app.state.task_store.task_dir(task_id) / "output/input_manifest.json"
    ).exists()

    denied = _app(tmp_path / "denied", allow_server_local_paths=False)
    denied_client = _client(denied)
    denied_task = _create_task(denied_client)["task_id"]
    blocked = denied_client.post(
        f"/api/v1/tasks/{denied_task}/input/local",
        json={"path": str(source), "kind": "subtitle"},
        headers=AUTH,
    )
    assert blocked.status_code == 403
    assert blocked.json()["detail"]["code"] == "SERVER_LOCAL_PATH_DISABLED"


def test_upload_quota_and_path_traversal_filename(tmp_path: Path) -> None:
    app = _app(tmp_path, max_upload_bytes=64)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    too_big = client.post(
        f"/api/v1/tasks/{task_id}/upload/init",
        json={
            "upload_id": str(uuid.uuid4()),
            "filename": "big.mp4",
            "kind": "media",
            "total_bytes": 65,
            "sha256": hashlib.sha256(b"x").hexdigest(),
        },
        headers=AUTH,
    )
    assert too_big.status_code == 413
    assert too_big.json()["detail"]["code"] == "QUOTA_EXCEEDED"

    data = b"1\n00:00:00,000 --> 00:00:01,000\nHi\n\n"
    assert len(data) < 64
    _upload_all(
        client,
        task_id,
        data,
        filename="../../evil.srt",
        kind="subtitle",
        chunk_size=1024,
    )
    task_dir = app.state.task_store.task_dir(task_id)
    assert (task_dir / "output/input/evil.srt").read_bytes() == data
    assert not (tmp_path / "evil.srt").exists()
    assert not (task_dir.parent / "evil.srt").exists()
    manifest = json.loads((task_dir / "output/input_manifest.json").read_text())
    assert manifest["path"] == "output/input/evil.srt"


def test_responses_match_the_frozen_openapi_schemas(tmp_path: Path) -> None:
    import warnings

    import jsonschema
    import yaml

    openapi = yaml.safe_load(
        Path("/home/yxlm/code/v/docs/contracts/vl-server-v1.openapi.yaml").read_text(
            encoding="utf-8"
        )
    )

    def validator(name: str):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            resolver = jsonschema.RefResolver.from_schema(openapi)
        return jsonschema.Draft202012Validator(
            {"$ref": f"#/components/schemas/{name}"}, resolver=resolver
        )

    app = _app(tmp_path)
    client = _client(app)
    task = _create_task(client)
    validator("CreateTaskResponse").validate(task)
    task_id = task["task_id"]
    init = _init_upload(client, task_id, SRT, chunk_size=1024)
    payload = {key: value for key, value in init.items() if not key.startswith("_")}
    validator("UploadInitResponse").validate(payload)
    chunk = _put(client, task_id, init["_upload_id"], SRT[:1024], 0).json()
    validator("UploadChunkResponse").validate(chunk)
    completed = client.post(
        f"/api/v1/tasks/{task_id}/upload/{init['_upload_id']}/complete", headers=AUTH
    ).json()
    validator("UploadInitResponse").validate(completed)
    status = _task(client, task_id)
    validator("TaskStatusOut").validate(status)
    listed = client.get("/api/v1/tasks", headers=AUTH).json()
    assert listed["total"] == 1 and listed["items"][0]["task_id"] == task_id


def test_expired_upload_does_not_block_a_new_main_input(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    abandoned = _init_upload(
        client,
        task_id,
        SRT,
        filename="abandoned.srt",
        kind="subtitle",
        chunk_size=1024,
        upload_id=str(uuid.uuid4()),
    )
    assert _task(client, task_id)["input_state"] == "uploading"
    session_dir = app.state.upload_service._session_dir(
        task_id, abandoned["_upload_id"]
    )
    session = json.loads((session_dir / "session.json").read_text())
    session["expires_at"] = time.time() - 1
    (session_dir / "session.json").write_text(json.dumps(session), encoding="utf-8")

    video = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 200
    _upload_all(client, task_id, video, filename="clip.mp4", kind="media")
    payload = _task(client, task_id)
    assert payload["input_state"] == "ready"
    assert payload["input"]["kind"] == "video"
    expired = app.state.upload_service._load_session(task_id, abandoned["_upload_id"])
    assert expired["state"] == "expired"


def test_upload_operation_conflict_while_task_running(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    app.state.task_store.update(task_id, state="running")
    response = client.post(
        f"/api/v1/tasks/{task_id}/upload/init",
        json={
            "upload_id": str(uuid.uuid4()),
            "filename": "demo.srt",
            "kind": "subtitle",
            "total_bytes": len(SRT),
            "sha256": hashlib.sha256(SRT).hexdigest(),
        },
        headers=AUTH,
    )
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "UPLOAD_IN_USE"


def test_upload_init_idempotency_and_expiry(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    upload_id = str(uuid.uuid4())
    first = _init_upload(client, task_id, SRT, upload_id=upload_id)
    second = _init_upload(client, task_id, SRT, upload_id=upload_id)
    assert first["_status"] == 201 and second["_status"] == 200
    assert second["idempotent_replay"] is True
    changed = client.post(
        f"/api/v1/tasks/{task_id}/upload/init",
        json={
            "upload_id": upload_id,
            "filename": "other.srt",
            "kind": "subtitle",
            "total_bytes": len(SRT),
            "sha256": hashlib.sha256(SRT).hexdigest(),
        },
        headers=AUTH,
    )
    assert changed.status_code == 409
    assert changed.json()["detail"]["code"] == "IDEMPOTENCY_CONFLICT"

    # Force expiry through the persisted session, then both GET and PUT 410.
    session_dir = app.state.upload_service._session_dir(task_id, upload_id)
    session = json.loads((session_dir / "session.json").read_text())
    session["expires_at"] = time.time() - 1
    (session_dir / "session.json").write_text(json.dumps(session), encoding="utf-8")
    assert client.get(f"/api/v1/tasks/{task_id}/upload/{upload_id}", headers=AUTH).status_code == 410
    put = _put(client, task_id, upload_id, SRT[:1024], 0)
    assert put.status_code == 410
    assert put.json()["detail"]["code"] == "UPLOAD_SESSION_EXPIRED"


def _enforced_app(tmp_path: Path, proxy: str = "http://127.0.0.1:7890"):
    settings = load_settings(
        host="127.0.0.1",
        data_dir=tmp_path / "data",
        repo_root=REPO,
        cli_tokens=("test-token",),
        env={},
        egress_proxy_url=proxy,
        egress_verifier=lambda _url: EgressCheckResult(True, True),
        min_disk_free_bytes=0,
    )
    assert settings.url_egress_enforced is True
    return create_app(settings=settings)


def test_url_download_forces_egress_proxy_into_spec_and_env(
    tmp_path: Path, monkeypatch
) -> None:
    from vl_server import upload_service as module

    app = _enforced_app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    captured: dict[str, object] = {}

    class FakePopen:
        def __init__(self, args, **kwargs):
            spec = json.loads(Path(args[3]).read_text(encoding="utf-8"))
            captured["spec"] = spec
            captured["env"] = dict(kwargs["env"])
            target = Path(spec["output_dir"]) / "v.mp4"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)
            relative = target.relative_to(Path(spec["task_dir"])).as_posix()
            Path(spec["result"]).write_text(
                json.dumps({"path": relative, "type": "video", "title": "V"}),
                encoding="utf-8",
            )
            self.pid = 999_999
            self.returncode = 0

        def wait(self, timeout=None):
            return 0

        def poll(self):
            return 0

    monkeypatch.setattr(module.subprocess, "Popen", FakePopen)
    started = client.post(
        f"/api/v1/tasks/{task_id}/input/url",
        json={"input_operation_id": str(uuid.uuid4()), "url": "https://example.com/v"},
        headers=AUTH,
    )
    assert started.status_code == 202, started.text
    _wait_input_state(client, task_id, "ready")
    spec = captured["spec"]
    env = captured["env"]
    assert spec["proxy"] == "http://127.0.0.1:7890"
    assert spec["url_egress_enforced"] is True
    assert spec["allow_private_urls"] is False
    assert "url_staging" in spec["output_dir"]
    assert spec["max_filesize"] == app.state.settings.max_upload_bytes
    assert env["HTTPS_PROXY"] == "http://127.0.0.1:7890"
    assert env["HTTP_PROXY"] == "http://127.0.0.1:7890"
    assert env["NO_PROXY"] == "" and env["no_proxy"] == ""
    task_dir = app.state.task_store.task_dir(task_id)
    assert (task_dir / "output" / "v.mp4").is_file()
    staging_root = task_dir / "uploads" / "url_staging"
    assert not staging_root.exists() or not any(staging_root.iterdir())

    override = client.post(
        f"/api/v1/tasks/{task_id}/input/url",
        json={
            "input_operation_id": str(uuid.uuid4()),
            "url": "https://example.com/other",
            "proxy": "http://10.0.0.1:8080",
        },
        headers=AUTH,
    )
    assert override.status_code == 403
    assert override.json()["detail"]["code"] == "PRIVATE_URL_DISABLED"


def test_download_failure_log_is_redacted_and_removed(tmp_path: Path) -> None:
    secret = "sk-test-secret-998877"
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    task_dir = app.state.task_store.task_dir(task_id)
    config_path = task_dir / "config.yaml"
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace("YOUR_API_KEY", secret),
        encoding="utf-8",
    )
    script = tmp_path / "fake-python.sh"
    script.write_text(f"#!/bin/sh\necho '{secret}'\nexit 1\n", encoding="utf-8")
    script.chmod(0o755)
    app.state.upload_service.python = str(script)

    started = client.post(
        f"/api/v1/tasks/{task_id}/input/url",
        json={"input_operation_id": str(uuid.uuid4()), "url": "https://example.com/v"},
        headers=AUTH,
    )
    assert started.status_code == 202, started.text
    payload = _wait_input_state(client, task_id, "error")
    meta = app.state.task_store.get(task_id)
    assert secret not in json.dumps(payload)
    assert secret not in json.dumps(meta)
    assert "[REDACTED]" in meta["input_operation"]["error"]["message"]
    assert not list((task_dir / "uploads").glob("download-*.log"))


def test_url_resolution_whitelist_rejects_format_selector_injection(
    tmp_path: Path,
) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    bad = client.post(
        f"/api/v1/tasks/{task_id}/input/url",
        json={
            "input_operation_id": str(uuid.uuid4()),
            "url": "https://example.com/v",
            "resolution": "bestvideo[ext=mp4]+bestaudio/exec",
        },
        headers=AUTH,
    )
    assert bad.status_code == 422
    assert bad.json()["detail"]["code"] == "CAPABILITY_NOT_SUPPORTED"

    def ok(url: str, task_dir: Path, resolution: str | None, cookies_path: str | None) -> dict:
        target = task_dir / "output" / "ok.mp4"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)
        return {"path": "output/ok.mp4", "type": "video", "title": "Ok"}

    app.state.upload_service.downloader = ok
    for resolution in ("1080", "best"):
        accepted = client.post(
            f"/api/v1/tasks/{task_id}/input/url",
            json={
                "input_operation_id": str(uuid.uuid4()),
                "url": "https://example.com/v",
                "resolution": resolution,
            },
            headers=AUTH,
        )
        assert accepted.status_code == 202, accepted.text
        _wait_input_state(client, task_id, "ready")
        break


def test_put_chunk_rejects_symlinked_data_part(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    init = _init_upload(client, task_id, SRT, chunk_size=1024)
    session_dir = app.state.upload_service._session_dir(task_id, init["_upload_id"])
    data_part = session_dir / "data.part"
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"KEEP")
    data_part.unlink()
    data_part.symlink_to(outside)
    with pytest.raises(ValueError):
        _put(client, task_id, init["_upload_id"], SRT, 0)
    assert outside.read_bytes() == b"KEEP"


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission semantics")
def test_cookies_publish_is_private(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    cookies = b"# Netscape HTTP Cookie File\n.example.com\tTRUE\t/\tFALSE\t0\tsid\tx\n"
    _upload_all(
        client, task_id, cookies, filename="cookies.txt", kind="cookies", chunk_size=1024
    )
    task_dir = app.state.task_store.task_dir(task_id)
    cookie_dir = task_dir / "cookies"
    cookie_file = cookie_dir / "cookies.txt"
    assert stat.S_IMODE(cookie_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(cookie_file.stat().st_mode) == 0o600


def test_download_result_outside_task_dir_is_rejected(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)["task_id"]

    def evil(url: str, task_dir: Path, resolution: str | None, cookies_path: str | None) -> dict:
        outside = task_dir.parent / "evil.mp4"
        outside.write_bytes(b"evil")
        return {"path": "../../evil.mp4", "type": "video", "title": "evil"}

    app.state.upload_service.downloader = evil
    started = client.post(
        f"/api/v1/tasks/{task_id}/input/url",
        json={"input_operation_id": str(uuid.uuid4()), "url": "https://example.com/v"},
        headers=AUTH,
    )
    assert started.status_code == 202, started.text
    _wait_input_state(client, task_id, "error")
    meta = app.state.task_store.get(task_id)
    assert meta["input_operation"]["error"]["code"] == "INPUT_DOWNLOAD_FAILED"
    task_dir = app.state.task_store.task_dir(task_id)
    assert not (task_dir / "output" / "input_manifest.json").exists()


def test_preflight_redirects_blocks_private_and_metadata_hops() -> None:
    from urllib.error import HTTPError

    from vl_server.input_worker import _preflight_redirects

    def resolver(host: str) -> list[str]:
        return ["93.184.216.34"] if host == "example.com" else []

    def redirect_to(location: str):
        def opener(request):
            raise HTTPError(request.full_url, 302, "Found", {"Location": location}, None)

        return opener

    for location in (
        "http://127.0.0.1:9/secret",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/internal",
    ):
        with pytest.raises(VlApiError) as excinfo:
            _preflight_redirects(
                "https://example.com/v",
                allow_private_urls=False,
                resolver=resolver,
                opener=redirect_to(location),
            )
        assert excinfo.value.code.value == "PRIVATE_URL_DISABLED"


def test_ytdlp_shim_isolates_config_proxy_and_cookies(tmp_path: Path) -> None:
    imported_before = {
        name for name in sys.modules if name == "core" or name.startswith("core.")
    }
    import core._1_ytdlp as upstream

    from vl_server.input_worker import _install_ytdlp_shim

    original = upstream.update_ytdlp
    cookie_file = str(tmp_path / "cookies.txt")
    try:
        _install_ytdlp_shim(
            {
                "proxy": "http://127.0.0.1:7890",
                "cookies_path": cookie_file,
                "allow_private_urls": False,
                "url_egress_enforced": False,
                "max_filesize": 1234,
            }
        )
        guarded = upstream.update_ytdlp()
        ydl = guarded(
            {"proxy": "http://evil.invalid:1", "cookiefile": "/etc/passwd", "quiet": True}
        )
        assert ydl.params["proxy"] == "http://127.0.0.1:7890"
        assert ydl.params["cookiefile"] == cookie_file
        assert ydl.params["allowed_protocols"] == ["http", "https"]
        assert ydl.params["max_filesize"] == 1234

        class _Req:
            full_url = "http://127.0.0.1:9/secret"

        with pytest.raises(VlApiError) as excinfo:
            ydl.urlopen(_Req())
        assert excinfo.value.code.value == "PRIVATE_URL_DISABLED"

        class _YtdlpRequest:
            url = "http://169.254.169.254/latest/meta-data/"

        with pytest.raises(VlApiError) as excinfo:
            ydl.urlopen(_YtdlpRequest())
        assert excinfo.value.code.value == "PRIVATE_URL_DISABLED"

        _install_ytdlp_shim(
            {
                "proxy": None,
                "cookies_path": None,
                "allow_private_urls": False,
                "url_egress_enforced": False,
            }
        )
        bare = upstream.update_ytdlp()(
            {"proxy": "http://evil.invalid:1", "cookiefile": "/etc/passwd", "quiet": True}
        )
        assert "proxy" not in bare.params
        assert "cookiefile" not in bare.params
    finally:
        upstream.update_ytdlp = original
        # Keep the in-process ``core.*`` import surface clean for the compat
        # contract tests that run after this module.
        for name in list(sys.modules):
            if (
                name == "core" or name.startswith("core.")
            ) and name not in imported_before:
                sys.modules.pop(name, None)


MEDIA = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64


def test_text_input_size_limits_return_413(tmp_path: Path) -> None:
    app = _app(tmp_path, max_subtitle_bytes=8, max_cookies_bytes=8)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    for kind, filename in (("subtitle", "a.srt"), ("cookies", "cookies.txt")):
        response = client.post(
            f"/api/v1/tasks/{task_id}/upload/init",
            json={
                "upload_id": str(uuid.uuid4()),
                "filename": filename,
                "kind": kind,
                "total_bytes": 9,
                "sha256": hashlib.sha256(b"x").hexdigest(),
            },
            headers=AUTH,
        )
        assert response.status_code == 413, response.text
        assert response.json()["detail"]["code"] == "QUOTA_EXCEEDED"

    local = _app(tmp_path / "local", allow_server_local_paths=True, max_subtitle_bytes=8)
    local_client = _client(local)
    local_task = _create_task(local_client)["task_id"]
    source = tmp_path / "nine.srt"
    source.write_bytes(b"123456789")
    denied = local_client.post(
        f"/api/v1/tasks/{local_task}/input/local",
        json={"path": str(source), "kind": "subtitle"},
        headers=AUTH,
    )
    assert denied.status_code == 413
    assert denied.json()["detail"]["code"] == "QUOTA_EXCEEDED"


def test_disk_quota_returns_507_on_init_chunk_and_url(tmp_path: Path) -> None:
    app = _app(tmp_path, min_disk_free_bytes=1000)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    app.state.upload_service.disk_free_fn = lambda _path: 100
    init = client.post(
        f"/api/v1/tasks/{task_id}/upload/init",
        json={
            "upload_id": str(uuid.uuid4()),
            "filename": "demo.srt",
            "kind": "subtitle",
            "total_bytes": 10,
            "sha256": hashlib.sha256(b"x").hexdigest(),
        },
        headers=AUTH,
    )
    assert init.status_code == 507
    assert init.json()["detail"]["code"] == "QUOTA_EXCEEDED"

    url = client.post(
        f"/api/v1/tasks/{task_id}/input/url",
        json={"input_operation_id": str(uuid.uuid4()), "url": "https://example.com/v"},
        headers=AUTH,
    )
    assert url.status_code == 507
    assert url.json()["detail"]["code"] == "QUOTA_EXCEEDED"

    chunk_app = _app(tmp_path / "chunk", min_disk_free_bytes=1000)
    chunk_client = _client(chunk_app)
    chunk_task = _create_task(chunk_client)["task_id"]
    chunk_app.state.upload_service.disk_free_fn = lambda _path: 10_000
    uploaded = _init_upload(chunk_client, chunk_task, SRT, chunk_size=1024)
    chunk_app.state.upload_service.disk_free_fn = lambda _path: 100
    put = _put(chunk_client, chunk_task, uploaded["_upload_id"], SRT, 0)
    assert put.status_code == 507
    assert put.json()["detail"]["code"] == "QUOTA_EXCEEDED"


def test_upload_session_count_limit(tmp_path: Path) -> None:
    app = _app(tmp_path, max_upload_sessions_per_task=1)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    _init_upload(client, task_id, SRT)
    second = client.post(
        f"/api/v1/tasks/{task_id}/upload/init",
        json={
            "upload_id": str(uuid.uuid4()),
            "filename": "second.srt",
            "kind": "subtitle",
            "total_bytes": len(SRT),
            "sha256": hashlib.sha256(SRT).hexdigest(),
        },
        headers=AUTH,
    )
    assert second.status_code == 413
    assert second.json()["detail"]["code"] == "QUOTA_EXCEEDED"


def test_complete_removes_data_part_and_keeps_replay(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    init = _upload_all(client, task_id, SRT, filename="demo.srt", kind="subtitle")
    session_dir = app.state.upload_service._session_dir(task_id, init["upload_id"])
    assert not (session_dir / "data.part").exists()
    replay = client.post(
        f"/api/v1/tasks/{task_id}/upload/{init['upload_id']}/complete", headers=AUTH
    )
    assert replay.status_code == 200
    assert replay.json()["state"] == "ready"
    assert (
        client.get(
            f"/api/v1/tasks/{task_id}/upload/{init['upload_id']}", headers=AUTH
        ).status_code
        == 200
    )


def test_restart_recovers_interrupted_url_download_and_allows_retry(
    tmp_path: Path,
) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    task_dir = app.state.task_store.task_dir(task_id)
    operation_id = str(uuid.uuid4())
    staging = task_dir / "uploads" / "url_staging" / operation_id
    (staging / "output").mkdir(parents=True)
    (staging / "output" / "partial.mp4").write_bytes(b"partial")
    app.state.task_store.update(
        task_id,
        input_operation={
            "input_operation_id": operation_id,
            "kind": "url",
            "request_hash": "a" * 64,
            "url": "https://example.com/v",
            "resolution": None,
            "cookies_upload_id": None,
            "state": "downloading",
            "error": None,
            "worker": None,
            "started_at": 1.0,
            "finished_at": None,
            "staging_dir": f"uploads/url_staging/{operation_id}",
            "preserved_subtitle": None,
        },
        input_state="downloading",
    )

    restarted = _client(_app(tmp_path))
    payload = _task(restarted, task_id)
    assert payload["input_state"] == "error"
    assert payload["error"]["code"] == "INPUT_DOWNLOAD_FAILED"
    meta = restarted.app.state.task_store.get(task_id)
    assert meta["input_operation"]["state"] == "error"
    assert meta["input_operation"]["worker"] is None
    assert meta["input_operations_history"][operation_id]["state"] == "error"
    assert not staging.exists()
    assert list((task_dir / "uploads" / "quarantine").rglob("partial.mp4"))

    def ok(url: str, task_dir: Path, resolution: str | None, cookies_path: str | None) -> dict:
        target = task_dir / "output" / "v.mp4"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(MEDIA)
        return {"path": "output/v.mp4", "type": "video", "title": "V"}

    restarted.app.state.upload_service.downloader = ok
    retry = restarted.post(
        f"/api/v1/tasks/{task_id}/input/url",
        json={
            "input_operation_id": str(uuid.uuid4()),
            "url": "https://example.com/v",
        },
        headers=AUTH,
    )
    assert retry.status_code == 202, retry.text
    _wait_input_state(restarted, task_id, "ready")


def test_input_operation_history_blocks_rebinding_and_replays(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    operation_id = str(uuid.uuid4())

    def fail(url: str, task_dir: Path, resolution: str | None, cookies_path: str | None) -> dict:
        raise RuntimeError("boom")

    app.state.upload_service.downloader = fail
    started = client.post(
        f"/api/v1/tasks/{task_id}/input/url",
        json={"input_operation_id": operation_id, "url": "https://example.com/a"},
        headers=AUTH,
    )
    assert started.status_code == 202
    payload = _wait_input_state(client, task_id, "error")
    assert payload["error"]["code"] == "INPUT_DOWNLOAD_FAILED"

    conflict = client.post(
        f"/api/v1/tasks/{task_id}/input/url",
        json={"input_operation_id": operation_id, "url": "https://example.com/b"},
        headers=AUTH,
    )
    assert conflict.status_code == 409
    assert conflict.json()["detail"]["code"] == "IDEMPOTENCY_CONFLICT"

    replay = client.post(
        f"/api/v1/tasks/{task_id}/input/url",
        json={"input_operation_id": operation_id, "url": "https://example.com/a"},
        headers=AUTH,
    )
    assert replay.status_code == 200
    assert replay.json()["idempotent_replay"] is True

    def ok(url: str, task_dir: Path, resolution: str | None, cookies_path: str | None) -> dict:
        target = task_dir / "output" / "v.mp4"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(MEDIA)
        return {"path": "output/v.mp4", "type": "video", "title": "V"}

    app.state.upload_service.downloader = ok
    new_operation = str(uuid.uuid4())
    accepted = client.post(
        f"/api/v1/tasks/{task_id}/input/url",
        json={"input_operation_id": new_operation, "url": "https://example.com/c"},
        headers=AUTH,
    )
    assert accepted.status_code == 202, accepted.text
    ready = _wait_input_state(client, task_id, "ready")
    assert ready["error"] is None

    historical = client.post(
        f"/api/v1/tasks/{task_id}/input/url",
        json={"input_operation_id": operation_id, "url": "https://example.com/a"},
        headers=AUTH,
    )
    assert historical.status_code == 200
    assert historical.json()["idempotent_replay"] is True
    assert historical.json()["input_state"] == "error"
    historical_bad = client.post(
        f"/api/v1/tasks/{task_id}/input/url",
        json={"input_operation_id": operation_id, "url": "https://example.com/z"},
        headers=AUTH,
    )
    assert historical_bad.status_code == 409


def test_url_download_preserves_uploaded_subtitle(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    _upload_all(client, task_id, MEDIA, filename="old.mp4", kind="media")
    _upload_all(client, task_id, SRT, filename="sub.srt", kind="subtitle")
    task_dir = app.state.task_store.task_dir(task_id)
    subtitle = "output/input/sub.srt"
    assert (task_dir / subtitle).is_file()

    def ok(url: str, task_dir: Path, resolution: str | None, cookies_path: str | None) -> dict:
        target = task_dir / "output" / "v.mp4"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(MEDIA)
        return {"path": "output/v.mp4", "type": "video", "title": "V"}

    app.state.upload_service.downloader = ok
    started = client.post(
        f"/api/v1/tasks/{task_id}/input/url",
        json={"input_operation_id": str(uuid.uuid4()), "url": "https://example.com/v"},
        headers=AUTH,
    )
    assert started.status_code == 202, started.text
    _wait_input_state(client, task_id, "ready")
    manifest = json.loads((task_dir / "output/input_manifest.json").read_text())
    assert manifest["path"] == "output/v.mp4"
    assert manifest["subtitle"] == subtitle
    assert (task_dir / subtitle).is_file()


def test_url_failure_quarantines_staging_and_keeps_subtitle(
    tmp_path: Path, monkeypatch
) -> None:
    from vl_server import upload_service as module

    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    _upload_all(client, task_id, MEDIA, filename="old.mp4", kind="media")
    _upload_all(client, task_id, SRT, filename="sub.srt", kind="subtitle")
    task_dir = app.state.task_store.task_dir(task_id)

    class FakePopen:
        def __init__(self, args, **kwargs):
            spec = json.loads(Path(args[3]).read_text(encoding="utf-8"))
            (Path(spec["output_dir"]) / "half.mp4.part").write_bytes(b"half")
            self.pid = 999_999
            self.returncode = 1

        def wait(self, timeout=None):
            return 1

        def poll(self):
            return 1

    monkeypatch.setattr(module.subprocess, "Popen", FakePopen)
    started = client.post(
        f"/api/v1/tasks/{task_id}/input/url",
        json={"input_operation_id": str(uuid.uuid4()), "url": "https://example.com/v"},
        headers=AUTH,
    )
    assert started.status_code == 202, started.text
    _wait_input_state(client, task_id, "error")
    assert not list((task_dir / "output").glob("half*"))
    assert list((task_dir / "uploads" / "quarantine").rglob("half.mp4.part"))
    assert (task_dir / "output/input/sub.srt").is_file()
    assert not (task_dir / "output/input_manifest.json").exists()
    meta = app.state.task_store.get(task_id)
    assert meta["input_state"] == "error"
    assert meta["input_operation"]["preserved_subtitle"] == "output/input/sub.srt"

    def ok(url: str, task_dir: Path, resolution: str | None, cookies_path: str | None) -> dict:
        target = task_dir / "output" / "v.mp4"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(MEDIA)
        return {"path": "output/v.mp4", "type": "video", "title": "V"}

    app.state.upload_service.downloader = ok
    retry = client.post(
        f"/api/v1/tasks/{task_id}/input/url",
        json={"input_operation_id": str(uuid.uuid4()), "url": "https://example.com/v"},
        headers=AUTH,
    )
    assert retry.status_code == 202, retry.text
    _wait_input_state(client, task_id, "ready")
    manifest = json.loads((task_dir / "output/input_manifest.json").read_text())
    assert manifest["path"] == "output/v.mp4"
    assert manifest["subtitle"] == "output/input/sub.srt"


def test_delete_input_and_task_are_blocked_while_downloading(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    operation_id = str(uuid.uuid4())
    app.state.task_store.update(
        task_id,
        input_operation={"input_operation_id": operation_id, "state": "downloading"},
        input_state="downloading",
    )
    assert client.delete(f"/api/v1/tasks/{task_id}/input", headers=AUTH).status_code == 409
    assert client.delete(f"/api/v1/tasks/{task_id}", headers=AUTH).status_code == 409

    app.state.task_store.update(task_id, input_operation=None, input_state="empty")
    with app.state.upload_service._proc_guard:
        app.state.upload_service._active_procs[(task_id, "x")] = object()
    try:
        assert client.delete(f"/api/v1/tasks/{task_id}/input", headers=AUTH).status_code == 409
        assert client.delete(f"/api/v1/tasks/{task_id}", headers=AUTH).status_code == 409
    finally:
        with app.state.upload_service._proc_guard:
            app.state.upload_service._active_procs.pop((task_id, "x"), None)
    assert client.delete(f"/api/v1/tasks/{task_id}", headers=AUTH).status_code == 204


def test_run_attempts_block_input_replacement(tmp_path: Path) -> None:
    app = _app(tmp_path, allow_server_local_paths=True)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    pending = _init_upload(client, task_id, SRT, filename="pending.srt", kind="subtitle")
    assert _put(client, task_id, pending["_upload_id"], SRT, 0).status_code == 200
    app.state.task_store.add_run_attempt(
        task_id,
        {
            "run_attempt_id": str(uuid.uuid4()),
            "request_hash": "a" * 64,
            "stage": "transcribe",
            "dubbing": False,
            "from_scratch": False,
            "state": "completed",
            "created_at": 1.0,
            "finished_at": 2.0,
        },
    )
    new_init = client.post(
        f"/api/v1/tasks/{task_id}/upload/init",
        json={
            "upload_id": str(uuid.uuid4()),
            "filename": "new.srt",
            "kind": "subtitle",
            "total_bytes": len(SRT),
            "sha256": hashlib.sha256(SRT).hexdigest(),
        },
        headers=AUTH,
    )
    assert new_init.status_code == 409
    assert new_init.json()["detail"]["code"] == "REMOTE_STATE_CONFLICT"

    completed = client.post(
        f"/api/v1/tasks/{task_id}/upload/{pending['_upload_id']}/complete",
        headers=AUTH,
    )
    assert completed.status_code == 409
    assert completed.json()["detail"]["code"] == "REMOTE_STATE_CONFLICT"

    local = tmp_path / "local.mp4"
    local.write_bytes(MEDIA)
    local_resp = client.post(
        f"/api/v1/tasks/{task_id}/input/local",
        json={"path": str(local), "kind": "media"},
        headers=AUTH,
    )
    assert local_resp.status_code == 409
    assert local_resp.json()["detail"]["code"] == "REMOTE_STATE_CONFLICT"


def test_local_input_imports_auxiliary_subtitle_and_cookies(tmp_path: Path) -> None:
    app = _app(tmp_path, allow_server_local_paths=True)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    media = tmp_path / "local.mp4"
    media.write_bytes(MEDIA)
    subtitle = tmp_path / "extra.srt"
    subtitle.write_bytes(SRT)
    cookies = tmp_path / "cookies.txt"
    cookies.write_bytes(
        b"# Netscape HTTP Cookie File\n.example.com\tTRUE\t/\tFALSE\t0\tsid\tx\n"
    )
    response = client.post(
        f"/api/v1/tasks/{task_id}/input/local",
        json={
            "path": str(media),
            "kind": "media",
            "subtitle_path": str(subtitle),
            "cookies_path": str(cookies),
        },
        headers=AUTH,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["subtitle_path"] == "output/input/extra.srt"
    assert body["cookies_path"] == "cookies/cookies.txt"
    assert body["cookies_upload_id"]
    task_dir = app.state.task_store.task_dir(task_id)
    assert (task_dir / "output/input/extra.srt").is_file()
    assert (task_dir / "cookies/cookies.txt").is_file()
    manifest = json.loads((task_dir / "output/input_manifest.json").read_text())
    assert manifest["path"] == "output/input/local.mp4"
    assert manifest["subtitle"] == "output/input/extra.srt"

    def ok(url: str, task_dir: Path, resolution: str | None, cookies_path: str | None) -> dict:
        target = task_dir / "output" / "v.mp4"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(MEDIA)
        return {"path": "output/v.mp4", "type": "video", "title": "V"}

    app.state.upload_service.downloader = ok
    started = client.post(
        f"/api/v1/tasks/{task_id}/input/url",
        json={
            "input_operation_id": str(uuid.uuid4()),
            "url": "https://example.com/v",
            "cookies_upload_id": body["cookies_upload_id"],
        },
        headers=AUTH,
    )
    assert started.status_code == 202, started.text
    _wait_input_state(client, task_id, "ready")

    other = _create_task(client, n=2)["task_id"]
    conflict = client.post(
        f"/api/v1/tasks/{other}/input/local",
        json={"path": str(subtitle), "kind": "subtitle", "subtitle_path": str(subtitle)},
        headers=AUTH,
    )
    assert conflict.status_code == 422
    assert conflict.json()["detail"]["code"] == "CAPABILITY_NOT_SUPPORTED"


def test_expired_auxiliary_session_does_not_block_ready_main_input(
    tmp_path: Path,
) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    _upload_all(client, task_id, MEDIA, filename="main.mp4", kind="media")
    pending = _init_upload(client, task_id, SRT, filename="extra.srt", kind="subtitle")
    session_dir = app.state.upload_service._session_dir(task_id, pending["_upload_id"])
    session = json.loads((session_dir / "session.json").read_text())
    session["expires_at"] = time.time() - 1
    (session_dir / "session.json").write_text(json.dumps(session), encoding="utf-8")
    assert _task(client, task_id)["input_state"] == "uploading"
    manifest = app.state.upload_service.assert_ready_for_run(task_id)
    assert manifest["path"] == "output/input/main.mp4"
    assert _task(client, task_id)["input_state"] == "ready"


def test_get_upload_takes_task_lock(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    init = _init_upload(client, task_id, SRT)
    service = app.state.upload_service
    started = threading.Event()
    release = threading.Event()

    def hold() -> None:
        with service.locks.acquire(task_id):
            started.set()
            release.wait(5)

    holder = threading.Thread(target=hold)
    holder.start()
    assert started.wait(5)
    result: dict[str, object] = {}

    def call_get() -> None:
        result["response"] = client.get(
            f"/api/v1/tasks/{task_id}/upload/{init['_upload_id']}", headers=AUTH
        )

    getter = threading.Thread(target=call_get)
    getter.start()
    time.sleep(0.2)
    assert getter.is_alive()
    release.set()
    getter.join(5)
    holder.join(5)
    assert result["response"].status_code == 200


def test_download_timeout_kills_process_group(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    task_dir = app.state.task_store.task_dir(task_id)
    pidfile = tmp_path / "download.pid"
    script = tmp_path / "sleep-download.sh"
    script.write_text(f"#!/bin/sh\necho $$ > '{pidfile}'\nsleep 60\n", encoding="utf-8")
    script.chmod(0o755)
    service = app.state.upload_service
    service.python = str(script)
    service.download_timeout_s = 0.5
    _staging_dir, staging_output = service._staging_paths(
        task_dir, str(uuid.uuid4())
    )
    with pytest.raises(VlApiError) as excinfo:
        service._run_downloader(
            task_id,
            str(uuid.uuid4()),
            "https://example.com/v",
            task_dir,
            None,
            None,
            None,
            staging_output,
        )
    assert excinfo.value.code.value == "NODE_TIMEOUT"
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not pidfile.exists():
        time.sleep(0.02)
    assert pidfile.exists()
    _wait_dead(int(pidfile.read_text().strip()))
    assert not service.has_active_download(task_id)


def test_shutdown_kills_active_download(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    pidfile = tmp_path / "shutdown.pid"
    script = tmp_path / "sleep-shutdown.sh"
    script.write_text(f"#!/bin/sh\necho $$ > '{pidfile}'\nsleep 60\n", encoding="utf-8")
    script.chmod(0o755)
    service = app.state.upload_service
    service.python = str(script)
    service.download_timeout_s = 60
    started = client.post(
        f"/api/v1/tasks/{task_id}/input/url",
        json={"input_operation_id": str(uuid.uuid4()), "url": "https://example.com/v"},
        headers=AUTH,
    )
    assert started.status_code == 202, started.text
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not pidfile.exists():
        time.sleep(0.02)
    assert pidfile.exists()
    pid = int(pidfile.read_text().strip())
    service.shutdown()
    _wait_dead(pid)


def test_r4_transport_redirect_ssrf_for_requests_and_urllib(
    tmp_path: Path, monkeypatch
) -> None:
    import http.server

    from yt_dlp.networking import Request

    from vl_server import input_worker as iw

    class Handler(http.server.BaseHTTPRequestHandler):
        hits: list[str] = []

        def do_HEAD(self):  # noqa: N802
            Handler.hits.append(self.path)
            if self.path == "/entry":
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()
            else:
                self.send_error(404)

        def do_GET(self):  # noqa: N802
            Handler.hits.append(self.path)
            if self.path == "/entry":
                self.send_response(302)
                self.send_header(
                    "Location",
                    f"http://127.0.0.1:{self.server.server_port}/private",
                )
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif self.path == "/private":
                body = b"private"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404)

        def log_message(self, *args):  # noqa: D401
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    entry = f"http://127.0.0.1:{server.server_port}/entry"
    real_validate = iw._validate_target

    def fake_validate(url, *, allow_private_urls, resolver=None):
        if str(url).endswith("/entry"):
            return str(url)
        return real_validate(
            url, allow_private_urls=allow_private_urls, resolver=resolver
        )

    monkeypatch.setattr(iw, "_validate_target", fake_validate)
    for key in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "no_proxy",
    ):
        monkeypatch.delenv(key, raising=False)
    try:
        Guarded = iw._build_guarded_ytdlp(
            {
                "allow_private_urls": False,
                "url_egress_enforced": False,
                "proxy": None,
                "cookies_path": None,
            }
        )
        guarded = Guarded(
            {"quiet": True, "noprogress": True, "socket_timeout": 5}
        )
        director = guarded._request_director
        for rh_key in ("Requests", "Urllib"):
            handler = director.handlers.get(rh_key)
            if handler is None:
                continue
            Handler.hits = []
            with pytest.raises(VlApiError) as excinfo:
                handler.send(Request(entry))
            assert excinfo.value.code.value == "PRIVATE_URL_DISABLED"
            assert "/entry" in Handler.hits
            assert "/private" not in Handler.hits, rh_key
        Handler.hits = []
        with pytest.raises(VlApiError) as excinfo:
            guarded.urlopen(Request(entry))
        assert excinfo.value.code.value == "PRIVATE_URL_DISABLED"
        assert "/private" not in Handler.hits

        Control = iw._build_guarded_ytdlp(
            {
                "allow_private_urls": True,
                "url_egress_enforced": False,
                "proxy": None,
                "cookies_path": None,
            }
        )
        control = Control(
            {"quiet": True, "noprogress": True, "socket_timeout": 5}
        )
        control_director = control._request_director
        for rh_key in ("Requests", "Urllib"):
            handler = control_director.handlers.get(rh_key)
            if handler is None:
                continue
            Handler.hits = []
            response = handler.send(Request(entry))
            try:
                response.read()
            finally:
                close = getattr(response, "close", None)
                if callable(close):
                    close()
            assert "/private" in Handler.hits, rh_key
    finally:
        server.shutdown()
        server.server_close()


def _write_stubborn_tree_script(tmp_path: Path, child_pidfile: Path) -> Path:
    script = tmp_path / "stubborn-download.sh"
    script.write_text(
        "#!/bin/sh\n"
        f"'{sys.executable}' -c "
        "'import os,signal,time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"open(\"{child_pidfile}\",\"w\").write(str(os.getpid())); "
        "time.sleep(60)' &\n"
        "sleep 60\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


def _wait_file(path: Path, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and not path.exists():
        time.sleep(0.02)
    assert path.exists()


def test_r17_terminate_process_tree_kills_term_ignoring_child(
    tmp_path: Path,
) -> None:
    import subprocess

    from vl_server.upload_service import UploadService

    child_pidfile = tmp_path / "child.pid"
    script = _write_stubborn_tree_script(tmp_path, child_pidfile)
    proc = subprocess.Popen([str(script)], start_new_session=True)
    pgid = os.getpgid(proc.pid)
    try:
        _wait_file(child_pidfile)
        child_pid = int(child_pidfile.read_text().strip())
        UploadService._terminate_process_tree(proc, pgid=pgid)
        assert proc.poll() is not None
        _wait_dead(child_pid)
        assert UploadService._pgid_alive(pgid) is False
    finally:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except OSError:
            pass
        proc.wait(timeout=5)


def test_r17_download_timeout_kills_term_ignoring_child(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    task_dir = app.state.task_store.task_dir(task_id)
    child_pidfile = tmp_path / "timeout-child.pid"
    script = _write_stubborn_tree_script(tmp_path, child_pidfile)
    service = app.state.upload_service
    service.python = str(script)
    service.download_timeout_s = 1.0
    _staging_dir, staging_output = service._staging_paths(
        task_dir, str(uuid.uuid4())
    )
    with pytest.raises(VlApiError) as excinfo:
        service._run_downloader(
            task_id,
            str(uuid.uuid4()),
            "https://example.com/v",
            task_dir,
            None,
            None,
            None,
            staging_output,
        )
    assert excinfo.value.code.value == "NODE_TIMEOUT"
    _wait_file(child_pidfile)
    child_pid = int(child_pidfile.read_text().strip())
    _wait_dead(child_pid)
    assert not service.has_active_download(task_id)
    with service._proc_guard:
        assert service._active_procs == {}


def test_r17_shutdown_kills_term_ignoring_child(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    child_pidfile = tmp_path / "shutdown-child.pid"
    script = _write_stubborn_tree_script(tmp_path, child_pidfile)
    service = app.state.upload_service
    service.python = str(script)
    service.download_timeout_s = 60
    started = client.post(
        f"/api/v1/tasks/{task_id}/input/url",
        json={"input_operation_id": str(uuid.uuid4()), "url": "https://example.com/v"},
        headers=AUTH,
    )
    assert started.status_code == 202, started.text
    _wait_file(child_pidfile)
    child_pid = int(child_pidfile.read_text().strip())
    service.shutdown()
    _wait_dead(child_pid)
    assert not service.has_active_download(task_id)
    with service._proc_guard:
        assert service._active_procs == {}


def test_r15_expired_auxiliary_complete_refreshes_ready(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    _upload_all(client, task_id, MEDIA, filename="main.mp4", kind="media")
    pending = _init_upload(client, task_id, SRT, filename="sub.srt", kind="subtitle")
    session_dir = app.state.upload_service._session_dir(task_id, pending["_upload_id"])
    session = json.loads((session_dir / "session.json").read_text())
    session["expires_at"] = time.time() - 1
    (session_dir / "session.json").write_text(json.dumps(session), encoding="utf-8")
    assert _task(client, task_id)["input_state"] == "uploading"

    response = client.post(
        f"/api/v1/tasks/{task_id}/upload/{pending['_upload_id']}/complete",
        headers=AUTH,
    )
    assert response.status_code == 410
    assert response.json()["detail"]["code"] == "UPLOAD_SESSION_EXPIRED"
    assert _task(client, task_id)["input_state"] == "ready"
    manifest = app.state.upload_service.assert_ready_for_run(task_id)
    assert manifest["path"] == "output/input/main.mp4"


def test_r15_expired_auxiliary_put_chunk_refreshes_ready(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    _upload_all(client, task_id, MEDIA, filename="main.mp4", kind="media")
    pending = _init_upload(client, task_id, SRT, filename="sub.srt", kind="subtitle")
    session_dir = app.state.upload_service._session_dir(task_id, pending["_upload_id"])
    session = json.loads((session_dir / "session.json").read_text())
    session["expires_at"] = time.time() - 1
    (session_dir / "session.json").write_text(json.dumps(session), encoding="utf-8")
    assert _task(client, task_id)["input_state"] == "uploading"

    response = _put(client, task_id, pending["_upload_id"], SRT, 0)
    assert response.status_code == 410
    assert response.json()["detail"]["code"] == "UPLOAD_SESSION_EXPIRED"
    assert _task(client, task_id)["input_state"] == "ready"
    assert (
        app.state.upload_service.assert_ready_for_run(task_id)["path"]
        == "output/input/main.mp4"
    )


def test_r15_assert_ready_recomputes_externally_expired_session(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)["task_id"]
    _upload_all(client, task_id, MEDIA, filename="main.mp4", kind="media")
    pending = _init_upload(client, task_id, SRT, filename="sub.srt", kind="subtitle")
    session_dir = app.state.upload_service._session_dir(task_id, pending["_upload_id"])
    session = json.loads((session_dir / "session.json").read_text())
    session["state"] = "expired"
    (session_dir / "session.json").write_text(json.dumps(session), encoding="utf-8")
    # Simulate the historical drift: the session is expired but meta is stale.
    app.state.task_store.update(task_id, input_state="uploading")
    assert _task(client, task_id)["input_state"] == "uploading"

    manifest = app.state.upload_service.assert_ready_for_run(task_id)
    assert manifest["path"] == "output/input/main.mp4"
    assert _task(client, task_id)["input_state"] == "ready"
