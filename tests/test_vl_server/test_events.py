"""T1-5 SSE snapshot, disk-first replay, live fan-out and end semantics."""

from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from contextlib import ExitStack
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from vl_server import schemas
from vl_server.app import create_app
from vl_server.routes import events as events_route
from vl_server.settings import load_settings

from ._pipeline_harness import REPO

AUTH = {"Authorization": "Bearer test-token"}


@pytest.fixture(autouse=True)
def _fast_keepalive(monkeypatch):
    monkeypatch.setattr(events_route, "_keepalive_interval", lambda settings: 0.05)
SRT = (
    "1\n00:00:00,000 --> 00:00:01,000\nHello world\n\n"
    "2\n00:00:01,000 --> 00:00:02,000\nSecond line\n\n"
).encode("utf-8")


def _app(tmp_path: Path, **overrides):
    values = {
        "host": "127.0.0.1",
        "data_dir": tmp_path / "data",
        "repo_root": REPO,
        "cli_tokens": ("test-token",),
        "env": {},
    }
    values.update(overrides)
    return create_app(load_settings(**values))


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


def _read_frame(lines) -> dict[str, str] | None:
    frame: dict[str, str] = {}
    for line in lines:
        if line == "":
            return frame
        if line.startswith(":"):
            frame["comment"] = line
            return frame
        key, _, value = line.partition(": ")
        frame[key] = value
    return None


def _stream_validator():
    import jsonschema

    schema = json.loads(
        Path("/home/yxlm/code/v/docs/contracts/videolingo-events-v1.schema.json").read_text(
            encoding="utf-8"
        )
    )
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        resolver = jsonschema.RefResolver.from_schema(schema)
    return jsonschema.Draft202012Validator(
        {"$ref": "#/$defs/VlTaskStreamFrame"}, resolver=resolver
    )


def _read_events(lines, count: int) -> list[dict[str, str]]:
    frames: list[dict[str, str]] = []
    while len(frames) < count:
        frame = _read_frame(lines)
        if frame is None:
            break
        frames.append(frame)
    return frames


def _seed(hub) -> None:
    hub.append(
        "step",
        {"step_index": 0, "total_steps": 2, "label": "ASR", "progress": 0.0, "stage": "transcribe"},
        run_attempt_id="a1",
    )
    hub.append("terminal", {"chunk": "\x1b[31m中文\r输出\x1b[0m"}, run_attempt_id="a1")
    hub.append(
        "status",
        {
            "state": "running",
            "active": True,
            "remote_revision": 1,
            "pause_state": "none",
            "progress": 0.5,
            "error": None,
            "artifacts": [],
        },
        run_attempt_id="a1",
    )
    hub.end_attempt("a1", "completed")


def test_snapshot_replay_and_last_event_id_precedence(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)
    hub = app.state.log_hubs.get(app.state.task_store.task_dir(task_id))
    _seed(hub)
    assert hub.latest_seq == 4

    with client.stream(
        "GET", f"/api/v1/tasks/{task_id}/events?since_seq=1", headers=AUTH
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.headers["cache-control"] == "no-cache"
        assert response.headers["x-accel-buffering"] == "no"
        lines = response.iter_lines()
        frames = _read_events(lines, 4)
    snapshot = json.loads(frames[0]["data"])
    validator = _stream_validator()
    for frame in frames:
        validator.validate(json.loads(frame["data"]))
    assert frames[0]["event"] == "snapshot"
    assert frames[0]["id"] == "1"
    assert snapshot["seq"] == 1
    assert snapshot["data"]["seq"] == 1
    assert snapshot["data"]["replay_from_seq"] == 2
    assert snapshot["data"]["latest_seq"] == 4
    assert snapshot["data"]["task"]["task_id"] == task_id
    assert [int(item["id"]) for item in frames[1:]] == [2, 3, 4]
    assert [json.loads(item["data"])["event"] for item in frames[1:]] == [
        "terminal",
        "status",
        "end",
    ]
    assert all(
        json.loads(item["data"])["data"]["seq"] == int(item["id"])
        for item in frames[1:]
    )
    assert "中文" in json.loads(frames[1]["data"])["data"]["chunk"]
    assert json.loads(frames[-1]["data"])["data"]["final_state"] == "completed"

    with client.stream(
        "GET",
        f"/api/v1/tasks/{task_id}/events?since_seq=0",
        headers={**AUTH, "Last-Event-ID": "2"},
    ) as response:
        frames = _read_events(response.iter_lines(), 3)
    assert frames[0]["id"] == "2"
    snapshot = json.loads(frames[0]["data"])
    assert snapshot["data"]["replay_from_seq"] == 3
    assert [int(item["id"]) for item in frames[1:]] == [3, 4]

    with client.stream(
        "GET", f"/api/v1/tasks/{task_id}/events?since_seq=9", headers=AUTH
    ) as response:
        frames = _read_events(response.iter_lines(), 1)
    assert frames[0]["id"] == "9"
    assert json.loads(frames[0]["data"])["data"]["latest_seq"] == 4


def test_live_frames_reach_every_subscriber_and_end_closes_the_stream(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)
    hub = app.state.log_hubs.get(app.state.task_store.task_dir(task_id))
    url = f"/api/v1/tasks/{task_id}/events?since_seq=0"

    with ExitStack() as stack:
        first = stack.enter_context(client.stream("GET", url, headers=AUTH))
        second = stack.enter_context(client.stream("GET", url, headers=AUTH))
        first_lines = first.iter_lines()
        second_lines = second.iter_lines()
        assert json.loads(_read_frame(first_lines)["data"])["event"] == "snapshot"
        assert json.loads(_read_frame(second_lines)["data"])["event"] == "snapshot"

        def _emit() -> None:
            hub.append("terminal", {"chunk": "live-1"}, run_attempt_id="a1")
            hub.append("terminal", {"chunk": "live-2"}, run_attempt_id="a1")
            hub.end_attempt("a1", "stopped")

        thread = threading.Thread(target=_emit)
        thread.start()
        thread.join(10)
        for lines in (first_lines, second_lines):
            frames = _read_events(lines, 3)
            assert [int(item["id"]) for item in frames] == [1, 2, 3]
            assert [json.loads(item["data"])["event"] for item in frames] == [
                "terminal",
                "terminal",
                "end",
            ]
            assert json.loads(frames[0]["data"])["data"]["chunk"] == "live-1"
            # The live ``end`` closes the generator: no further frame arrives.
            assert _read_frame(lines) is None


def test_keepalive_comment_is_emitted(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(events_route, "_keepalive_interval", lambda settings: 0.05)
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)
    with client.stream(
        "GET", f"/api/v1/tasks/{task_id}/events", headers=AUTH
    ) as response:
        lines = response.iter_lines()
        assert json.loads(_read_frame(lines)["data"])["event"] == "snapshot"
        frame = _read_frame(lines)
    assert frame is not None and frame["comment"].startswith(": keep-alive")


def test_replay_continues_across_restart_without_resetting_seq(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)
    hub = app.state.log_hubs.get(app.state.task_store.task_dir(task_id))
    hub.append("terminal", {"chunk": "before"}, run_attempt_id="a1")
    hub.end_attempt("a1", "completed")
    before = hub.latest_seq

    restarted = _client(_app(tmp_path))
    hub_after = restarted.app.state.log_hubs.get(
        restarted.app.state.task_store.task_dir(task_id)
    )
    frame = hub_after.append("terminal", {"chunk": "after"}, run_attempt_id="a2")
    assert frame.seq == before + 1

    with restarted.stream(
        "GET", f"/api/v1/tasks/{task_id}/events?since_seq=0", headers=AUTH
    ) as response:
        frames = _read_events(response.iter_lines(), before + 2)
    assert int(frames[0]["id"]) == 0
    ids = [int(item["id"]) for item in frames[1:]]
    assert ids == list(range(1, before + 2))
    assert json.loads(frames[-1]["data"])["data"]["chunk"] == "after"


def test_unknown_task_events_is_404(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    response = client.get(
        f"/api/v1/tasks/{uuid.uuid4()}/events", headers=AUTH
    )
    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "REMOTE_TASK_MISSING"


def test_events_require_auth(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)
    response = client.get(f"/api/v1/tasks/{task_id}/events")
    assert response.status_code == 401
    assert response.json()["detail"]["code"] == "AUTH_TOKEN_REQUIRED"


def test_sse_connection_limits_per_task_and_total(tmp_path: Path) -> None:
    app = _app(
        tmp_path,
        max_sse_connections_per_task=2,
        max_sse_connections_total=3,
    )
    stream_client = _client(app)
    second_stream_client = _client(app)
    probe_client = _client(app)
    task1 = _create_task(probe_client, 1)
    task2 = _create_task(probe_client, 2)
    task3 = _create_task(probe_client, 3)
    tracker = app.state.sse_tracker
    with ExitStack() as stack:
        first = stack.enter_context(
            stream_client.stream(
                "GET", f"/api/v1/tasks/{task1}/events", headers=AUTH
            )
        )
        second = stack.enter_context(
            stream_client.stream(
                "GET", f"/api/v1/tasks/{task1}/events", headers=AUTH
            )
        )
        assert first.status_code == 200 and second.status_code == 200
        first_lines = first.iter_lines()
        second_lines = second.iter_lines()
        assert json.loads(_read_frame(first_lines)["data"])["event"] == "snapshot"
        assert json.loads(_read_frame(second_lines)["data"])["event"] == "snapshot"

        denied = probe_client.get(
            f"/api/v1/tasks/{task1}/events", headers=AUTH
        )
        assert denied.status_code == 409
        assert denied.json()["detail"]["code"] == "NODE_BUSY"
        assert denied.json()["detail"]["extra"]["scope"] == "per_task"

        third = stack.enter_context(
            second_stream_client.stream(
                "GET", f"/api/v1/tasks/{task2}/events", headers=AUTH
            )
        )
        assert third.status_code == 200
        third_lines = third.iter_lines()
        assert json.loads(_read_frame(third_lines)["data"])["event"] == "snapshot"

        global_denied = probe_client.get(
            f"/api/v1/tasks/{task3}/events", headers=AUTH
        )
        assert global_denied.status_code == 409
        assert global_denied.json()["detail"]["extra"]["scope"] == "total"

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and tracker.active_total() != 0:
        time.sleep(0.02)
    assert tracker.active_total() == 0
    assert tracker.active_for_task(task1) == 0


def test_slow_consumer_is_disconnected_and_replays_from_disk(
    tmp_path: Path,
) -> None:
    app = _app(tmp_path, sse_queue_maxsize=2)
    client = _client(app)
    task_id = _create_task(client)
    hub = app.state.log_hubs.get(app.state.task_store.task_dir(task_id))
    burst = [f"burst-{index}" for index in range(50)]
    with client.stream(
        "GET", f"/api/v1/tasks/{task_id}/events?since_seq=0", headers=AUTH
    ) as response:
        lines = response.iter_lines()
        assert json.loads(_read_frame(lines)["data"])["event"] == "snapshot"
        for chunk in burst:
            hub.append("terminal", {"chunk": chunk}, run_attempt_id="a1")
        received: list[dict] = []

        def _drain() -> None:
            try:
                for line in lines:
                    if line.startswith("data: "):
                        received.append(json.loads(line[6:]))
            except Exception:
                pass

        thread = threading.Thread(target=_drain)
        thread.start()
        thread.join(5)
        assert not thread.is_alive(), "slow consumer stream did not close"

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and app.state.sse_tracker.active_total() != 0:
        time.sleep(0.02)
    assert app.state.sse_tracker.active_total() == 0

    with client.stream(
        "GET", f"/api/v1/tasks/{task_id}/events?since_seq=0", headers=AUTH
    ) as response:
        frames = _read_events(response.iter_lines(), len(burst) + 1)
    chunks = [
        json.loads(frame["data"])["data"].get("chunk") for frame in frames[1:]
    ]
    assert [chunk for chunk in chunks if chunk in burst] == burst


def test_async_sse_route_does_not_block_health(tmp_path: Path) -> None:
    import inspect

    assert inspect.iscoroutinefunction(events_route.task_events)
    app = _app(tmp_path)
    stream_client = _client(app)
    probe_client = _client(app)
    task_id = _create_task(probe_client)
    with ExitStack() as stack:
        streams = [
            stack.enter_context(
                stream_client.stream(
                    "GET", f"/api/v1/tasks/{task_id}/events", headers=AUTH
                )
            )
            for _ in range(4)
        ]
        stream_lines = [stream.iter_lines() for stream in streams]
        for lines in stream_lines:
            assert json.loads(_read_frame(lines)["data"])["event"] == "snapshot"
        started = time.monotonic()
        health = probe_client.get("/api/v1/health")
        elapsed = time.monotonic() - started
    assert health.status_code == 200
    assert elapsed < 2.0


def test_old_attempt_end_does_not_close_new_attempt_stream(tmp_path: Path) -> None:
    app = _app(tmp_path)
    client = _client(app)
    task_id = _create_task(client)
    store = app.state.task_store
    store.update(task_id, active_run_attempt_id="a2", state="running")
    hub = app.state.log_hubs.get(store.task_dir(task_id))
    with client.stream(
        "GET", f"/api/v1/tasks/{task_id}/events?since_seq=0", headers=AUTH
    ) as response:
        lines = response.iter_lines()
        snapshot = json.loads(_read_frame(lines)["data"])
        assert snapshot["data"]["task"]["active_run_attempt_id"] == "a2"
        hub.end_attempt("a1", "completed")
        hub.append("terminal", {"chunk": "a2-terminal"}, run_attempt_id="a2")
        hub.end_attempt("a2", "completed")
        frames = _read_events(lines, 3)
    assert [json.loads(frame["data"])["event"] for frame in frames] == [
        "end",
        "terminal",
        "end",
    ]
    assert json.loads(frames[0]["data"])["data"]["run_attempt_id"] == "a1"
    assert json.loads(frames[1]["data"])["data"]["chunk"] == "a2-terminal"
    assert json.loads(frames[2]["data"])["data"]["run_attempt_id"] == "a2"
