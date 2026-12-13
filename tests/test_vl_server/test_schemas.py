"""Unit tests for :mod:`vl_server.schemas` (Pydantic v2, offline)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest
from pydantic import BaseModel, TypeAdapter, ValidationError

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from vl_server import schemas  # noqa: E402

CLIENT_INSTANCE_ID = "123e4567-e89b-12d3-a456-426614174000"
CLIENT_TASK_ID = "123e4567-e89b-12d3-a456-426614174001"
REQUEST_HASH = "a" * 64

DOCUMENTED_ERRORS = {
    "AUTH_TOKEN_REQUIRED",
    "AUTH_INVALID_TOKEN",
    "AUTH_RATE_LIMITED",
    "IDEMPOTENCY_CONFLICT",
    "REMOTE_TASK_MISSING",
    "REMOTE_STATE_CONFLICT",
    "NODE_BUSY",
    "REMOTE_TASK_INTERRUPTED",
    "NODE_OFFLINE",
    "NODE_TIMEOUT",
    "NODE_IDENTITY_CHANGED",
    "NODE_HAS_ACTIVE_TASKS",
    "NODE_HAS_REMOTE_TASKS",
    "INPUT_NOT_READY",
    "INPUT_DOWNLOAD_FAILED",
    "URL_DOWNLOAD_DISABLED",
    "CHECKPOINT_INVALID",
    "UPLOAD_OFFSET_CONFLICT",
    "UPLOAD_INCOMPLETE",
    "UPLOAD_IN_USE",
    "UPLOAD_HASH_MISMATCH",
    "UPLOAD_SESSION_EXPIRED",
    "NO_AUDIO_STREAM",
    "SOURCE_CHANGED",
    "SUBTITLE_CONFLICT",
    "ARTIFACT_DOWNLOAD_FAILED",
    "ARTIFACT_INVALID",
    "CAPABILITY_NOT_SUPPORTED",
    "REVIEW_INVALID",
    "SERVER_LOCAL_PATH_DISABLED",
    "PRIVATE_URL_DISABLED",
    "QUOTA_EXCEEDED",
}

ALLOWED_HTTP_STATUSES = {401, 403, 404, 409, 410, 413, 422, 429, 502, 504}


def _create_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "client_instance_id": CLIENT_INSTANCE_ID,
        "client_task_id": CLIENT_TASK_ID,
        "request_hash": REQUEST_HASH,
        "label": "Lecture_01.mkv",
        "config_override": {"whisper": {"language": "en"}, "target_language": "简体中文"},
        "custom_terms_override": [{"src": "vgrep", "tgt": "vgrep", "note": "项目名不翻译"}],
    }
    payload.update(overrides)
    return payload


def test_error_codes_cover_the_documented_table():
    names = {member.name for member in schemas.ErrorCode}
    assert names == DOCUMENTED_ERRORS
    assert len(names) >= 32
    assert all(member.value == member.name for member in schemas.ErrorCode)
    assert set(schemas.ERROR_CODE_HTTP_STATUS) == set(schemas.ErrorCode)


def test_error_code_http_status_mapping_is_valid():
    statuses = set(schemas.ERROR_CODE_HTTP_STATUS.values())
    assert statuses <= ALLOWED_HTTP_STATUSES
    assert schemas.ERROR_CODE_HTTP_STATUS[schemas.ErrorCode.NODE_OFFLINE] == 502
    assert schemas.ERROR_CODE_HTTP_STATUS[schemas.ErrorCode.NODE_TIMEOUT] == 504
    assert schemas.ERROR_CODE_HTTP_STATUS[schemas.ErrorCode.UPLOAD_SESSION_EXPIRED] == 410
    assert schemas.ERROR_CODE_HTTP_STATUS[schemas.ErrorCode.ARTIFACT_DOWNLOAD_FAILED] == 502
    assert schemas.ERROR_CODE_HTTP_STATUS[schemas.ErrorCode.ARTIFACT_INVALID] == 422
    assert schemas.ERROR_CODE_HTTP_STATUS[schemas.ErrorCode.QUOTA_EXCEEDED] == 413
    assert schemas.ERROR_CODE_HTTP_STATUS[schemas.ErrorCode.AUTH_TOKEN_REQUIRED] == 401


def test_error_response_shape_and_retryable_defaults():
    response = schemas.error_response(
        schemas.ErrorCode.AUTH_INVALID_TOKEN,
        "访问令牌无效或已过期",
        task_id="t-1",
    )
    payload = response.model_dump(mode="json")
    assert payload == {
        "detail": {
            "code": "AUTH_INVALID_TOKEN",
            "message": "访问令牌无效或已过期",
            "retryable": False,
            "extra": {"task_id": "t-1"},
        }
    }
    assert set(payload["detail"]) == {"code", "message", "retryable", "extra"}

    assert schemas.error_response("NODE_TIMEOUT", "超时").detail.retryable is True
    assert schemas.error_response("NODE_OFFLINE", "离线").detail.retryable is True
    assert schemas.error_response("AUTH_RATE_LIMITED", "限流").detail.retryable is True
    # §1.3: NODE_BUSY keeps the same attempt and retries after waiting.
    assert schemas.error_response("NODE_BUSY", "忙").detail.retryable is True
    assert schemas.error_response("NODE_BUSY", "忙", retryable=False).detail.retryable is False
    assert schemas.error_response("NODE_TIMEOUT", "超时", retryable=False).detail.retryable is False
    with pytest.raises(ValueError):
        schemas.error_response("NOT_A_REAL_CODE", "x")


def test_retryable_by_default_covers_every_error_code():
    assert isinstance(schemas.RETRYABLE_BY_DEFAULT, frozenset)
    assert schemas.RETRYABLE_BY_DEFAULT == {
        schemas.ErrorCode.AUTH_RATE_LIMITED,
        schemas.ErrorCode.NODE_BUSY,
        schemas.ErrorCode.NODE_OFFLINE,
        schemas.ErrorCode.NODE_TIMEOUT,
    }
    assert schemas.RETRYABLE_BY_DEFAULT <= set(schemas.ErrorCode)
    # Every documented code gets a decided default: in the set or explicitly not.
    for code in schemas.ErrorCode:
        expected = code in schemas.RETRYABLE_BY_DEFAULT
        assert schemas.error_response(code, "x").detail.retryable is expected

    for code in (
        schemas.ErrorCode.IDEMPOTENCY_CONFLICT,
        schemas.ErrorCode.SOURCE_CHANGED,
        schemas.ErrorCode.CHECKPOINT_INVALID,
        schemas.ErrorCode.AUTH_TOKEN_REQUIRED,
        schemas.ErrorCode.AUTH_INVALID_TOKEN,
        schemas.ErrorCode.REMOTE_TASK_MISSING,
    ):
        assert schemas.error_response(code, "x").detail.retryable is False
    assert schemas.ERROR_CODE_HTTP_STATUS[schemas.ErrorCode.NODE_BUSY] == 409


def test_health_field_order_matches_documentation():
    assert list(schemas.HealthOut.model_fields) == [
        "status",
        "service",
        "api_version",
        "auth_required",
    ]
    health = schemas.HealthOut(
        status="ok",
        service="videolingo-vl-server",
        api_version="1",
        auth_required=True,
    )
    assert health.model_dump() == {
        "status": "ok",
        "service": "videolingo-vl-server",
        "api_version": "1",
        "auth_required": True,
    }
    with pytest.raises(ValidationError):
        schemas.HealthOut(status="degraded", service="s", api_version="1", auth_required=False)


def test_request_hash_ignores_mapping_key_order_and_request_hash_itself():
    base = _create_payload()
    reordered = {
        "custom_terms_override": base["custom_terms_override"],
        "request_hash": "b" * 64,
        "config_override": {
            "target_language": "简体中文",
            "whisper": {"language": "en"},
        },
        "client_task_id": CLIENT_TASK_ID,
        "client_instance_id": CLIENT_INSTANCE_ID,
        "label": "Lecture_01.mkv",
    }
    first = schemas.compute_request_hash(base, schemas.CreateTaskRequest)
    second = schemas.compute_request_hash(reordered, schemas.CreateTaskRequest)
    assert first == second
    assert len(first) == 64
    int(first, 16)


def test_request_hash_applies_defaults_and_excludes_missing_request_hash():
    class OptionalHashRequest(BaseModel):
        name: str
        count: int = 1
        note: str | None = None
        request_hash: str | None = None

    without_hash = schemas.compute_request_hash({"name": "a"}, OptionalHashRequest)
    with_hash = schemas.compute_request_hash(
        {"name": "a", "request_hash": "c" * 64}, OptionalHashRequest
    )
    explicit_defaults = schemas.compute_request_hash(
        {"name": "a", "count": 1, "note": None}, OptionalHashRequest
    )
    assert without_hash == with_hash == explicit_defaults

    base = _create_payload()
    omitted_label = dict(base)
    omitted_label.pop("label")
    assert schemas.compute_request_hash(
        omitted_label, schemas.CreateTaskRequest
    ) == schemas.compute_request_hash(
        dict(omitted_label, label=None), schemas.CreateTaskRequest
    )
    assert schemas.compute_request_hash(
        dict(base, request_hash="d" * 64), schemas.CreateTaskRequest
    ) == schemas.compute_request_hash(base, schemas.CreateTaskRequest)


def test_request_hash_is_utf8_and_ensure_ascii_false():
    class Note(BaseModel):
        text: str

    value = "中文术语：视频翻译"
    canonical = json.dumps(
        {"text": value}, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    expected = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    assert schemas.compute_request_hash(Note(text=value)) == expected

    ascii_escaped = json.dumps(
        {"text": value}, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    )
    assert hashlib.sha256(ascii_escaped.encode("utf-8")).hexdigest() != expected


def test_request_hash_number_bool_null_and_array_order():
    class Values(BaseModel):
        number: float
        flag: bool
        optional: str | None
        items: list[str]

    first = Values(number=1.5, flag=True, optional=None, items=["a", "b"])
    second = Values(number=1.5, flag=True, optional=None, items=["a", "b"])
    assert schemas.compute_request_hash(first) == schemas.compute_request_hash(second)
    assert schemas.compute_request_hash(first) == schemas.compute_request_hash(
        first.model_dump(), Values
    )

    reversed_items = Values(number=1.5, flag=True, optional=None, items=["b", "a"])
    assert schemas.compute_request_hash(reversed_items) != schemas.compute_request_hash(first)

    other_number = Values(number=1.25, flag=True, optional=None, items=["a", "b"])
    other_flag = Values(number=1.5, flag=False, optional=None, items=["a", "b"])
    with_optional = Values(number=1.5, flag=True, optional="x", items=["a", "b"])
    hashes = {
        schemas.compute_request_hash(item)
        for item in (first, other_number, other_flag, with_optional)
    }
    assert len(hashes) == 4


def test_verify_request_hash_never_raises():
    base = _create_payload()
    valid_hash = schemas.compute_request_hash(base, schemas.CreateTaskRequest)
    assert schemas.verify_request_hash(
        dict(base, request_hash=valid_hash), schemas.CreateTaskRequest
    )
    assert not schemas.verify_request_hash(
        dict(base, request_hash="e" * 64), schemas.CreateTaskRequest
    )
    assert not schemas.verify_request_hash({"name": 1}, None)
    assert not schemas.verify_request_hash("not-a-payload", None)
    assert not schemas.verify_request_hash({"unknown": True}, schemas.CreateTaskRequest)


def test_request_hash_is_lower_cased_and_verified_case_insensitively():
    base = _create_payload()
    lower_hash = schemas.compute_request_hash(base, schemas.CreateTaskRequest)
    upper_hash = lower_hash.upper()
    assert upper_hash != lower_hash

    # The model accepts A-F but stores the canonical lower case form.
    request = schemas.CreateTaskRequest.model_validate(dict(base, request_hash=upper_hash))
    assert request.request_hash == lower_hash
    assert request.model_dump()["request_hash"] == lower_hash

    assert schemas.verify_request_hash(dict(base, request_hash=lower_hash), schemas.CreateTaskRequest)
    assert schemas.verify_request_hash(dict(base, request_hash=upper_hash), schemas.CreateTaskRequest)
    mixed_hash = "".join(
        char.upper() if index % 2 else char for index, char in enumerate(lower_hash)
    )
    assert schemas.verify_request_hash(dict(base, request_hash=mixed_hash), schemas.CreateTaskRequest)

    other_content = dict(base, label="Another.mkv")
    assert not schemas.verify_request_hash(
        dict(other_content, request_hash=upper_hash), schemas.CreateTaskRequest
    )

    # A payload model without its own normaliser still verifies either case.
    class CustomHash(BaseModel):
        name: str
        request_hash: str | None = None

    computed = schemas.compute_request_hash({"name": "a"}, CustomHash)
    assert schemas.verify_request_hash({"name": "a", "request_hash": computed.upper()}, CustomHash)
    assert schemas.verify_request_hash({"name": "a", "request_hash": computed}, CustomHash)

    for invalid in (lower_hash[:63], lower_hash + "0", "z" * 64, "0x" + lower_hash[2:]):
        with pytest.raises(ValidationError):
            schemas.CreateTaskRequest.model_validate(dict(base, request_hash=invalid))


def test_compute_request_hash_requires_a_model_for_mappings():
    with pytest.raises(TypeError):
        schemas.compute_request_hash({"name": "a"})


def test_write_models_forbid_unknown_fields_and_validate_uuids():
    base = _create_payload()
    request = schemas.CreateTaskRequest.model_validate(base)
    assert request.client_instance_id == CLIENT_INSTANCE_ID  # not normalised

    with pytest.raises(ValidationError):
        schemas.CreateTaskRequest.model_validate(dict(base, unknown_field=1))
    with pytest.raises(ValidationError):
        schemas.CreateTaskRequest.model_validate(dict(base, client_task_id="not-a-uuid"))
    with pytest.raises(ValidationError):
        schemas.TermIn.model_validate({"src": "a", "tgt": "b", "note": "", "extra": 1})


def test_enum_value_sets_match_the_documentation():
    assert {member.value for member in schemas.TaskState} == {
        "idle",
        "running",
        "paused",
        "stopping",
        "stopped",
        "completed",
        "error",
        "interrupted",
        "archiving",
        "archived",
    }
    assert {member.value for member in schemas.InputState} == {
        "empty",
        "uploading",
        "downloading",
        "ready",
        "error",
    }
    assert {member.value for member in schemas.PauseState} == {
        "none",
        "requested",
        "paused",
        "review",
    }
    assert {member.value for member in schemas.PauseKind} == {"terminology", "translation", "user"}
    assert {member.value for member in schemas.ContentEventType} == {
        "terminal",
        "step",
        "checkpoint",
        "status",
        "end",
    }
    assert {member.value for member in schemas.StreamEventType} == {
        "terminal",
        "step",
        "checkpoint",
        "status",
        "end",
        "snapshot",
    }
    assert schemas.EventType is schemas.StreamEventType
    assert set(schemas.CONTENT_EVENT_DATA_FIELDS) == set(schemas.ContentEventType)


def test_page_response_and_progress_constraints():
    page = schemas.PageResponse[schemas.ArtifactOut](
        items=[
            {
                "name": "src.srt",
                "kind": "subtitle",
                "size_bytes": 12,
                "sha256": None,
                "mtime": None,
                "is_placeholder": False,
                "available": True,
            }
        ],
        total=1,
    )
    assert page.limit == 50
    assert page.offset == 0
    assert page.items[0].kind == "subtitle"
    with pytest.raises(ValidationError):
        schemas.PageResponse[schemas.ArtifactOut](items=[], total=0, limit=0)
    with pytest.raises(ValidationError):
        schemas.PageResponse[schemas.ArtifactOut](items=[], total=0, limit=201)
    with pytest.raises(ValidationError):
        schemas.PageResponse[schemas.ArtifactOut](items=[], total=-1)

    assert schemas.StepProgressOut(
        step_index=0, total_steps=3, label="Word-level transcription", progress=0.0
    ).progress == 0.0
    with pytest.raises(ValidationError):
        schemas.StepProgressOut(step_index=0, total_steps=3, label="x", progress=-0.1)
    with pytest.raises(ValidationError):
        schemas.StepProgressOut(step_index=0, total_steps=3, label="x", progress=1.1)
    with pytest.raises(ValidationError):
        schemas.StepProgressOut(step_index=0, total_steps=0, label="x", progress=0.5)


def _task_status_payload() -> dict[str, object]:
    """Minimal legal payload: only the documented required fields."""
    return {
        "task_id": "task-1",
        "client_instance_id": CLIENT_INSTANCE_ID,
        "client_task_id": CLIENT_TASK_ID,
        "instance_id": "node-1",
        "server_boot_id": "boot-1",
        "state": "running",
        "input_state": "ready",
        "remote_revision": 3,
        "pause_state": "none",
        "input": {
            "kind": "video",
            "name": "input.mp4",
            "title": "Lecture 01",
            "duration_s": 12.5,
            "sha256": "f" * 64,
        },
        "artifacts": [
            {
                "name": "src.srt",
                "kind": "subtitle",
                "size_bytes": 42,
                "sha256": "a" * 64,
                "mtime": 1700000000.0,
                "is_placeholder": False,
                "available": True,
            }
        ],
        "created_at": 1700000000.0,
        "updated_at": 1700000010.5,
    }


def test_task_status_round_trip_and_field_set():
    status = schemas.TaskStatusOut.model_validate(_task_status_payload())
    assert status.state is schemas.TaskState.RUNNING
    assert status.active_run_attempt_id is None
    assert status.pause_kind is None
    assert status.pause_message is None
    assert status.step is None
    assert status.error is None
    assert status.finished_at is None
    dumped = status.model_dump(mode="json")
    assert schemas.TaskStatusOut.model_validate(dumped) == status
    assert set(dumped) == {
        "task_id",
        "client_instance_id",
        "client_task_id",
        "instance_id",
        "server_boot_id",
        "state",
        "input_state",
        "active_run_attempt_id",
        "remote_revision",
        "pause_state",
        "pause_kind",
        "pause_message",
        "step",
        "error",
        "input",
        "artifacts",
        "created_at",
        "updated_at",
        "finished_at",
    }

    full = dict(
        _task_status_payload(),
        active_run_attempt_id="attempt-1",
        pause_state="review",
        pause_kind="terminology",
        pause_message="术语待审核",
        step={
            "step_index": 1,
            "total_steps": 6,
            "label": "Sentence segmentation using NLP and LLM",
            "progress": 0.25,
        },
        finished_at=1700000020.0,
    )
    full_status = schemas.TaskStatusOut.model_validate(full)
    assert full_status.pause_kind is schemas.PauseKind.TERMINOLOGY
    assert full_status.step is not None and full_status.step.progress == 0.25
    assert schemas.TaskStatusOut.model_validate(full_status.model_dump(mode="json")) == full_status


CONTENT_EVENT_DATA: dict[str, dict[str, object]] = {
    "terminal": {"chunk": "你好\n"},
    "step": {
        "step_index": 2,
        "total_steps": 6,
        "label": "Term extraction",
        "progress": 0.4,
        "stage": "translating",
    },
    "checkpoint": {"kind": "terminology", "message": "术语待审核"},
    "status": {
        "state": "running",
        "active": True,
        "remote_revision": 3,
        "pause_state": "none",
        "progress": 0.4,
        "error": None,
        "artifacts": [],
    },
    "end": {"final_state": "completed"},
}


def _content_event_payload(event: str, seq: int = 7, **data_overrides: object) -> dict[str, object]:
    data: dict[str, object] = {"seq": seq, "ts": 1730000000.25, "run_attempt_id": "attempt-1"}
    data.update(CONTENT_EVENT_DATA[event])
    data.update(data_overrides)
    return {"seq": seq, "event": event, "data": data}


def _snapshot_payload(seq: int = 5, **data_overrides: object) -> dict[str, object]:
    data: dict[str, object] = {
        "seq": seq,
        "task": _task_status_payload(),
        "replay_from_seq": seq + 1,
        "latest_seq": seq + 3,
    }
    data.update(data_overrides)
    return {"seq": seq, "event": "snapshot", "data": data}


def test_content_event_record_round_trips_the_documented_persisted_shape():
    record = {
        "seq": 42,
        "event": "terminal",
        "data": {"seq": 42, "ts": 1.5, "run_attempt_id": "a", "chunk": "你好"},
    }
    parsed = schemas.ContentEventRecord.model_validate(record)
    assert parsed.event is schemas.ContentEventType.TERMINAL
    assert parsed.data["chunk"] == "你好"
    dumped = parsed.model_dump(mode="json")
    assert dumped == record
    assert "ts" not in dumped  # ts lives inside data, never on the record
    assert "run_attempt_id" not in dumped
    assert schemas.ContentEventRecord.model_validate(dumped) == parsed


@pytest.mark.parametrize("event", sorted(CONTENT_EVENT_DATA))
def test_every_content_event_round_trips_with_its_documented_data_keys(event):
    payload = _content_event_payload(event)
    parsed = schemas.ContentEventRecord.model_validate(payload)
    assert parsed.event is schemas.ContentEventType(event)
    assert parsed.data["seq"] == parsed.seq
    assert set(schemas.CONTENT_EVENT_DATA_FIELDS[parsed.event]) <= set(parsed.data)
    assert parsed.model_dump(mode="json") == payload


@pytest.mark.parametrize(
    ("event", "key"),
    [
        ("terminal", "chunk"),
        ("step", "stage"),
        ("checkpoint", "message"),
        ("status", "artifacts"),
        ("end", "final_state"),
    ],
)
def test_content_event_without_a_required_data_key_is_rejected(event, key):
    payload = _content_event_payload(event)
    payload["data"].pop(key)
    with pytest.raises(ValidationError):
        schemas.ContentEventRecord.model_validate(payload)


def test_content_event_data_seq_must_match_the_record_seq():
    payload = _content_event_payload("terminal", seq=42)
    assert schemas.ContentEventRecord.model_validate(payload).seq == 42
    payload["data"]["seq"] = 41
    with pytest.raises(ValidationError):
        schemas.ContentEventRecord.model_validate(payload)
    with pytest.raises(ValidationError):
        schemas.ContentEventRecord.model_validate(_content_event_payload("terminal", seq=-1))
    with pytest.raises(ValidationError):
        # error/artifact_update/replay_gap are not §2.7 VL content events.
        schemas.ContentEventRecord.model_validate(
            {"seq": 1, "event": "artifact_update", "data": {"seq": 1}}
        )


def test_snapshot_frame_requires_the_documented_data_and_seq_invariants():
    valid = schemas.SnapshotFrame.model_validate(_snapshot_payload(seq=5))
    assert valid.event == "snapshot"
    assert valid.data.seq == 5
    assert valid.data.replay_from_seq == 6
    assert isinstance(valid.data.task, schemas.TaskStatusOut)
    dumped = valid.model_dump(mode="json")
    assert dumped["event"] == "snapshot"
    assert set(dumped["data"]) == {"seq", "task", "replay_from_seq", "latest_seq"}
    assert schemas.SnapshotFrame.model_validate(dumped) == valid

    with pytest.raises(ValidationError):
        schemas.SnapshotFrame.model_validate({"seq": 5, "event": "snapshot", "data": {}})

    missing_task = _snapshot_payload()
    missing_task["data"].pop("task")
    with pytest.raises(ValidationError):
        schemas.SnapshotFrame.model_validate(missing_task)

    with pytest.raises(ValidationError):
        schemas.SnapshotFrame.model_validate(_snapshot_payload(replay_from_seq=8))
    with pytest.raises(ValidationError):
        schemas.SnapshotFrame.model_validate(_snapshot_payload(seq=5, latest_seq=4))
    mismatched_seq = _snapshot_payload(seq=5)
    mismatched_seq["seq"] = 6
    with pytest.raises(ValidationError):
        schemas.SnapshotFrame.model_validate(mismatched_seq)


def test_event_envelope_discriminates_snapshot_from_content_events():
    adapter = TypeAdapter(schemas.EventEnvelope)

    content = adapter.validate_python(_content_event_payload("step"))
    assert isinstance(content, schemas.ContentEventRecord)
    assert content.event is schemas.ContentEventType.STEP
    assert adapter.dump_python(content, mode="json") == _content_event_payload("step")

    snapshot = adapter.validate_python(_snapshot_payload(seq=0))
    assert isinstance(snapshot, schemas.SnapshotFrame)
    assert snapshot.seq == 0 and snapshot.data.replay_from_seq == 1

    with pytest.raises(ValidationError):
        adapter.validate_python({"seq": 1, "event": "not-an-event", "data": {"seq": 1}})


def test_capabilities_accepts_the_documented_example_and_ignores_extra_fields():
    payload = {
        "api_version": "1",
        "instance_id": "vl-node-uuid",
        "server_boot_id": "boot-uuid",
        "videolingo_version": "3.2.0",
        "platform": "linux",
        "max_concurrent_workers": 1,
        "active_workers": 0,
        "allow_server_local_paths": False,
        "allow_private_urls": False,
        "public_mode": True,
        "url_download_enabled": False,
        "url_transfer_modes": ["video"],
        "url_egress_enforced": False,
        "max_upload_bytes": 4294967296,
        "upload_idle_timeout_s": 86400,
        "features": {"demucs_available": True, "whisperx_available": False},
        "device_slots": [{"slot_id": "gpu0", "kind": "cuda", "memory_budget_bytes": 0}],
        "allowed_video_formats": ["mp4", "mov"],
        "allowed_audio_formats": ["wav", "mp3"],
        "recognition_languages": [{"code": "auto", "label": "Auto"}],
        "burn_modes": ["bilingual", "translation", "source"],
        "tts_providers": {
            "OpenLux": {"methods": ["openai_tts"], "shared_key_paths": ["openai_tts.api_key"]}
        },
        "future_optional_field": "ignored",
    }
    capabilities = schemas.CapabilitiesOut.model_validate(payload)
    dumped = capabilities.model_dump()
    assert dumped["device_slots"][0]["slot_id"] == "gpu0"
    assert dumped["tts_providers"]["OpenLux"]["methods"] == ["openai_tts"]
    assert "future_optional_field" not in dumped


def test_create_task_response_defaults_and_status_out_fields_are_documented():
    response = schemas.CreateTaskResponse(
        task_id="task-1",
        instance_id="node-1",
        client_instance_id=CLIENT_INSTANCE_ID,
        client_task_id=CLIENT_TASK_ID,
        remote_revision=1,
        idempotent_replay=False,
    )
    assert response.state is schemas.TaskState.IDLE
    assert response.input_state is schemas.InputState.EMPTY
    assert list(schemas.StatusOut.model_fields) == [
        "instance_id",
        "server_boot_id",
        "active_workers",
        "max_concurrent_workers",
        "active_tasks",
        "disk_free_bytes",
        "queue_paused",
    ]
    assert list(schemas.ActiveTaskOut.model_fields) == [
        "task_id",
        "client_task_id",
        "state",
        "run_attempt_id",
    ]
