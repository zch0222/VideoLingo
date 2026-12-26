"""Pydantic v2 models shared by the VideoLingo side ``/api/v1`` service.

This module only defines structure and enums.  Chinese user facing messages
are produced by the routes (M1); the schemas keep the protocol contract of
``docs/RESTful_API与SSE协议规范.md`` §1.2–1.5 and §2.1–2.3, plus the task
stream frames of §2.7.

Write request models use ``extra="forbid"`` so an unknown field is a 422.
Response models do not forbid extra fields (a newer server may add optional
fields without breaking an older client).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from enum import Enum
from typing import Annotated, Any, Generic, Literal, Mapping, TypeVar, Union

from pydantic import BaseModel, ConfigDict, Discriminator, Field, Tag, field_validator, model_validator

__all__ = [
    "ErrorCode",
    "ERROR_CODE_HTTP_STATUS",
    "RETRYABLE_BY_DEFAULT",
    "ErrorDetail",
    "ErrorResponse",
    "error_response",
    "normalize_error_detail",
    "TaskState",
    "InputState",
    "PauseState",
    "PauseKind",
    "ContentEventType",
    "StreamEventType",
    "EventType",
    "CONTENT_EVENT_DATA_FIELDS",
    "PageResponse",
    "HealthOut",
    "StepProgressOut",
    "ArtifactOut",
    "DeviceSlotOut",
    "RecognitionLanguageOut",
    "TtsProviderOut",
    "CapabilitiesOut",
    "ActiveTaskOut",
    "StatusOut",
    "TaskInputOut",
    "TermIn",
    "CreateTaskRequest",
    "CreateTaskResponse",
    "TaskStatusOut",
    "SecretMetaOut",
    "ConfigOut",
    "ConfigUpdateRequest",
    "LlmProbeRequest",
    "LlmCheckRequest",
    "MaiDetectRegionRequest",
    "TtsShareKeyRequest",
    "FishAudioParseVoiceRequest",
    "ReviewTerminologyPutRequest",
    "ReviewTranslationItem",
    "ReviewTranslationPutRequest",
    "UploadInitRequest",
    "UploadRangeOut",
    "UploadInitResponse",
    "UploadChunkResponse",
    "UrlInputRequest",
    "LocalInputRequest",
    "RunTaskRequest",
    "RunTaskResponse",
    "SnapshotData",
    "SnapshotFrame",
    "ContentEventRecord",
    "EventEnvelope",
    "compute_request_hash",
    "verify_request_hash",
    "UUID_PATTERN",
]


# ---------------------------------------------------------------------------
# Stable error codes (API spec §1.2–1.3)
# ---------------------------------------------------------------------------


class ErrorCode(str, Enum):
    """Every stable machine readable error code of the protocol.

    The value of each member is exactly its name, so JSON output never depends
    on an enum translation table.
    """

    AUTH_TOKEN_REQUIRED = "AUTH_TOKEN_REQUIRED"
    AUTH_INVALID_TOKEN = "AUTH_INVALID_TOKEN"
    AUTH_RATE_LIMITED = "AUTH_RATE_LIMITED"
    IDEMPOTENCY_CONFLICT = "IDEMPOTENCY_CONFLICT"
    REMOTE_TASK_MISSING = "REMOTE_TASK_MISSING"
    REMOTE_STATE_CONFLICT = "REMOTE_STATE_CONFLICT"
    NODE_BUSY = "NODE_BUSY"
    REMOTE_TASK_INTERRUPTED = "REMOTE_TASK_INTERRUPTED"
    NODE_OFFLINE = "NODE_OFFLINE"
    NODE_TIMEOUT = "NODE_TIMEOUT"
    NODE_IDENTITY_CHANGED = "NODE_IDENTITY_CHANGED"
    NODE_HAS_ACTIVE_TASKS = "NODE_HAS_ACTIVE_TASKS"
    NODE_HAS_REMOTE_TASKS = "NODE_HAS_REMOTE_TASKS"
    INPUT_NOT_READY = "INPUT_NOT_READY"
    INPUT_DOWNLOAD_FAILED = "INPUT_DOWNLOAD_FAILED"
    URL_DOWNLOAD_DISABLED = "URL_DOWNLOAD_DISABLED"
    CHECKPOINT_INVALID = "CHECKPOINT_INVALID"
    UPLOAD_OFFSET_CONFLICT = "UPLOAD_OFFSET_CONFLICT"
    UPLOAD_INCOMPLETE = "UPLOAD_INCOMPLETE"
    UPLOAD_IN_USE = "UPLOAD_IN_USE"
    UPLOAD_HASH_MISMATCH = "UPLOAD_HASH_MISMATCH"
    UPLOAD_SESSION_EXPIRED = "UPLOAD_SESSION_EXPIRED"
    NO_AUDIO_STREAM = "NO_AUDIO_STREAM"
    SOURCE_CHANGED = "SOURCE_CHANGED"
    SUBTITLE_CONFLICT = "SUBTITLE_CONFLICT"
    ARTIFACT_DOWNLOAD_FAILED = "ARTIFACT_DOWNLOAD_FAILED"
    ARTIFACT_INVALID = "ARTIFACT_INVALID"
    CAPABILITY_NOT_SUPPORTED = "CAPABILITY_NOT_SUPPORTED"
    REVIEW_INVALID = "REVIEW_INVALID"
    SERVER_LOCAL_PATH_DISABLED = "SERVER_LOCAL_PATH_DISABLED"
    PRIVATE_URL_DISABLED = "PRIVATE_URL_DISABLED"
    QUOTA_EXCEEDED = "QUOTA_EXCEEDED"


#: Primary HTTP status of each error code (API spec §1.3).
#:
#: ``QUOTA_EXCEEDED`` is documented as ``413/507``; 413 (file too large) is the
#: primary mapping because the upload endpoint hits it first.  A disk-space
#: refusal may use 507 via :func:`error_response` at the route layer.
ERROR_CODE_HTTP_STATUS: Mapping[ErrorCode, int] = {
    ErrorCode.AUTH_TOKEN_REQUIRED: 401,
    ErrorCode.AUTH_INVALID_TOKEN: 401,
    ErrorCode.AUTH_RATE_LIMITED: 429,
    ErrorCode.IDEMPOTENCY_CONFLICT: 409,
    ErrorCode.REMOTE_TASK_MISSING: 404,
    ErrorCode.REMOTE_STATE_CONFLICT: 409,
    ErrorCode.NODE_BUSY: 409,
    ErrorCode.REMOTE_TASK_INTERRUPTED: 409,
    ErrorCode.NODE_OFFLINE: 502,
    ErrorCode.NODE_TIMEOUT: 504,
    ErrorCode.NODE_IDENTITY_CHANGED: 409,
    ErrorCode.NODE_HAS_ACTIVE_TASKS: 409,
    ErrorCode.NODE_HAS_REMOTE_TASKS: 409,
    ErrorCode.INPUT_NOT_READY: 409,
    ErrorCode.INPUT_DOWNLOAD_FAILED: 422,
    ErrorCode.URL_DOWNLOAD_DISABLED: 403,
    ErrorCode.CHECKPOINT_INVALID: 409,
    ErrorCode.UPLOAD_OFFSET_CONFLICT: 409,
    ErrorCode.UPLOAD_INCOMPLETE: 409,
    ErrorCode.UPLOAD_IN_USE: 409,
    ErrorCode.UPLOAD_HASH_MISMATCH: 422,
    ErrorCode.UPLOAD_SESSION_EXPIRED: 410,
    ErrorCode.NO_AUDIO_STREAM: 422,
    ErrorCode.SOURCE_CHANGED: 409,
    ErrorCode.SUBTITLE_CONFLICT: 409,
    ErrorCode.ARTIFACT_DOWNLOAD_FAILED: 502,
    ErrorCode.ARTIFACT_INVALID: 422,
    ErrorCode.CAPABILITY_NOT_SUPPORTED: 422,
    ErrorCode.REVIEW_INVALID: 422,
    ErrorCode.SERVER_LOCAL_PATH_DISABLED: 403,
    ErrorCode.PRIVATE_URL_DISABLED: 403,
    ErrorCode.QUOTA_EXCEEDED: 413,
}

#: Error codes whose documented default is ``retryable=True`` (API spec
#: §1.2–§1.3).
#:
#: ``AUTH_RATE_LIMITED`` (429) and the transient node errors are retryable by
#: nature.  ``NODE_BUSY`` (409) explicitly tells the client to keep the same
#: attempt and retry after waiting in ``starting_remote`` (§1.3, §2.5), so it
#: is retryable even though 409 is normally not.  Every other code is not
#: retryable unless the route passes an explicit ``retryable=True``; retrying
#: never means "create a new logical task" or "switch node" (§1.2).
RETRYABLE_BY_DEFAULT: frozenset[ErrorCode] = frozenset(
    {
        ErrorCode.AUTH_RATE_LIMITED,
        ErrorCode.NODE_BUSY,
        ErrorCode.NODE_OFFLINE,
        ErrorCode.NODE_TIMEOUT,
    }
)


class ErrorDetail(BaseModel):
    """The ``detail`` object of every error response (API spec §1.2)."""

    code: ErrorCode
    message: str
    retryable: bool = False
    extra: dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    """``{"detail": {...}}``"""

    detail: ErrorDetail


def error_response(
    code: ErrorCode | str,
    message: str,
    retryable: bool | None = None,
    **extra: Any,
) -> ErrorResponse:
    """Build an :class:`ErrorResponse`.

    ``retryable=None`` applies :data:`RETRYABLE_BY_DEFAULT`: the rate limiter
    and the transient node errors (busy/offline/timeout) are retryable, every
    other code is not.  Pass an explicit boolean when the route knows better.
    ``extra`` becomes ``detail.extra`` and must only carry non sensitive
    diagnostics (``task_id``, ``field``, ...).
    """
    error_code = code if isinstance(code, ErrorCode) else ErrorCode(code)
    if retryable is None:
        retryable = error_code in RETRYABLE_BY_DEFAULT
    return ErrorResponse(
        detail=ErrorDetail(code=error_code, message=message, retryable=retryable, extra=dict(extra))
    )


#: Internal worker/runner failure codes are mapped into the frozen business
#: catalog; the original code is preserved in ``extra.worker_code``.  A
#: pipeline step that cannot be verified must stop automatic recovery, which
#: is exactly the documented ``CHECKPOINT_INVALID`` outcome.
def normalize_error_detail(detail: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(detail, Mapping):
        return None
    raw_code = str(detail.get("code") or "")
    valid = {item.value for item in ErrorCode}
    extra = dict(detail.get("extra") or {})
    if raw_code in valid:
        code = raw_code
    else:
        code = ErrorCode.CHECKPOINT_INVALID.value
        if raw_code:
            extra.setdefault("worker_code", raw_code)
    return {
        "code": code,
        "message": str(detail.get("message") or ""),
        "retryable": bool(detail.get("retryable", False)),
        "extra": extra,
    }


# ---------------------------------------------------------------------------
# Enumerations (API spec §1.1, §2.3, §2.7)
# ---------------------------------------------------------------------------


class TaskState(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPING = "stopping"
    STOPPED = "stopped"
    COMPLETED = "completed"
    ERROR = "error"
    INTERRUPTED = "interrupted"
    ARCHIVING = "archiving"
    ARCHIVED = "archived"


class InputState(str, Enum):
    EMPTY = "empty"
    UPLOADING = "uploading"
    DOWNLOADING = "downloading"
    READY = "ready"
    ERROR = "error"


class PauseState(str, Enum):
    NONE = "none"
    REQUESTED = "requested"
    PAUSED = "paused"
    REVIEW = "review"


class PauseKind(str, Enum):
    TERMINOLOGY = "terminology"
    TRANSLATION = "translation"
    USER = "user"


class ContentEventType(str, Enum):
    """The content events persisted to ``<task_dir>/events.ndjson``.

    API spec §2.7 lists exactly these five as "持久化内容事件".  ``error`` and
    ``artifact_update`` (earlier drafts of the task breakdown) are not VL
    stream events, and ``replay_gap`` is an aggregate-stream snapshot field,
    not an event, so none of them belongs to the persisted content log.
    """

    TERMINAL = "terminal"
    STEP = "step"
    CHECKPOINT = "checkpoint"
    STATUS = "status"
    END = "end"


class StreamEventType(str, Enum):
    """Every ``event`` value one SSE response may carry (API spec §2.7).

    The five :class:`ContentEventType` content events plus the ``snapshot``
    control frame.  ``snapshot`` is never appended to ``events.ndjson``: it is
    sent as the first frame of a connection and rebuilt from the content log
    and the current ``TaskStatusOut``.
    """

    TERMINAL = "terminal"
    STEP = "step"
    CHECKPOINT = "checkpoint"
    STATUS = "status"
    END = "end"
    SNAPSHOT = "snapshot"


#: Backwards compatible name of the full stream-event enum; new code should
#: import :class:`StreamEventType` (all SSE events) or :class:`ContentEventType`
#: (the persisted content log) explicitly.
EventType = StreamEventType

#: Required ``data`` keys of every content event, in documented order (API spec
#: §2.7 table).  ``ts`` and ``run_attempt_id`` live in ``data`` for a content
#: event; the persisted record itself is only ``{seq, event, data}``.
CONTENT_EVENT_DATA_FIELDS: Mapping[ContentEventType, tuple[str, ...]] = {
    ContentEventType.TERMINAL: ("seq", "ts", "run_attempt_id", "chunk"),
    ContentEventType.STEP: (
        "seq",
        "ts",
        "run_attempt_id",
        "step_index",
        "total_steps",
        "label",
        "progress",
        "stage",
    ),
    ContentEventType.CHECKPOINT: ("seq", "ts", "run_attempt_id", "kind", "message"),
    ContentEventType.STATUS: (
        "seq",
        "ts",
        "run_attempt_id",
        "state",
        "active",
        "remote_revision",
        "pause_state",
        "progress",
        "error",
        "artifacts",
    ),
    ContentEventType.END: ("seq", "ts", "run_attempt_id", "final_state"),
}


# ---------------------------------------------------------------------------
# Pagination and health (API spec §1.1, §2.1)
# ---------------------------------------------------------------------------

T = TypeVar("T")


class PageResponse(BaseModel, Generic[T]):
    """The common list envelope: ``{items, total, limit, offset}``."""

    items: list[T]
    total: int = Field(ge=0)
    limit: int = Field(default=50, ge=1, le=200)
    offset: int = Field(default=0, ge=0)


class HealthOut(BaseModel):
    """``GET /api/v1/health``; field order follows the documented example."""

    status: Literal["ok"]
    service: str
    api_version: str
    auth_required: bool


# ---------------------------------------------------------------------------
# Task and capability payloads (API spec §2.1, §2.3)
# ---------------------------------------------------------------------------


class StepProgressOut(BaseModel):
    step_index: int = Field(ge=0)
    total_steps: int = Field(ge=1)
    label: str
    progress: float = Field(ge=0, le=1)


class ArtifactOut(BaseModel):
    name: str
    kind: Literal["subtitle", "video", "audio", "log"]
    size_bytes: int = Field(ge=0)
    sha256: str | None = None
    mtime: float | None = None
    is_placeholder: bool = False
    available: bool = True


class SecretMetaOut(BaseModel):
    """Public metadata of one configured secret; never carries the value itself."""

    model_config = ConfigDict(extra="forbid")

    configured: bool
    hint: str | None = None

    @field_validator("hint")
    @classmethod
    def _hint_shape(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if re.fullmatch(r"\*{4}.{0,4}", value) is None or "\n" in value:
            raise ValueError("hint 必须匹配 ****xxxx（最多 4 个可见字符）")
        return value


class ConfigOut(BaseModel):
    """``GET/PUT /api/v1/config``; secrets only expose metadata (API spec §2.2)."""

    values: dict[str, Any]
    secrets: dict[str, SecretMetaOut]
    revision: int = Field(ge=0)


class ConfigUpdateRequest(BaseModel):
    """``PUT /api/v1/config``; unknown keys are a 422 (API spec §2.2)."""

    model_config = ConfigDict(extra="forbid")

    base_revision: int = Field(ge=0)
    values: dict[str, Any] | None = None
    secret_values: dict[str, str] | None = None
    clear_secrets: list[str] | None = None


HTTP_URL_PATTERN = re.compile(
    r"^https?://[^/\s@?#\x00-\x1f\x7f]+(?:[/?#][^\s\x00-\x1f\x7f]*)?$"
)


def _validate_optional_http_url(value: str | None) -> str | None:
    if value is None:
        return None
    if len(value) > 4096 or HTTP_URL_PATTERN.fullmatch(value) is None:
        raise ValueError("base_url 必须是合法的 http/https URL")
    return value


class LlmProbeRequest(BaseModel):
    """``POST /config/llm/models`` body; both fields optional."""

    model_config = ConfigDict(extra="forbid")

    base_url: str | None = None
    api_key: str | None = None

    @field_validator("base_url")
    @classmethod
    def _url(cls, value: str | None) -> str | None:
        return _validate_optional_http_url(value)


class LlmCheckRequest(LlmProbeRequest):
    """``POST /config/llm/check`` body; optionally overrides model."""

    model: str | None = None


class MaiDetectRegionRequest(BaseModel):
    """``POST /config/mai/detect-region`` body."""

    model_config = ConfigDict(extra="forbid")

    api_key: str | None = None
    regions: list[str] | None = None

    @field_validator("regions")
    @classmethod
    def _regions(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        cleaned: list[str] = []
        for region in value:
            text = region.strip()
            if not text or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text):
                raise ValueError("regions 含空值或控制字符")
            cleaned.append(text)
        return cleaned


class TtsShareKeyRequest(BaseModel):
    """``POST /config/tts/share-key`` body."""

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(min_length=1)
    source_key_path: str | None = None
    api_key: str | None = None


class FishAudioParseVoiceRequest(BaseModel):
    """``POST /config/fish-audio/parse-voice`` body."""

    model_config = ConfigDict(extra="forbid")

    voice_input: str = Field(min_length=1, max_length=2048, pattern=r"^[^\x00-\x1f\x7f]+$")


class ReviewTerminologyPutRequest(BaseModel):
    """``PUT /tasks/{task_id}/review/terminology`` body."""

    model_config = ConfigDict(extra="forbid")

    base_revision: int = Field(ge=0)
    terms: list[TermIn]


class ReviewTranslationItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    Source: str
    Translation: str


class ReviewTranslationPutRequest(BaseModel):
    """``PUT /tasks/{task_id}/review/translation`` body."""

    model_config = ConfigDict(extra="forbid")

    base_revision: int = Field(ge=0)
    items: list[ReviewTranslationItem]


class DeviceSlotOut(BaseModel):
    slot_id: str
    kind: str
    memory_budget_bytes: int = Field(default=0, ge=0)


class RecognitionLanguageOut(BaseModel):
    code: str
    label: str


class TtsProviderOut(BaseModel):
    methods: list[str]
    shared_key_paths: list[str] = Field(default_factory=list)


class CapabilitiesOut(BaseModel):
    """``GET /api/v1/capabilities``; values come from the node, not from defaults here."""

    model_config = ConfigDict(extra="ignore")

    api_version: str
    instance_id: str
    server_boot_id: str
    videolingo_version: str
    platform: str
    max_concurrent_workers: int = Field(ge=0)
    active_workers: int = Field(ge=0)
    allow_server_local_paths: bool
    allow_private_urls: bool
    public_mode: bool
    url_download_enabled: bool
    url_transfer_modes: list[str]
    url_egress_enforced: bool
    max_upload_bytes: int = Field(ge=0)
    upload_idle_timeout_s: int = Field(ge=0)
    features: dict[str, bool]
    device_slots: list[DeviceSlotOut]
    allowed_video_formats: list[str]
    allowed_audio_formats: list[str]
    recognition_languages: list[RecognitionLanguageOut]
    burn_modes: list[str]
    tts_providers: dict[str, TtsProviderOut]


class ActiveTaskOut(BaseModel):
    """The minimal active task summary of ``GET /api/v1/status``."""

    task_id: str
    client_task_id: str
    state: TaskState
    run_attempt_id: str | None = None


class StatusOut(BaseModel):
    instance_id: str
    server_boot_id: str
    active_workers: int = Field(ge=0)
    max_concurrent_workers: int = Field(ge=0)
    active_tasks: list[ActiveTaskOut]
    disk_free_bytes: int = Field(ge=0)
    queue_paused: bool


class TaskInputOut(BaseModel):
    """Input summary of ``TaskStatusOut``; every field is optional by design."""

    kind: str | None = None
    name: str | None = None
    title: str | None = None
    duration_s: float | None = Field(default=None, ge=0)
    sha256: str | None = None


# ---------------------------------------------------------------------------
# Idempotent task creation (API spec §2.3, §1.5)
# ---------------------------------------------------------------------------

#: UUID string form; case is accepted but never normalised so that the client
#: request digest stays recomputable.
UUID_PATTERN = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
#: Upper case ``A-F`` is accepted and normalised to lower case by the model so
#: that ``verify_request_hash`` compares ASCII case-insensitively (§1.5).
_SHA256_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")


class TermIn(BaseModel):
    """One custom terminology row; unknown keys are a 422."""

    model_config = ConfigDict(extra="forbid")

    src: str
    tgt: str
    note: str


class CreateTaskRequest(BaseModel):
    """``POST /api/v1/tasks`` body; unknown keys are a 422."""

    model_config = ConfigDict(extra="forbid")

    client_instance_id: str
    client_task_id: str
    request_hash: str
    label: str | None = None
    config_override: dict[str, Any]
    custom_terms_override: list[TermIn]

    @field_validator("client_instance_id", "client_task_id")
    @classmethod
    def _uuid(cls, value: str) -> str:
        if not UUID_PATTERN.fullmatch(value):
            raise ValueError("必须是 UUID 字符串")
        return value

    @field_validator("request_hash")
    @classmethod
    def _sha256(cls, value: str) -> str:
        if not _SHA256_PATTERN.fullmatch(value):
            raise ValueError("必须是 64 位十六进制 SHA256 摘要")
        # Normalise inside the model: the digest is case-insensitive hex, and
        # compute_request_hash never hashes request_hash itself (§1.5).
        return value.lower()


class CreateTaskResponse(BaseModel):
    task_id: str
    instance_id: str
    client_instance_id: str
    client_task_id: str
    state: TaskState = TaskState.IDLE
    input_state: InputState = InputState.EMPTY
    remote_revision: int = Field(ge=0)
    idempotent_replay: bool


class TaskStatusOut(BaseModel):
    """``GET /api/v1/tasks/{task_id}``; field set of API spec §2.3."""

    task_id: str
    client_instance_id: str
    client_task_id: str
    instance_id: str
    server_boot_id: str
    state: TaskState
    input_state: InputState
    active_run_attempt_id: str | None = None
    remote_revision: int = Field(ge=0)
    pause_state: PauseState
    pause_kind: PauseKind | None = None
    pause_message: str | None = None
    step: StepProgressOut | None = None
    error: ErrorDetail | None = None
    input: TaskInputOut
    artifacts: list[ArtifactOut]
    created_at: float = Field(ge=0)
    updated_at: float = Field(ge=0)
    finished_at: float | None = Field(default=None, ge=0)


# ---------------------------------------------------------------------------
# Upload, URL/local input and execution control (API spec §2.4–§2.5)
# ---------------------------------------------------------------------------


class UploadRangeOut(BaseModel):
    """One received byte range; ``end`` is exclusive."""

    start: int = Field(ge=0)
    end: int = Field(ge=0)

    @model_validator(mode="after")
    def _ordered(self) -> "UploadRangeOut":
        if self.end <= self.start:
            raise ValueError("received range 的 end 必须大于 start")
        return self


class UploadInitRequest(BaseModel):
    """``POST /tasks/{task_id}/upload/init``; unknown keys are a 422."""

    model_config = ConfigDict(extra="forbid")

    upload_id: str
    filename: str
    kind: Literal["media", "subtitle", "cookies"]
    total_bytes: int = Field(ge=0)
    sha256: str
    chunk_size: int | None = Field(default=None, ge=1, le=64 * 1024 * 1024)

    @field_validator("upload_id")
    @classmethod
    def _uuid(cls, value: str) -> str:
        if not UUID_PATTERN.fullmatch(value):
            raise ValueError("必须是 UUID 字符串")
        return value

    @field_validator("filename")
    @classmethod
    def _filename(cls, value: str) -> str:
        if not value.strip() or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
            raise ValueError("文件名不能为空或包含控制字符")
        if len(value) > 512:
            raise ValueError("文件名过长")
        return value

    @field_validator("sha256")
    @classmethod
    def _sha256(cls, value: str) -> str:
        if not _SHA256_PATTERN.fullmatch(value):
            raise ValueError("必须是 64 位十六进制 SHA256 摘要")
        return value.lower()


class UploadInitResponse(BaseModel):
    upload_id: str
    chunk_size: int = Field(ge=1)
    total_bytes: int = Field(ge=0)
    sha256: str
    received_ranges: list[UploadRangeOut]
    bytes_received: int = Field(ge=0)
    expires_at: float = Field(ge=0)
    state: Literal["uploading", "ready", "expired", "corrupt"]
    idempotent_replay: bool


class UploadChunkResponse(BaseModel):
    upload_id: str
    offset: int = Field(ge=0)
    bytes_received: int = Field(ge=0)
    received_ranges: list[UploadRangeOut]
    complete_eligible: bool


class UrlInputRequest(BaseModel):
    """``POST /tasks/{task_id}/input/url``; unknown keys are a 422."""

    model_config = ConfigDict(extra="forbid")

    input_operation_id: str
    url: str
    resolution: str | None = None
    cookies_upload_id: str | None = None
    proxy: str | None = None

    @field_validator("input_operation_id")
    @classmethod
    def _uuid(cls, value: str) -> str:
        if not UUID_PATTERN.fullmatch(value):
            raise ValueError("必须是 UUID 字符串")
        return value

    @field_validator("cookies_upload_id")
    @classmethod
    def _cookies_uuid(cls, value: str | None) -> str | None:
        if value is not None and not UUID_PATTERN.fullmatch(value):
            raise ValueError("必须是 UUID 字符串")
        return value

    @field_validator("url")
    @classmethod
    def _url(cls, value: str) -> str:
        if len(value) > 8192 or any(
            ch.isspace() or ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in value
        ):
            raise ValueError("URL 不能包含空白或控制字符")
        return value

    @field_validator("resolution")
    @classmethod
    def _resolution(cls, value: str | None) -> str | None:
        if value is None:
            return None
        text = value.strip()
        if text.lower() == "best":
            return "best"
        if re.fullmatch(r"\d{3,4}", text):
            return text
        raise ValueError("resolution 仅允许 best 或 3-4 位视频高度")


class LocalInputRequest(BaseModel):
    """``POST /tasks/{task_id}/input/local``; unknown keys are a 422."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1, max_length=4096)
    kind: Literal["media", "subtitle", "cookies"] = "media"
    subtitle_path: str | None = None
    cookies_path: str | None = None


class RunTaskRequest(BaseModel):
    """``POST /tasks/{task_id}/run``; unknown keys are a 422."""

    model_config = ConfigDict(extra="forbid")

    run_attempt_id: str
    request_hash: str
    stage: Literal["transcribe", "subtitles", "dubbing", "all"]
    dubbing: bool = False
    from_scratch: bool = False
    config_patch: dict[str, Any] = Field(default_factory=dict)

    @field_validator("run_attempt_id")
    @classmethod
    def _uuid(cls, value: str) -> str:
        if not UUID_PATTERN.fullmatch(value):
            raise ValueError("必须是 UUID 字符串")
        return value

    @field_validator("request_hash")
    @classmethod
    def _sha256(cls, value: str) -> str:
        if not _SHA256_PATTERN.fullmatch(value):
            raise ValueError("必须是 64 位十六进制 SHA256 摘要")
        return value.lower()


class RunTaskResponse(BaseModel):
    task_id: str
    run_attempt_id: str
    state: TaskState
    remote_revision: int = Field(ge=0)
    idempotent_replay: bool


class ContentEventRecord(BaseModel):
    """One ``events.ndjson`` line: ``{seq, event, data}`` (API spec §2.7).

    ``ts`` and ``run_attempt_id`` live inside ``data``; the persisted record
    has no top-level ``ts``.  ``data`` must carry every key documented for its
    event type (``CONTENT_EVENT_DATA_FIELDS``) and its ``seq`` must equal the
    record's ``seq`` — the same ``seq`` is the SSE ``id``.
    """

    seq: int = Field(ge=0)
    event: ContentEventType
    data: dict[str, Any]

    @model_validator(mode="after")
    def _check_data(self) -> "ContentEventRecord":
        required = CONTENT_EVENT_DATA_FIELDS[self.event]
        missing = [key for key in required if key not in self.data]
        if missing:
            raise ValueError(
                f"{self.event.value} 事件的 data 缺少必填键：{', '.join(missing)}"
            )
        if self.data["seq"] != self.seq:
            raise ValueError("data.seq 必须等于内容事件的顶层 seq")
        return self


class SnapshotData(BaseModel):
    """``data`` of the ``snapshot`` control frame (API spec §2.7)."""

    seq: int = Field(ge=0)
    task: TaskStatusOut
    replay_from_seq: int = Field(ge=0)
    latest_seq: int = Field(ge=0)


class SnapshotFrame(BaseModel):
    """The first frame of one SSE connection (API spec §2.7).

    ``seq`` is the client's confirmed baseline ``Last-Event-ID`` (0 when it has
    none), ``data.replay_from_seq`` is ``seq + 1`` and ``data.latest_seq`` is
    the server's newest content ``seq``.  A snapshot is a control frame, not a
    new content event: it is never appended to ``events.ndjson``.
    """

    seq: int = Field(ge=0)
    event: Literal["snapshot"]
    data: SnapshotData

    @model_validator(mode="after")
    def _check_consistency(self) -> "SnapshotFrame":
        if self.data.seq != self.seq:
            raise ValueError("snapshot 的 data.seq 必须等于顶层 seq（客户端已确认基线）")
        if self.data.replay_from_seq != self.seq + 1:
            raise ValueError("snapshot 的 replay_from_seq 必须等于 seq + 1")
        if self.data.latest_seq < self.seq:
            raise ValueError("snapshot 的 latest_seq 不得小于 seq")
        return self


def _event_frame_tag(value: Any) -> str:
    """Discriminate :data:`EventEnvelope` by the raw ``event`` value."""
    if isinstance(value, Mapping):
        event = value.get("event")
    else:
        event = getattr(value, "event", None)
    return "snapshot" if event == StreamEventType.SNAPSHOT else "content"


#: A parsed SSE frame / ``events.ndjson`` record (API spec §2.7): either the
#: ``snapshot`` control frame or one persisted content event.  Validate raw
#: JSON with ``TypeAdapter(EventEnvelope)``.
EventEnvelope = Annotated[
    Union[
        Annotated[SnapshotFrame, Tag("snapshot")],
        Annotated[ContentEventRecord, Tag("content")],
    ],
    Discriminator(_event_frame_tag),
]


# ---------------------------------------------------------------------------
# Canonical request digest (API spec §1.5)
# ---------------------------------------------------------------------------


def _coerce_payload(payload: BaseModel | Mapping[str, Any], model: type[BaseModel] | None) -> BaseModel:
    if isinstance(payload, BaseModel):
        if model is None:
            return payload
        # Re-validate so that defaults and validators apply even when the
        # caller built the object with model_construct().
        return model.model_validate(payload.model_dump())
    if isinstance(payload, Mapping):
        if model is None:
            raise TypeError("传入 Mapping 时必须提供 model，以应用默认值后再计算摘要")
        return model.model_validate(dict(payload))
    raise TypeError(f"无法计算请求摘要：不支持的 payload 类型 {type(payload).__name__}")


def compute_request_hash(
    payload: BaseModel | Mapping[str, Any],
    model: type[BaseModel] | None = None,
) -> str:
    """SHA256 of the canonical JSON of a validated request (API spec §1.5).

    The payload is validated first (defaults applied, enums/``mode="json"``
    serialisable), ``request_hash`` itself is excluded, ``None`` is kept,
    keys are sorted, the separators are compact and the text is UTF-8 with
    ``ensure_ascii=False``.  List order is preserved.
    """
    obj = _coerce_payload(payload, model)
    canonical = obj.model_dump(mode="json", exclude={"request_hash"}, exclude_none=False)
    text = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_request_hash(
    payload: BaseModel | Mapping[str, Any],
    model: type[BaseModel] | None = None,
) -> bool:
    """True when ``payload.request_hash`` matches the server recomputation.

    The comparison is ASCII case-insensitive: a client may send upper case hex
    (``CreateTaskRequest`` still normalises it to lower case).  Never raises: a
    missing/invalid ``request_hash``, a validation error or an unsupported
    payload type all return ``False``.
    """
    try:
        obj = _coerce_payload(payload, model)
        expected = getattr(obj, "request_hash", None)
        if not isinstance(expected, str) or not expected:
            return False
        computed = compute_request_hash(obj)
        return hmac.compare_digest(computed, expected.lower())
    except Exception:
        return False
