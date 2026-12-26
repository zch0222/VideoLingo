"""FastAPI application factory with redacted protocol errors (T1-1…T1-5)."""

from __future__ import annotations

import dataclasses
import time
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .artifact_service import ArtifactService
from .auth import AuthRateLimiter, TokenVerifier, VlApiError, extract_request_token
from .config_service import ConfigService
from .executor import TaskExecutor
from .locks import TaskOperationLocks
from .log_hub import LogHubRegistry
from .review_service import ReviewService
from .routes import (
    artifacts_router,
    config_router,
    events_router,
    health_router,
    history_router,
    review_router,
    tasks_router,
    terms_router,
    upload_router,
)
from .routes.events import SseConnectionTracker
from .schemas import ErrorCode, error_response
from .settings import (
    EgressVerifier,
    ServerSettings,
    load_settings,
    redact_secrets,
    validate_settings,
)
from .task_store import TaskStore
from .terms_service import TermsService
from .upload_service import UploadService


def _redact_value(value: Any, secrets: tuple[str, ...]) -> Any:
    if isinstance(value, str):
        return redact_secrets(value, secrets)
    if isinstance(value, dict):
        return {
            redact_secrets(str(key), secrets): _redact_value(item, secrets)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redact_value(item, secrets) for item in value]
    return value


def _active_secrets(request: Request, verifier: TokenVerifier) -> tuple[str, ...]:
    token, _present = extract_request_token(request)
    runtime = tuple(getattr(request.app.state, "runtime_secrets", ()) or ())
    return runtime + tuple(verifier.raw_secrets()) + ((token,) if token else ())


def _error_json(
    code: ErrorCode,
    message: str,
    secrets: tuple[str, ...],
    *,
    retryable: bool | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    response = error_response(
        code,
        redact_secrets(message, secrets),
        retryable=retryable,
        **_redact_value(dict(extra or {}), secrets),
    )
    return response.model_dump(mode="json")


def create_app(
    settings: ServerSettings | None = None,
    *,
    egress_verifier: EgressVerifier | None = None,
    clock: Callable[[], float] | None = None,
) -> FastAPI:
    if settings is None:
        settings = load_settings(egress_verifier=egress_verifier)
    validate_settings(settings)
    if not settings.instance_id or not settings.server_boot_id:
        settings = dataclasses.replace(
            settings,
            instance_id=settings.instance_id or str(uuid.uuid4()),
            server_boot_id=settings.server_boot_id or str(uuid.uuid4()),
        )
    verifier = TokenVerifier(settings.tokens)
    rate_limiter = AuthRateLimiter(
        max_failures=settings.auth_rate_limit_max_failures,
        window_s=settings.auth_rate_limit_window_s,
        ban_s=settings.auth_rate_limit_ban_s,
        trusted_proxies=settings.trusted_proxies,
        clock=clock or time.monotonic,
    )
    docs_enabled = not verifier.auth_required
    repo_root = Path(settings.repo_root).resolve()
    config_service = ConfigService(
        repo_root, settings.data_dir, settings, clock=clock
    )
    terms_service = TermsService(repo_root, lock=config_service.lock)
    secrets = tuple(verifier.raw_secrets()) + config_service.current_secrets()
    store = TaskStore(
        settings.data_dir,
        instance_id=settings.instance_id,
        server_boot_id=settings.server_boot_id,
        clock=clock,
        config_snapshot=config_service.read_snapshot_text,
        terms_snapshot=terms_service.read_bytes,
        repo_root=repo_root,
    )
    store.recover_on_startup(secrets=secrets)
    locks = TaskOperationLocks()
    uploads = UploadService(
        store,
        settings,
        locks=locks,
        clock=clock,
        repo_root=repo_root,
        secrets=secrets,
    )
    hubs = LogHubRegistry(secrets=secrets)
    executor = TaskExecutor(
        store,
        settings,
        uploads,
        locks=locks,
        secrets=secrets,
        hub_factory=hubs.get,
        clock=clock,
        repo_root=repo_root,
    )
    review_service = ReviewService(store, clock=clock)
    artifacts = ArtifactService(
        store,
        settings,
        locks=locks,
        executor=executor,
        clock=clock,
    )
    artifacts.recover_archives()
    runtime_secrets: tuple[str, ...] = secrets

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        yield
        # Stop input downloads (and their process trees) before the executor
        # reconciles leftovers, so no restart recovery races a live download.
        uploads.shutdown()
        executor.shutdown()
        artifacts.shutdown()
        hubs.forget_all()

    app = FastAPI(
        title="VideoLingo VL Server",
        version="0.1.0",
        docs_url="/docs" if docs_enabled else None,
        redoc_url="/redoc" if docs_enabled else None,
        openapi_url="/openapi.json" if docs_enabled else None,
        lifespan=_lifespan,
    )

    def _on_config_secrets(config_secrets: tuple[str, ...]) -> None:
        nonlocal runtime_secrets
        runtime_secrets = tuple(verifier.raw_secrets()) + tuple(config_secrets)
        app.state.runtime_secrets = runtime_secrets
        hubs.update_secrets(runtime_secrets)
        executor.update_secrets(runtime_secrets)
        uploads.update_secrets(runtime_secrets)

    config_service.set_secrets_listener(_on_config_secrets)

    app.state.settings = settings
    app.state.token_verifier = verifier
    app.state.rate_limiter = rate_limiter
    app.state.task_store = store
    app.state.upload_service = uploads
    app.state.task_executor = executor
    app.state.log_hubs = hubs
    app.state.config_service = config_service
    app.state.terms_service = terms_service
    app.state.review_service = review_service
    app.state.artifact_service = artifacts
    app.state.runtime_secrets = runtime_secrets
    app.state.sse_tracker = SseConnectionTracker(
        settings.max_sse_connections_per_task,
        settings.max_sse_connections_total,
    )
    app.state.config_snapshot = config_service.read_snapshot_text
    app.state.terms_snapshot = terms_service.read_bytes
    app.include_router(health_router)
    app.include_router(config_router)
    app.include_router(terms_router)
    app.include_router(tasks_router)
    app.include_router(upload_router)
    app.include_router(review_router)
    app.include_router(artifacts_router)
    app.include_router(history_router)
    app.include_router(events_router)

    @app.exception_handler(VlApiError)
    async def _vl_api_error(request: Request, exc: VlApiError) -> JSONResponse:
        secrets = _active_secrets(request, verifier)
        content = _error_json(
            exc.code,
            exc.message,
            secrets,
            retryable=exc.retryable,
            extra=exc.extra,
        )
        return JSONResponse(content=content, status_code=exc.status_code, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        details = [
            {"loc": list(item.get("loc", [])), "msg": str(item.get("msg", ""))}
            for item in exc.errors()
        ]
        content = _error_json(
            ErrorCode.CAPABILITY_NOT_SUPPORTED,
            "请求参数校验失败",
            _active_secrets(request, verifier),
            retryable=False,
            extra={"errors": details},
        )
        return JSONResponse(content=content, status_code=422)

    @app.exception_handler(Exception)
    async def _unhandled_error(request: Request, exc: Exception) -> JSONResponse:
        secrets = _active_secrets(request, verifier)
        content = {
            "detail": {
                "code": "INTERNAL_ERROR",
                "message": redact_secrets("服务内部错误", secrets),
                "retryable": False,
                "extra": {"error_type": redact_secrets(type(exc).__name__, secrets)},
            }
        }
        return JSONResponse(content=content, status_code=500)

    return app
