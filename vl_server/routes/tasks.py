"""Logical task CRUD and execution-control routes (T1-2/T1-4)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query, Request, Response

from .. import schemas
from ..auth import VlApiError, require_auth
from ..locks import TaskBusy
from ..task_store import TaskStore

router = APIRouter(prefix="/api/v1", dependencies=[Depends(require_auth)])


def _store(request: Request) -> TaskStore:
    return request.app.state.task_store


@router.post("/tasks", status_code=201, response_model=schemas.CreateTaskResponse)
def create_task(
    payload: schemas.CreateTaskRequest, request: Request, response: Response
) -> schemas.CreateTaskResponse:
    store = _store(request)
    config_service = getattr(request.app.state, "config_service", None)
    terms_service = getattr(request.app.state, "terms_service", None)
    if config_service is not None and terms_service is not None:
        # Cloning a task snapshots config + terms under the same global lock
        # used by config/terms writers (API spec §2.2).
        with config_service.lock:
            config_text = config_service.read_snapshot_text()
            terms_bytes = terms_service.read_bytes()
    else:
        config_text = request.app.state.config_snapshot()
        terms_bytes = request.app.state.terms_snapshot()
    meta, replay = store.create(
        payload,
        config_text=config_text,
        terms_bytes=terms_bytes,
    )
    response.status_code = 200 if replay else 201
    return schemas.CreateTaskResponse(
        task_id=meta["task_id"],
        instance_id=store.instance_id,
        client_instance_id=meta["client_instance_id"],
        client_task_id=meta["client_task_id"],
        state=schemas.TaskState(meta["state"]),
        input_state=schemas.InputState(meta["input_state"]),
        remote_revision=int(meta["remote_revision"]),
        idempotent_replay=replay,
    )


@router.get("/tasks", response_model=schemas.PageResponse[schemas.TaskStatusOut])
def list_tasks(
    request: Request,
    status: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    client_instance_id: str | None = Query(default=None),
    client_task_id: str | None = Query(default=None),
) -> schemas.PageResponse[schemas.TaskStatusOut]:
    store = _store(request)
    items, total = store.list(
        status=status,
        client_instance_id=client_instance_id,
        client_task_id=client_task_id,
        limit=limit,
        offset=offset,
    )
    return schemas.PageResponse[schemas.TaskStatusOut](
        items=[store.status_out(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/tasks/{task_id}", response_model=schemas.TaskStatusOut)
def get_task(task_id: str, request: Request) -> schemas.TaskStatusOut:
    store = _store(request)
    return store.status_out(store.get(task_id))


@router.delete("/tasks/{task_id}", status_code=204)
def delete_task(task_id: str, request: Request) -> Response:
    store = _store(request)
    directory = store.task_dir(task_id)
    locks = request.app.state.task_executor.locks
    uploads = request.app.state.upload_service
    try:
        with locks.acquire(task_id):
            if uploads.has_active_download(task_id):
                raise VlApiError(
                    schemas.ErrorCode.REMOTE_STATE_CONFLICT,
                    "任务存在活跃执行或输入操作，不能删除",
                    extra={"task_id": task_id},
                )
            store.delete(task_id)
    except TaskBusy:
        raise VlApiError(
            schemas.ErrorCode.REMOTE_STATE_CONFLICT,
            "任务存在活跃执行或输入操作，不能删除",
            extra={"task_id": task_id},
        ) from None
    request.app.state.log_hubs.forget(directory)
    locks.forget(task_id)
    review_service = getattr(request.app.state, "review_service", None)
    if review_service is not None:
        review_service.forget(task_id)
    return Response(status_code=204)


@router.post("/tasks/{task_id}/run", status_code=202)
def run_task(
    task_id: str,
    payload: schemas.RunTaskRequest,
    request: Request,
    response: Response,
) -> dict[str, Any]:
    result, replay = request.app.state.task_executor.start_run(task_id, payload)
    response.status_code = 200 if replay else 202
    return result.model_dump(mode="json")


@router.post("/tasks/{task_id}/pause")
def pause_task(task_id: str, request: Request) -> dict[str, Any]:
    return request.app.state.task_executor.pause(task_id)


@router.post("/tasks/{task_id}/resume")
def resume_task(task_id: str, request: Request) -> dict[str, Any]:
    return request.app.state.task_executor.resume(task_id)


@router.post("/tasks/{task_id}/stop")
def stop_task(task_id: str, request: Request) -> dict[str, Any]:
    return request.app.state.task_executor.stop(task_id)


@router.post("/tasks/{task_id}/kill")
def kill_task(task_id: str, request: Request) -> dict[str, Any]:
    return request.app.state.task_executor.kill(task_id)


__all__ = ["router"]
