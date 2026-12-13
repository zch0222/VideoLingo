"""Chunked upload and URL/local input routes (T1-3)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Header, Request, Response

from .. import schemas
from ..auth import VlApiError, require_auth
from ..upload_service import MAX_CHUNK_BYTES, UploadService

router = APIRouter(prefix="/api/v1", dependencies=[Depends(require_auth)])


def _uploads(request: Request) -> UploadService:
    return request.app.state.upload_service


async def _read_chunk_body(request: Request) -> bytes:
    """Read at most one chunk; never buffer an unbounded request body."""
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            if int(declared) > MAX_CHUNK_BYTES:
                raise VlApiError(
                    schemas.ErrorCode.QUOTA_EXCEEDED,
                    "分片超过允许的最大长度",
                    extra={"max_chunk_bytes": MAX_CHUNK_BYTES},
                )
        except ValueError:
            pass
    body = bytearray()
    async for piece in request.stream():
        body.extend(piece)
        if len(body) > MAX_CHUNK_BYTES:
            raise VlApiError(
                schemas.ErrorCode.QUOTA_EXCEEDED,
                "分片超过允许的最大长度",
                extra={"max_chunk_bytes": MAX_CHUNK_BYTES},
            )
    return bytes(body)


@router.post(
    "/tasks/{task_id}/upload/init",
    status_code=201,
    response_model=schemas.UploadInitResponse,
)
def init_upload(
    task_id: str,
    payload: schemas.UploadInitRequest,
    request: Request,
    response: Response,
) -> schemas.UploadInitResponse:
    result, replay = _uploads(request).init(task_id, payload)
    response.status_code = 200 if replay else 201
    return result


@router.get(
    "/tasks/{task_id}/upload/{upload_id}",
    response_model=schemas.UploadInitResponse,
)
def get_upload(
    task_id: str, upload_id: str, request: Request
) -> schemas.UploadInitResponse:
    return _uploads(request).get(task_id, upload_id)


@router.put(
    "/tasks/{task_id}/upload/{upload_id}",
    response_model=schemas.UploadChunkResponse,
)
async def put_upload_chunk(
    task_id: str,
    upload_id: str,
    request: Request,
    x_offset: int = Header(alias="X-Offset", ge=0),
    x_chunk_sha256: str = Header(alias="X-Chunk-SHA256", min_length=64, max_length=64),
) -> schemas.UploadChunkResponse:
    data = await _read_chunk_body(request)
    return _uploads(request).put_chunk(
        task_id,
        upload_id,
        offset=int(x_offset),
        chunk_sha256=x_chunk_sha256,
        data=data,
    )


@router.post(
    "/tasks/{task_id}/upload/{upload_id}/complete",
    response_model=schemas.UploadInitResponse,
)
def complete_upload(
    task_id: str, upload_id: str, request: Request
) -> schemas.UploadInitResponse:
    return _uploads(request).complete(task_id, upload_id)


@router.post("/tasks/{task_id}/input/url", status_code=202)
def input_url(
    task_id: str,
    payload: schemas.UrlInputRequest,
    request: Request,
    response: Response,
) -> dict[str, Any]:
    result, replay = _uploads(request).start_url(task_id, payload)
    response.status_code = 200 if replay else 202
    return result


@router.post("/tasks/{task_id}/input/local")
def input_local(
    task_id: str, payload: schemas.LocalInputRequest, request: Request
) -> dict[str, Any]:
    return _uploads(request).local_input(task_id, payload)


@router.delete("/tasks/{task_id}/input")
def delete_input(task_id: str, request: Request) -> dict[str, Any]:
    return _uploads(request).delete_input(task_id)


__all__ = ["router"]
