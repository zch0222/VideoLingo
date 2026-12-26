"""Task artifact, download, ZIP, truncated-lines, dubbing and archive routes (T2-3)."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, Header, Query, Request
from fastapi.responses import StreamingResponse

from ..artifact_service import FileStream
from ..auth import require_auth

router = APIRouter(prefix="/api/v1", dependencies=[Depends(require_auth)])


def _service(request: Request):
    return request.app.state.artifact_service


def _stream_file(stream: FileStream) -> StreamingResponse:
    def iterate():
        try:
            stream.handle.seek(stream.start)
            remaining = stream.length
            while remaining > 0:
                chunk = stream.handle.read(min(64 * 1024, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                yield chunk
        finally:
            try:
                stream.handle.close()
            except Exception:
                pass

    return StreamingResponse(
        iterate(),
        status_code=stream.status_code,
        headers=stream.headers,
        media_type=None,
    )


@router.get("/tasks/{task_id}/artifacts")
def get_artifacts(task_id: str, request: Request) -> dict[str, Any]:
    return _service(request).get_artifacts(task_id)


@router.get("/tasks/{task_id}/files/{filename}")
def get_task_file(
    task_id: str,
    filename: str,
    request: Request,
    disposition: Literal["inline", "attachment"] | None = Query(default=None),
    range_header: str | None = Header(default=None, alias="Range"),
) -> StreamingResponse:
    stream = _service(request).download_task_file(
        task_id,
        filename,
        range_header=range_header,
        disposition=disposition,
    )
    return _stream_file(stream)


@router.get("/tasks/{task_id}/subtitles.zip")
def get_subtitles_zip(task_id: str, request: Request) -> StreamingResponse:
    headers, handle = _service(request).subtitles_zip(task_id)

    def iterate():
        try:
            while True:
                chunk = handle.read(64 * 1024)
                if not chunk:
                    break
                yield chunk
        finally:
            try:
                handle.close()
            except Exception:
                pass

    return StreamingResponse(
        iterate(), status_code=200, headers=headers, media_type=None
    )


@router.get("/tasks/{task_id}/dubbing/truncated")
def get_dubbing_truncated(task_id: str, request: Request) -> list[dict[str, Any]]:
    return _service(request).dubbing_truncated(task_id)


@router.delete("/tasks/{task_id}/dubbing")
def delete_dubbing(task_id: str, request: Request) -> dict[str, Any]:
    return _service(request).delete_dubbing(task_id)


@router.post("/tasks/{task_id}/archive")
def archive_task(task_id: str, request: Request):
    payload, status_code = _service(request).archive_task(task_id)
    from fastapi.responses import JSONResponse

    return JSONResponse(content=payload, status_code=status_code)


__all__ = ["router"]
