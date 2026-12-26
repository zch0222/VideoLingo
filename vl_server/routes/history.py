"""History archive listing, file preview/download and deletion routes (T2-3)."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, Header, Query, Request, Response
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


@router.get("/history")
def get_history(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    return _service(request).list_history(limit=limit, offset=offset)


@router.get("/history/{archive_name}/files/{filename}")
def get_history_file(
    archive_name: str,
    filename: str,
    request: Request,
    disposition: Literal["inline", "attachment"] | None = Query(default=None),
    range_header: str | None = Header(default=None, alias="Range"),
) -> StreamingResponse:
    stream = _service(request).download_history_file(
        archive_name,
        filename,
        range_header=range_header,
        disposition=disposition,
    )
    return _stream_file(stream)


@router.delete("/history/{archive_name}")
def delete_history(archive_name: str, request: Request) -> Response:
    _service(request).delete_history(archive_name)
    return Response(status_code=204)


__all__ = ["router"]
