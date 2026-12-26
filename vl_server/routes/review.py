"""Online terminology and translation review routes (T2-2)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query, Request

from .. import schemas
from ..auth import require_auth

router = APIRouter(prefix="/api/v1", dependencies=[Depends(require_auth)])


def _service(request: Request):
    return request.app.state.review_service


@router.get("/tasks/{task_id}/review/terminology")
def get_terminology_review(task_id: str, request: Request) -> dict[str, Any]:
    return _service(request).get_terminology(task_id)


@router.put("/tasks/{task_id}/review/terminology")
def put_terminology_review(
    task_id: str,
    payload: schemas.ReviewTerminologyPutRequest,
    request: Request,
) -> dict[str, Any]:
    return _service(request).put_terminology(task_id, payload)


@router.get("/tasks/{task_id}/review/translation")
def get_translation_review(
    task_id: str,
    request: Request,
    limit: int = Query(default=50, ge=0),
    offset: int = Query(default=0, ge=0),
    q: str | None = Query(default=None),
) -> dict[str, Any]:
    return _service(request).get_translation(
        task_id, limit=limit, offset=offset, q=q
    )


@router.put("/tasks/{task_id}/review/translation")
def put_translation_review(
    task_id: str,
    payload: schemas.ReviewTranslationPutRequest,
    request: Request,
) -> dict[str, Any]:
    return _service(request).put_translation(task_id, payload)


__all__ = ["router"]
