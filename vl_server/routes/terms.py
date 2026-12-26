"""Global custom terminology routes (T2-1/T2-2)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from .. import schemas
from ..auth import require_auth

router = APIRouter(prefix="/api/v1", dependencies=[Depends(require_auth)])


def _service(request: Request):
    return request.app.state.terms_service


@router.get("/custom-terms", response_model=list[schemas.TermIn])
def get_custom_terms(request: Request) -> list[schemas.TermIn]:
    return _service(request).get_terms()


@router.put("/custom-terms", response_model=list[schemas.TermIn])
def put_custom_terms(
    payload: list[schemas.TermIn], request: Request
) -> list[schemas.TermIn]:
    return _service(request).put_terms(payload)


__all__ = ["router"]
