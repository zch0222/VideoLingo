"""Versioned global configuration and external capability probe routes (T2-1)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, Depends, Request

from .. import schemas
from ..auth import require_auth

router = APIRouter(prefix="/api/v1", dependencies=[Depends(require_auth)])


def _service(request: Request):
    return request.app.state.config_service


@router.get("/config", response_model=schemas.ConfigOut)
def get_config(request: Request) -> schemas.ConfigOut:
    return _service(request).get_config()


@router.put("/config", response_model=schemas.ConfigOut)
def put_config(
    payload: schemas.ConfigUpdateRequest, request: Request
) -> schemas.ConfigOut:
    return _service(request).update_config(payload)


@router.post("/config/subtitle-length/reset", response_model=schemas.ConfigOut)
def reset_subtitle_length(request: Request) -> schemas.ConfigOut:
    return _service(request).reset_subtitle_length()


@router.post("/config/llm/models")
def llm_models(
    request: Request,
    payload: schemas.LlmProbeRequest | None = Body(default=None),
) -> dict[str, Any]:
    return _service(request).probe_llm_models(payload)


@router.post("/config/llm/check")
def llm_check(
    request: Request,
    payload: schemas.LlmCheckRequest | None = Body(default=None),
) -> dict[str, Any]:
    return _service(request).probe_llm_check(payload)


@router.post("/config/mai/detect-region")
def mai_detect_region(
    request: Request,
    payload: schemas.MaiDetectRegionRequest | None = Body(default=None),
) -> dict[str, Any]:
    return _service(request).detect_mai_region(payload)


@router.post("/config/tts/share-key")
def tts_share_key(
    payload: schemas.TtsShareKeyRequest, request: Request
) -> dict[str, Any]:
    return _service(request).share_tts_key(payload)


@router.post("/config/fish-audio/parse-voice")
def fish_audio_parse_voice(
    payload: schemas.FishAudioParseVoiceRequest, request: Request
) -> dict[str, Any]:
    return _service(request).parse_fish_voice(payload)


__all__ = ["router"]
