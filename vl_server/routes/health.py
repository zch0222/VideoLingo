"""Health, capability and status routes for the standalone VL API."""

from __future__ import annotations

import importlib.util
import os
import shutil
import sys
from pathlib import Path

from fastapi import APIRouter, Depends, Request

from .. import API_VERSION, SERVICE_NAME
from ..auth import require_auth
from ..schemas import (
    ActiveTaskOut,
    CapabilitiesOut,
    DeviceSlotOut,
    HealthOut,
    RecognitionLanguageOut,
    StatusOut,
    TtsProviderOut,
)
from ..settings import ServerSettings

RECOGNITION_LANGUAGES = (
    ("auto", "Auto"),
    ("en", "🇺🇸 English"), ("zh", "🇨🇳 简体中文"), ("es", "🇪🇸 Español"),
    ("ru", "🇷🇺 Русский"), ("fr", "🇫🇷 Français"), ("de", "🇩🇪 Deutsch"),
    ("it", "🇮🇹 Italiano"), ("ja", "🇯🇵 日本語"), ("yue", "🇭🇰 粵語"),
    ("ko", "🇰🇷 한국어"), ("pt", "🇵🇹 Português"), ("ar", "🇸🇦 العربية"),
    ("id", "🇮🇩 Bahasa Indonesia"), ("th", "🇹🇭 ไทย"), ("vi", "🇻🇳 Tiếng Việt"),
    ("tr", "🇹🇷 Türkçe"), ("hi", "🇮🇳 हिन्दी"), ("ms", "🇲🇾 Bahasa Melayu"),
    ("nl", "🇳🇱 Nederlands"), ("sv", "🇸🇪 Svenska"), ("da", "🇩🇰 Dansk"),
    ("fi", "🇫🇮 Suomi"), ("pl", "🇵🇱 Polski"), ("cs", "🇨🇿 Čeština"),
    ("fil", "🇵🇭 Filipino"), ("fa", "🇮🇷 فارسی"), ("el", "🇬🇷 Ελληνικά"),
    ("ro", "🇷🇴 Română"), ("hu", "🇭🇺 Magyar"), ("mk", "🇲🇰 Македонски"),
)

TTS_PROVIDERS = {
    "OpenLux": (("openai_tts",), ("openai_tts.api_key",)),
    "302.ai": (("f5tts",), ("f5tts.302_api",)),
    "SiliconFlow": (("sf_fish_tts", "sf_cosyvoice2"), ("sf_fish_tts.api_key", "sf_cosyvoice2.api_key")),
    "Fish Audio": (("fish_audio",), ("fish_audio.api_key",)),
    "Microsoft Edge": (("edge_tts",), ()),
    "Local service": (("gpt_sovits",), ()),
    "Custom provider": (("custom_tts",), ()),
}

router = APIRouter(prefix="/api/v1")


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def build_capabilities(settings: ServerSettings, *, active_workers: int = 0) -> CapabilitiesOut:
    features = {
        "demucs_available": _module_available("demucs"),
        "whisperx_available": _module_available("whisperx"),
        "qwen_asr_available": _module_available("qwen_asr"),
        "nvenc_available": False,
        "pty_available": os.name != "nt",
        "ffprobe_available": shutil.which("ffprobe") is not None,
        "audio_dubbing": False,
        "subtitle_only_dubbing": False,
    }
    return CapabilitiesOut(
        api_version=API_VERSION,
        instance_id=settings.instance_id,
        server_boot_id=settings.server_boot_id,
        videolingo_version="3.2.0",
        platform=sys.platform,
        max_concurrent_workers=settings.max_concurrent_workers,
        active_workers=max(0, int(active_workers)),
        allow_server_local_paths=settings.allow_server_local_paths,
        allow_private_urls=settings.allow_private_urls,
        public_mode=settings.public_mode,
        url_download_enabled=settings.url_download_enabled,
        url_transfer_modes=["video"],
        url_egress_enforced=settings.url_egress_enforced,
        max_upload_bytes=settings.max_upload_bytes,
        upload_idle_timeout_s=settings.upload_idle_timeout_s,
        features=features,
        device_slots=[],
        allowed_video_formats=["mp4", "mov", "avi", "mkv", "flv", "wmv", "webm"],
        allowed_audio_formats=["wav", "mp3", "flac", "m4a", "ogg", "opus", "aac"],
        recognition_languages=[
            RecognitionLanguageOut(code=code, label=label)
            for code, label in RECOGNITION_LANGUAGES
        ],
        burn_modes=["bilingual", "translation", "source"],
        tts_providers={
            name: TtsProviderOut(
                methods=list(methods), shared_key_paths=list(shared_key_paths)
            )
            for name, (methods, shared_key_paths) in TTS_PROVIDERS.items()
        },
    )


def _disk_free_bytes(path: Path) -> int:
    candidate = Path(path)
    while not candidate.exists() and candidate != candidate.parent:
        candidate = candidate.parent
    try:
        return max(0, int(shutil.disk_usage(candidate).free))
    except OSError:
        return 0


def build_status(
    settings: ServerSettings,
    *,
    active_workers: int = 0,
    active_tasks: list[ActiveTaskOut] | tuple[ActiveTaskOut, ...] = (),
    queue_paused: bool = False,
) -> StatusOut:
    return StatusOut(
        instance_id=settings.instance_id,
        server_boot_id=settings.server_boot_id,
        active_workers=max(0, int(active_workers)),
        max_concurrent_workers=settings.max_concurrent_workers,
        active_tasks=list(active_tasks),
        disk_free_bytes=_disk_free_bytes(settings.data_dir),
        queue_paused=bool(queue_paused),
    )


@router.get("/health", response_model=HealthOut)
def health(request: Request) -> HealthOut:
    return HealthOut(
        status="ok",
        service=SERVICE_NAME,
        api_version=API_VERSION,
        auth_required=bool(request.app.state.token_verifier.auth_required),
    )


@router.get("/capabilities", response_model=CapabilitiesOut, dependencies=[Depends(require_auth)])
def capabilities(request: Request) -> CapabilitiesOut:
    executor = getattr(request.app.state, "task_executor", None)
    return build_capabilities(
        request.app.state.settings,
        active_workers=executor.active_workers() if executor is not None else 0,
    )


@router.get("/status", response_model=StatusOut, dependencies=[Depends(require_auth)])
def status(request: Request) -> StatusOut:
    store = getattr(request.app.state, "task_store", None)
    executor = getattr(request.app.state, "task_executor", None)
    return build_status(
        request.app.state.settings,
        active_workers=executor.active_workers() if executor is not None else 0,
        active_tasks=store.active_tasks() if store is not None else (),
    )
