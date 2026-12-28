"""Fork-local OpenCode Go request headers (pure stdlib, no side effects).

Kept as a standalone root module (like ``runtime_libraries.py``) so future
upstream merges of ``core/utils/ask_gpt.py`` and ``vl_server/config_service.py``
do not conflict on helper logic; existing files only need a one-line hook.

OpenCode Go chat endpoints (https://opencode.ai/docs/console/go/) require:
- an app-specific ``User-Agent`` instead of generic HTTP library UAs, because
  Cloudflare blocks ``Python-urllib/...`` with error code 1010 (HTTP 403);
- a stable ``x-opencode-session`` header per conversation for routing and
  prompt caching, otherwise the API returns 400 ``MissingSessionID``.

Non-OpenCode providers receive no extra headers and keep identical call kwargs.
"""

from __future__ import annotations

import os
import threading
import uuid
from urllib.parse import urlparse

OPENCODE_USER_AGENT = "videolingo/3.2.0"
SESSION_HEADER = "x-opencode-session"
SESSION_ENV = "OPENCODE_SESSION_ID"

_SESSION_LOCK = threading.Lock()
_session_id: str | None = None


def is_opencode_url(base_url: str | None) -> bool:
    raw = str(base_url or "").strip()
    if not raw:
        return False
    if "://" not in raw:
        raw = "//" + raw
    try:
        host = (urlparse(raw).hostname or "").lower().rstrip(".")
    except ValueError:
        return False
    return host == "opencode.ai" or host.endswith(".opencode.ai")


def opencode_session_id() -> str:
    global _session_id
    override = os.environ.get(SESSION_ENV, "").strip()
    if override:
        return override
    with _SESSION_LOCK:
        if _session_id is None:
            _session_id = str(uuid.uuid4())
        return _session_id


def reset_opencode_session_id() -> None:
    global _session_id
    with _SESSION_LOCK:
        _session_id = None


def opencode_chat_headers(base_url: str | None) -> dict[str, str]:
    if not is_opencode_url(base_url):
        return {}
    return {
        "User-Agent": OPENCODE_USER_AGENT,
        SESSION_HEADER: opencode_session_id(),
    }


def chat_client_kwargs(base_url: str | None) -> dict:
    headers = opencode_chat_headers(base_url)
    return {"default_headers": headers} if headers else {}
