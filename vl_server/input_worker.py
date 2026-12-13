"""Short-lived URL input worker (T1-3).

The HTTP server must never import ``core.*``; this module runs in its own
process with ``cwd=<task_dir>`` and performs exactly one yt-dlp download.  The
upstream ``update_ytdlp()`` side effect (``pip install --upgrade yt-dlp``) is
neutralised at runtime without touching any upstream file.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urljoin
from urllib.request import (
    HTTPRedirectHandler,
    ProxyHandler,
    Request,
    build_opener,
)

_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})


def _validate_target(url: str, *, allow_private_urls: bool, resolver=None) -> str:
    from vl_server.settings import validate_url_target

    return validate_url_target(
        url, allow_private_urls=allow_private_urls, resolver=resolver
    )


def _no_redirect_handler() -> HTTPRedirectHandler:
    class _NoRedirect(HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
            return None

    return _NoRedirect()


def _preflight_redirects(
    url: str,
    *,
    allow_private_urls: bool,
    max_redirects: int = 5,
    proxy: str | None = None,
    resolver=None,
    opener=None,
) -> str:
    """Validate the entry URL and every 3xx hop before the real download.

    The entry URL is always checked; a redirect to a private, loopback or
    metadata address is rejected here, before any request reaches it.
    """
    current = url
    for _ in range(max_redirects + 1):
        _validate_target(
            current, allow_private_urls=allow_private_urls, resolver=resolver
        )
        if opener is None:
            handlers = [ProxyHandler({"http": proxy, "https": proxy} if proxy else {})]
            handlers.append(_no_redirect_handler())
            open_request = build_opener(*handlers).open
        else:
            open_request = opener
        request = Request(
            current,
            method="HEAD",
            headers={"User-Agent": "VideoLingo-vl-server/0.1"},
        )
        try:
            response = open_request(request)
            close = getattr(response, "close", None)
            if callable(close):
                close()
            return current
        except HTTPError as exc:
            if exc.code not in _REDIRECT_STATUSES:
                return current
            location = exc.headers.get("Location") if exc.headers else None
            if not location:
                return current
            current = urljoin(current, location)
            continue
        except Exception:
            # A network/TLS failure is yt-dlp's to report; only a redirect that
            # resolves to a forbidden target is a security decision here.
            return current
    from vl_server.auth import VlApiError
    from vl_server.schemas import ErrorCode

    raise VlApiError(ErrorCode.PRIVATE_URL_DISABLED, "重定向次数超过上限")


def _guard_requests_handler(handler, *, allow_private_urls: bool) -> None:
    """Wrap one ``RequestsRH`` instance so every redirect hop is validated."""
    if getattr(handler, "_ssrf_guarded", False):
        return
    original_create = handler._create_instance

    def _create_instance(*args, **kwargs):
        session = original_create(*args, **kwargs)
        try:
            session.max_redirects = 5
        except Exception:
            pass
        original_send = session.send

        def _guarded_send(prepared_request, **send_kwargs):
            url = getattr(prepared_request, "url", None)
            if url:
                _validate_target(
                    str(url), allow_private_urls=allow_private_urls
                )
            return original_send(prepared_request, **send_kwargs)

        session.send = _guarded_send
        return session

    handler._create_instance = _create_instance
    handler._ssrf_guarded = True


def _guard_urllib_handler(handler, *, allow_private_urls: bool) -> None:
    """Wrap one ``UrllibRH`` instance's redirect handler and send path."""
    if getattr(handler, "_ssrf_guarded", False):
        return
    original_create = handler._create_instance

    def _create_instance(*args, **kwargs):
        opener = original_create(*args, **kwargs)
        for opener_handler in opener.handlers:
            redirect_request = getattr(opener_handler, "redirect_request", None)
            if not callable(redirect_request):
                continue

            def _guarded_redirect(
                req,
                fp,
                code,
                msg,
                headers,
                newurl,
                _original=redirect_request,
            ):
                base = getattr(req, "full_url", None) or getattr(req, "url", "") or ""
                target = urljoin(str(base), str(newurl))
                _validate_target(target, allow_private_urls=allow_private_urls)
                return _original(req, fp, code, msg, headers, newurl)

            opener_handler.redirect_request = _guarded_redirect
        return opener

    handler._create_instance = _create_instance
    original_send = handler._send

    def _guarded_send(request):
        url = getattr(request, "url", None)
        if url:
            _validate_target(str(url), allow_private_urls=allow_private_urls)
        return original_send(request)

    handler._send = _guarded_send
    handler._ssrf_guarded = True


def _guard_transport_handler(handler, *, allow_private_urls: bool) -> None:
    try:
        from yt_dlp.networking._requests import RequestsRH
    except ImportError:  # pragma: no cover - requests transport absent
        RequestsRH = None  # type: ignore[assignment]
    try:
        from yt_dlp.networking._urllib import UrllibRH
    except ImportError:  # pragma: no cover - urllib transport absent
        UrllibRH = None  # type: ignore[assignment]
    if RequestsRH is not None and isinstance(handler, RequestsRH):
        _guard_requests_handler(handler, allow_private_urls=allow_private_urls)
    elif UrllibRH is not None and isinstance(handler, UrllibRH):
        _guard_urllib_handler(handler, allow_private_urls=allow_private_urls)


def _guard_director_handlers(director, *, allow_private_urls: bool) -> None:
    """Apply the per-hop SSRF guard to every transport in one director."""
    for handler in director.handlers.values():
        _guard_transport_handler(handler, allow_private_urls=allow_private_urls)


def _build_guarded_ytdlp(spec: dict):
    from yt_dlp import YoutubeDL as _YoutubeDL

    allow_private_urls = bool(spec.get("allow_private_urls", False))
    guard_outbound = not allow_private_urls and not bool(
        spec.get("url_egress_enforced", False)
    )

    class _GuardedYoutubeDL(_YoutubeDL):  # type: ignore[misc, valid-type]
        """Force the spec's proxy/cookies and validate every outbound URL."""

        def __init__(self, params=None, *args, **kwargs):
            params = dict(params or {})
            proxy = spec.get("proxy")
            if proxy:
                params["proxy"] = proxy
            else:
                params.pop("proxy", None)
            cookies_path = spec.get("cookies_path")
            if cookies_path:
                params["cookiefile"] = cookies_path
            else:
                params.pop("cookiefile", None)
            params["allowed_protocols"] = ["http", "https"]
            params["max_redirects"] = 5
            max_filesize = int(spec.get("max_filesize") or 0)
            if max_filesize > 0:
                params["max_filesize"] = max_filesize
            super().__init__(params, *args, **kwargs)

        def build_request_director(self, handlers, preferences=None):
            director = super().build_request_director(handlers, preferences)
            if guard_outbound:
                _guard_director_handlers(
                    director, allow_private_urls=allow_private_urls
                )
            return director

        def urlopen(self, req, *args, **kwargs):
            if guard_outbound:
                url = getattr(req, "full_url", None)
                if url is None:
                    url = getattr(req, "url", None)
                if url is None and isinstance(req, str):
                    url = req
                if url:
                    _validate_target(url, allow_private_urls=allow_private_urls)
            try:
                return super().urlopen(req, *args, **kwargs)
            except Exception as exc:
                # yt-dlp's RequestDirector wraps transport exceptions in
                # NoSupportingHandlers; surface our security decision directly.
                from yt_dlp.networking.exceptions import NoSupportingHandlers

                from vl_server.auth import VlApiError

                if isinstance(exc, NoSupportingHandlers):
                    for unexpected in getattr(exc, "unexpected_errors", []):
                        if isinstance(unexpected, VlApiError):
                            raise unexpected from None
                raise

    return _GuardedYoutubeDL


def _install_ytdlp_shim(spec: dict) -> None:
    import core._1_ytdlp as upstream  # type: ignore[import-not-found]

    guarded = _build_guarded_ytdlp(spec)

    def _no_upgrade():
        return guarded

    upstream.update_ytdlp = _no_upgrade


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("usage: python -m vl_server.input_worker <spec.json>", file=sys.stderr)
        return 2
    spec_path = Path(args[0])
    payload = json.loads(spec_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        print("spec 顶层必须是对象", file=sys.stderr)
        return 2
    task_dir = Path(str(payload["task_dir"])).resolve()
    os.chdir(task_dir)
    os.environ.pop("VL_API_TOKEN", None)
    for key in list(os.environ):
        if key.startswith("VL_SERVER_"):
            os.environ.pop(key, None)
    try:
        result_path = Path(str(payload["result"]))
        spec = dict(payload)
        spec["allow_private_urls"] = bool(payload.get("allow_private_urls", False))
        spec["url_egress_enforced"] = bool(payload.get("url_egress_enforced", False))
        spec["proxy"] = payload.get("proxy") or None
        cookies_path = payload.get("cookies_path")
        if isinstance(cookies_path, str) and cookies_path:
            resolved = (task_dir / cookies_path).resolve()
            if not resolved.is_relative_to(task_dir) or not resolved.is_file():
                raise ValueError("cookies 文件缺失或逃逸任务目录")
            spec["cookies_path"] = str(resolved)
        else:
            spec["cookies_path"] = None
        _install_ytdlp_shim(spec)
        from vl_server import compat

        if not spec["allow_private_urls"] and not spec["url_egress_enforced"]:
            _preflight_redirects(
                str(payload["url"]),
                allow_private_urls=False,
                proxy=spec["proxy"],
            )
        output_dir = str(spec.get("output_dir") or "output")
        compat.download_video_ytdlp(
            str(payload["url"]), output_dir, str(payload.get("resolution") or "1080")
        )
        media_path, media_type = compat.find_media_file(output_dir)
        resolved_media = Path(str(media_path)).resolve()
        try:
            relative_media = resolved_media.relative_to(task_dir).as_posix()
        except ValueError:
            relative_media = str(resolved_media)
        result = {
            "path": relative_media,
            "type": str(media_type),
            "title": resolved_media.stem,
        }
        result_path.write_text(
            json.dumps(result, ensure_ascii=False), encoding="utf-8"
        )
        return 0
    except BaseException as exc:  # noqa: BLE001 - reported to the parent
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover - subprocess entry
    raise SystemExit(main())
