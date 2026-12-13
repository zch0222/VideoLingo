"""Admin-token verification, 401 rate limiting and the FastAPI auth dependency."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import math
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from typing import Any

from fastapi import Request

from .schemas import (
    ERROR_CODE_HTTP_STATUS,
    RETRYABLE_BY_DEFAULT,
    ErrorCode,
)


class VlApiError(Exception):
    """A protocol error that the application factory renders as ErrorResponse."""

    def __init__(
        self,
        code: ErrorCode | str,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool | None = None,
        extra: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.code = code if isinstance(code, ErrorCode) else ErrorCode(code)
        self.message = message
        self.status_code = (
            int(status_code)
            if status_code is not None
            else ERROR_CODE_HTTP_STATUS[self.code]
        )
        self.retryable = (
            self.code in RETRYABLE_BY_DEFAULT if retryable is None else bool(retryable)
        )
        self.extra = dict(extra or {})
        self.headers = dict(headers or {})
        super().__init__(message)


class TokenVerifier:
    """Constant-time verification over every configured token entry."""

    def __init__(self, tokens: Sequence[str]) -> None:
        self._tokens = tuple(tokens)
        self._plain: list[bytes] = []
        self._digests: list[bytes] = []
        self._raw_plain: list[str] = []
        for token in self._tokens:
            if token.lower().startswith("sha256:"):
                self._digests.append(token.split(":", 1)[1].lower().encode("ascii"))
            elif token:
                self._plain.append(token.encode("utf-8", errors="surrogatepass"))
                self._raw_plain.append(token)

    @property
    def auth_required(self) -> bool:
        return bool(self._tokens)

    def verify(self, candidate: str) -> bool:
        if not isinstance(candidate, str) or not candidate:
            return False
        try:
            raw_bytes = candidate.encode("utf-8", errors="surrogatepass")
        except UnicodeEncodeError:
            return False
        matched = False
        for expected in self._plain:
            matched |= hmac.compare_digest(raw_bytes, expected)
        digest_bytes = hashlib.sha256(raw_bytes).hexdigest().encode("ascii")
        for expected_digest in self._digests:
            matched |= hmac.compare_digest(digest_bytes, expected_digest)
        return matched

    def raw_secrets(self) -> tuple[str, ...]:
        return tuple(self._raw_plain)


class AuthRateLimiter:
    """Thread-safe sliding-window 401 limiter with bounded in-memory state."""

    def __init__(
        self,
        max_failures: int = 10,
        window_s: float = 60.0,
        ban_s: float = 300.0,
        trusted_proxies: Sequence[str] = (),
        clock: Callable[[], float] = time.monotonic,
        max_buckets: int = 10_000,
    ) -> None:
        self.max_failures = max(1, int(max_failures))
        self.window_s = max(0.1, float(window_s))
        self.ban_s = max(0.1, float(ban_s))
        self.clock = clock or time.monotonic
        self.max_buckets = max(1, int(max_buckets))
        self._trusted = tuple(
            ipaddress.ip_network(item, strict=False) for item in trusted_proxies
        )
        self._failures: dict[str, deque[float]] = {}
        self._bans: dict[str, float] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _normalize_bucket_ip(ip_text: str) -> str:
        try:
            address = ipaddress.ip_address(str(ip_text).split("%", 1)[0])
        except ValueError:
            return str(ip_text)
        if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
            address = address.ipv4_mapped
        if isinstance(address, ipaddress.IPv6Address):
            return str(ipaddress.IPv6Network(f"{address}/64", strict=False))
        return str(address)

    def _trusted_ip(self, value: str) -> bool:
        try:
            address = ipaddress.ip_address(value.split("%", 1)[0])
        except ValueError:
            return False
        return any(address in network for network in self._trusted)

    def extract_client_ip(self, request: Request) -> str:
        peer = request.client.host if request.client else "unknown"
        normalized_peer = self._normalize_bucket_ip(peer)
        if not self._trusted or not self._trusted_ip(peer):
            return normalized_peer
        raw_xff = ", ".join(request.headers.getlist("x-forwarded-for"))
        if not raw_xff:
            return normalized_peer
        for part in reversed(raw_xff.split(",")):
            part = part.strip()
            if not part:
                return normalized_peer
            try:
                address = ipaddress.ip_address(part.split("%", 1)[0])
            except ValueError:
                return normalized_peer
            if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
                address = address.ipv4_mapped
            if not any(address in network for network in self._trusted):
                return self._normalize_bucket_ip(str(address))
        return normalized_peer

    def check_ban(self, ip: str) -> int | None:
        ip = self._normalize_bucket_ip(ip)
        now = self.clock()
        with self._lock:
            expiry = self._bans.get(ip)
            if expiry is None:
                return None
            if now >= expiry:
                self._bans.pop(ip, None)
                return None
            return max(1, int(math.ceil(expiry - now)))

    def record_failure(self, ip: str) -> int | None:
        ip = self._normalize_bucket_ip(ip)
        now = self.clock()
        with self._lock:
            expiry = self._bans.get(ip)
            if expiry is not None and now < expiry:
                return max(1, int(math.ceil(expiry - now)))
            bucket = self._failures.setdefault(ip, deque())
            while bucket and now - bucket[0] > self.window_s:
                bucket.popleft()
            bucket.append(now)
            if len(bucket) >= self.max_failures:
                self._failures.pop(ip, None)
                self._bans.pop(ip, None)
                self._bans[ip] = now + self.ban_s
                self._trim_locked(now)
                return max(1, int(math.ceil(self.ban_s)))
            self._trim_locked(now)
            return None

    def record_success(self, ip: str) -> None:
        ip = self._normalize_bucket_ip(ip)
        with self._lock:
            self._failures.pop(ip, None)

    def _trim_locked(self, now: float) -> None:
        for key, expiry in list(self._bans.items()):
            if expiry <= now:
                self._bans.pop(key, None)
        for key, bucket in list(self._failures.items()):
            while bucket and now - bucket[0] > self.window_s:
                bucket.popleft()
            if not bucket:
                self._failures.pop(key, None)
        if len(self._bans) > self.max_buckets:
            excess = len(self._bans) - self.max_buckets
            for key, _expiry in sorted(self._bans.items(), key=lambda item: item[1])[:excess]:
                self._bans.pop(key, None)
        if len(self._failures) > self.max_buckets:
            excess = len(self._failures) - self.max_buckets
            keys = sorted(
                self._failures.items(), key=lambda item: (len(item[1]), item[1][-1])
            )[:excess]
            for key, _bucket in keys:
                self._failures.pop(key, None)

def _repair_header_text(value: str) -> str:
    """Recover UTF-8 token text from Starlette's latin-1 header decoding."""
    try:
        raw = value.encode("latin-1")
    except UnicodeEncodeError:
        return value
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return value


def extract_request_token(request: Request) -> tuple[str | None, bool]:
    """Return (token, header_present); query parameters are never considered."""
    authorization = request.headers.get("authorization")
    if authorization is not None:
        parts = authorization.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return _repair_header_text(parts[1].strip()), True
        return None, True
    compatibility = request.headers.get("x-api-token")
    if compatibility and compatibility.strip():
        return _repair_header_text(compatibility.strip()), True
    return None, False


def require_auth(request: Request) -> None:
    settings = request.app.state.settings
    verifier: TokenVerifier = request.app.state.token_verifier
    limiter: AuthRateLimiter = request.app.state.rate_limiter
    client_ip = limiter.extract_client_ip(request)

    retry_after = limiter.check_ban(client_ip)
    if retry_after is not None:
        raise VlApiError(
            ErrorCode.AUTH_RATE_LIMITED,
            "鉴权失败次数过多，请稍后重试",
            status_code=429,
            retryable=True,
            headers={"Retry-After": str(retry_after)},
        )

    if not verifier.auth_required:
        return

    token, _header_present = extract_request_token(request)
    if token is None:
        retry_after = limiter.record_failure(client_ip)
        if retry_after is not None:
            raise VlApiError(
                ErrorCode.AUTH_RATE_LIMITED,
                "鉴权失败次数过多，请稍后重试",
                status_code=429,
                retryable=True,
                headers={"Retry-After": str(retry_after)},
            )
        raise VlApiError(ErrorCode.AUTH_TOKEN_REQUIRED, "缺少管理员 Token")
    if not verifier.verify(token):
        retry_after = limiter.record_failure(client_ip)
        if retry_after is not None:
            raise VlApiError(
                ErrorCode.AUTH_RATE_LIMITED,
                "鉴权失败次数过多，请稍后重试",
                status_code=429,
                retryable=True,
                headers={"Retry-After": str(retry_after)},
            )
        raise VlApiError(ErrorCode.AUTH_INVALID_TOKEN, "管理员 Token 无效")
    limiter.record_success(client_ip)
