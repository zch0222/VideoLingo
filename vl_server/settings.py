"""Service settings, persisted node identity and security boundaries (T1-1).

This module is deliberately standard-library only: importing it must never
load FastAPI, Pydantic or an upstream ``core.*`` module.  The HTTP layer wraps
its :class:`VlApiError` failures into the frozen ``ErrorResponse`` shape.
"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import socket
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

DEFAULT_DATA_DIRNAME = ".vl_server_data"
SHA256_TOKEN_RE = re.compile(r"^[0-9a-fA-F]{64}$")
UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)

#: Independent text-input ceilings (S5): a 4 GiB subtitle must never be read
#: into the main process.
MAX_SUBTITLE_BYTES = 32 * 1024 * 1024
MAX_COOKIES_BYTES = 2 * 1024 * 1024
MAX_UPLOAD_SESSIONS_PER_TASK = 32
DEFAULT_MIN_DISK_FREE_BYTES = 256 * 1024 * 1024


@dataclass(frozen=True)
class EgressCheckResult:
    proxy_ok: bool
    direct_blocked: bool
    detail: str = ""


EgressVerifier = Callable[[str], EgressCheckResult]


@dataclass(frozen=True)
class ServerSettings:
    host: str = "127.0.0.1"
    port: int = 8000
    data_dir: Path = field(default_factory=lambda: Path(DEFAULT_DATA_DIRNAME))
    repo_root: Path = field(default_factory=Path)
    tokens: tuple[str, ...] = ()
    allow_insecure_no_auth: bool = False
    public_mode: bool = False
    allow_server_local_paths: bool = False
    allow_private_urls: bool = False
    url_download_requested: bool = True
    egress_proxy_url: str | None = None
    url_egress_enforced: bool = False
    url_download_enabled: bool = True
    trusted_proxies: tuple[str, ...] = ()
    max_concurrent_workers: int = 1
    max_upload_bytes: int = 4 * 1024**3
    max_subtitle_bytes: int = MAX_SUBTITLE_BYTES
    max_cookies_bytes: int = MAX_COOKIES_BYTES
    max_upload_sessions_per_task: int = MAX_UPLOAD_SESSIONS_PER_TASK
    min_disk_free_bytes: int = DEFAULT_MIN_DISK_FREE_BYTES
    upload_idle_timeout_s: int = 86400
    auth_rate_limit_max_failures: int = 10
    auth_rate_limit_window_s: float = 60.0
    auth_rate_limit_ban_s: float = 300.0
    sse_queue_maxsize: int = 256
    max_sse_connections_per_task: int = 16
    max_sse_connections_total: int = 128
    sse_keepalive_interval_s: float = 15.0
    instance_id: str = ""
    server_boot_id: str = ""

    def __post_init__(self) -> None:
        validate_settings(self)


def is_loopback_host(host: str) -> bool:
    """True only when every resolved address of the bind host is loopback."""
    host = (host or "").strip()
    if not host:
        return False
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.split("%", 1)[0]).is_loopback
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, None)
    except (OSError, UnicodeError):
        return False
    addresses: list[str] = []
    for info in infos:
        sockaddr = info[4] if len(info) > 4 else None
        if sockaddr:
            addresses.append(str(sockaddr[0]))
    if not addresses:
        return False
    for address in addresses:
        try:
            if not ipaddress.ip_address(address.split("%", 1)[0]).is_loopback:
                return False
        except ValueError:
            return False
    return True


def _split_entries(value: str | Sequence[str] | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    result: list[str] = []
    for item in value:
        if isinstance(item, str):
            result.extend(part.strip() for part in item.split(",") if part.strip())
    return result


def _env_int(environment: Mapping[str, str], key: str, default: int) -> int:
    raw = environment.get(key)
    if raw is None or not str(raw).strip():
        return default
    try:
        return int(str(raw).strip())
    except ValueError:
        raise ValueError(f"{key} 必须是整数") from None


def _env_float(environment: Mapping[str, str], key: str, default: float) -> float:
    raw = environment.get(key)
    if raw is None or not str(raw).strip():
        return default
    try:
        return float(str(raw).strip())
    except ValueError:
        raise ValueError(f"{key} 必须是数字") from None


def normalize_tokens(entries: str | Sequence[str] | None) -> tuple[str, ...]:
    """Validate ``sha256:<hex>`` entries, dedupe and preserve order."""
    result: list[str] = []
    seen: set[str] = set()
    for entry in _split_entries(entries):
        if entry.lower().startswith("sha256:"):
            digest = entry.split(":", 1)[1]
            if not SHA256_TOKEN_RE.fullmatch(digest):
                raise ValueError("sha256: Token 必须携带恰好 64 位十六进制摘要")
            normalized = "sha256:" + digest.lower()
        else:
            normalized = entry
        if normalized not in seen:
            seen.add(normalized)
            result.append(normalized)
    return tuple(result)


def _tokens_from_server_json(data: Any) -> list[str]:
    if not isinstance(data, dict):
        return []
    auth = data.get("auth")
    if not isinstance(auth, dict):
        return []
    raw = auth.get("tokens")
    if raw is None:
        return []
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        raise ValueError("server.json 的 auth.tokens 必须是字符串或数组")
    return [entry.strip() for entry in raw if isinstance(entry, str) and entry.strip()]


def enforce_private_permissions(path: Path, is_dir: bool = False) -> None:
    if os.name == "nt":
        return
    try:
        os.chmod(path, 0o700 if is_dir else 0o600)
    except OSError as exc:
        raise ValueError(f"无法设置私有权限 {path}: {type(exc).__name__}") from None


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    if path.is_symlink():
        raise ValueError("server.json 不允许为符号链接")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    enforce_private_permissions(path.parent, is_dir=True)
    temp = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(temp, flags, 0o600)
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
        enforce_private_permissions(path)
    except Exception:
        try:
            temp.unlink()
        except OSError:
            pass
        raise


def ensure_data_dir_and_identity(data_dir: Path) -> tuple[str, dict[str, Any]]:
    """Load or atomically create ``server.json``; corrupt identity is fatal."""
    data_dir = Path(data_dir)
    if data_dir.is_symlink():
        raise ValueError("data_dir 不允许为符号链接")
    data_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if data_dir.is_symlink():
        raise ValueError("data_dir 不允许为符号链接")
    enforce_private_permissions(data_dir, is_dir=True)
    path = data_dir / "server.json"
    if path.is_symlink():
        raise ValueError("server.json 不允许为符号链接")
    data: dict[str, Any] = {}
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"server.json 不可读或不是合法 JSON：{type(exc).__name__}") from None
        if not isinstance(raw, dict):
            raise ValueError("server.json 顶层必须是对象")
        data = raw
        instance_id = data.get("instance_id")
        if instance_id is not None and (
            not isinstance(instance_id, str) or not UUID_RE.fullmatch(instance_id)
        ):
            raise ValueError("server.json 的 instance_id 不是合法 UUID")
    instance_id = data.get("instance_id")
    if not isinstance(instance_id, str):
        instance_id = str(uuid.uuid4())
        data["instance_id"] = instance_id
        _atomic_write_json(path, data)
    else:
        if path.is_symlink():
            raise ValueError("server.json 不允许为符号链接")
        enforce_private_permissions(path)
    return instance_id, data


def _validated_proxy(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) > 0x7E for ch in value):
        raise ValueError("egress_proxy_url 含空白或控制字符")
    try:
        parsed = urlsplit(value)
    except ValueError:
        raise ValueError("egress_proxy_url 格式非法") from None
    if parsed.scheme.lower() not in {"http", "https", "socks5h"}:
        raise ValueError("egress_proxy_url 仅允许 http/https/socks5h（socks5 请改用 socks5h）")
    if not parsed.hostname or parsed.username is not None or parsed.password is not None:
        raise ValueError("egress_proxy_url 主机为空或含内联凭据")
    try:
        parsed.port
    except ValueError:
        raise ValueError("egress_proxy_url 端口非法") from None
    if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
        raise ValueError("egress_proxy_url 不允许 path/query/fragment")
    return value

def _normalize_trusted_proxies(values: str | Sequence[str] | None) -> tuple[str, ...]:
    result: list[str] = []
    for item in _split_entries(values):
        try:
            network = ipaddress.ip_network(item, strict=False)
        except ValueError:
            raise ValueError(f"trusted_proxies 含非法 IP/CIDR：{item!r}") from None
        normalized = str(network)
        if normalized not in result:
            result.append(normalized)
    return tuple(result)


def validate_settings(settings: ServerSettings) -> None:
    """Enforce the security invariants for direct construction and app entry."""
    non_loopback = not is_loopback_host(settings.host)
    if non_loopback and not settings.public_mode:
        raise ValueError("非回环 host 必须声明 public_mode=True")
    if settings.public_mode and not settings.tokens and not settings.allow_insecure_no_auth:
        raise ValueError("公网模式必须配置 Token，或显式 allow_insecure_no_auth=True")
    normalize_tokens(settings.tokens)
    _normalize_trusted_proxies(settings.trusted_proxies)
    # Only a *normalised* proxy counts: a blank or whitespace-only string must
    # never satisfy the public egress guard through truthiness alone.
    proxy = _validated_proxy(settings.egress_proxy_url)
    if settings.public_mode and settings.url_download_enabled:
        if not settings.url_egress_enforced or not proxy:
            raise ValueError("公网 URL 下载必须同时通过 egress_proxy_url 与 direct_blocked 验证")
    if int(settings.sse_queue_maxsize) < 1:
        raise ValueError("sse_queue_maxsize 必须 >= 1")
    if int(settings.max_sse_connections_per_task) < 1:
        raise ValueError("max_sse_connections_per_task 必须 >= 1")
    if int(settings.max_sse_connections_total) < 1:
        raise ValueError("max_sse_connections_total 必须 >= 1")
    if float(settings.sse_keepalive_interval_s) <= 0:
        raise ValueError("sse_keepalive_interval_s 必须 > 0")


def load_settings(
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    data_dir: Path | str | None = None,
    repo_root: Path | str | None = None,
    cli_tokens: str | Sequence[str] | None = None,
    env: Mapping[str, str] | None = None,
    allow_insecure_no_auth: bool = False,
    public_mode: bool | None = None,
    allow_server_local_paths: bool | None = None,
    allow_private_urls: bool = False,
    url_download_requested: bool | None = None,
    egress_proxy_url: str | None = None,
    egress_verifier: EgressVerifier | None = None,
    trusted_proxies: str | Sequence[str] | None = None,
    max_concurrent_workers: int = 1,
    max_upload_bytes: int = 4 * 1024**3,
    max_subtitle_bytes: int = MAX_SUBTITLE_BYTES,
    max_cookies_bytes: int = MAX_COOKIES_BYTES,
    max_upload_sessions_per_task: int = MAX_UPLOAD_SESSIONS_PER_TASK,
    min_disk_free_bytes: int = DEFAULT_MIN_DISK_FREE_BYTES,
    upload_idle_timeout_s: int = 86400,
    auth_rate_limit_max_failures: int = 10,
    auth_rate_limit_window_s: float = 60.0,
    auth_rate_limit_ban_s: float = 300.0,
    sse_queue_maxsize: int = 256,
    max_sse_connections_per_task: int = 16,
    max_sse_connections_total: int = 128,
    sse_keepalive_interval_s: float = 15.0,
) -> ServerSettings:
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[1]
    data_path = Path(data_dir) if data_dir is not None else root / DEFAULT_DATA_DIRNAME
    instance_id, server_data = ensure_data_dir_and_identity(data_path)

    environment = os.environ if env is None else env
    sse_queue_maxsize = _env_int(
        environment, "VL_SSE_QUEUE_MAXSIZE", sse_queue_maxsize
    )
    max_sse_connections_per_task = _env_int(
        environment, "VL_MAX_SSE_PER_TASK", max_sse_connections_per_task
    )
    max_sse_connections_total = _env_int(
        environment, "VL_MAX_SSE_TOTAL", max_sse_connections_total
    )
    cli = _split_entries(cli_tokens)
    if cli:
        tokens = normalize_tokens(cli)
    else:
        env_entries = _split_entries(environment.get("VL_API_TOKEN"))
        if env_entries:
            tokens = normalize_tokens(env_entries)
        else:
            tokens = normalize_tokens(_tokens_from_server_json(server_data))

    is_public = bool(public_mode) or not is_loopback_host(host)
    if not tokens and is_public and not allow_insecure_no_auth:
        raise ValueError(
            "安全护栏：非回环监听且未配置 API Token；请使用 --api-token/VL_API_TOKEN/server.json，"
            "或显式 --allow-insecure-no-auth。"
        )

    local_paths = (
        bool(allow_server_local_paths)
        if allow_server_local_paths is not None
        else (not is_public and not tokens)
    )
    requested = (not is_public) if url_download_requested is None else bool(url_download_requested)
    proxy = _validated_proxy(egress_proxy_url)
    verifier = egress_verifier or (lambda _url: EgressCheckResult(False, False, "no verifier"))
    egress_ok = False
    if proxy:
        try:
            result = verifier(proxy)
            egress_ok = bool(result.proxy_ok and result.direct_blocked)
        except Exception:
            egress_ok = False
    enabled = requested and (egress_ok if is_public else True)
    enforced = egress_ok

    return ServerSettings(
        host=host,
        port=int(port),
        data_dir=data_path,
        repo_root=root,
        tokens=tokens,
        allow_insecure_no_auth=allow_insecure_no_auth,
        public_mode=is_public,
        allow_server_local_paths=local_paths,
        allow_private_urls=allow_private_urls,
        url_download_requested=requested,
        egress_proxy_url=proxy,
        url_egress_enforced=enforced,
        url_download_enabled=enabled,
        trusted_proxies=_normalize_trusted_proxies(trusted_proxies),
        max_concurrent_workers=max(1, int(max_concurrent_workers)),
        max_upload_bytes=max(0, int(max_upload_bytes)),
        max_subtitle_bytes=max(0, int(max_subtitle_bytes)),
        max_cookies_bytes=max(0, int(max_cookies_bytes)),
        max_upload_sessions_per_task=max(1, int(max_upload_sessions_per_task)),
        min_disk_free_bytes=max(0, int(min_disk_free_bytes)),
        upload_idle_timeout_s=max(0, int(upload_idle_timeout_s)),
        auth_rate_limit_max_failures=max(1, int(auth_rate_limit_max_failures)),
        auth_rate_limit_window_s=max(0.1, float(auth_rate_limit_window_s)),
        auth_rate_limit_ban_s=max(0.1, float(auth_rate_limit_ban_s)),
        sse_queue_maxsize=max(1, int(sse_queue_maxsize)),
        max_sse_connections_per_task=max(1, int(max_sse_connections_per_task)),
        max_sse_connections_total=max(1, int(max_sse_connections_total)),
        sse_keepalive_interval_s=max(0.01, float(sse_keepalive_interval_s)),
        instance_id=instance_id,
        server_boot_id=str(uuid.uuid4()),
    )


def _is_stored_digest(value: str) -> bool:
    """True only for a stored ``sha256:<64 hex>`` entry (never a live secret).

    A live administrator token may legitimately start with ``sha256:``; only
    the exact digest form is a non-secret configuration entry.
    """
    if not value.lower().startswith("sha256:"):
        return False
    return SHA256_TOKEN_RE.fullmatch(value.split(":", 1)[1]) is not None


def redact_secrets(
    text: str, secrets: Sequence[str], *, skip_stored_digests: bool = False
) -> str:
    """Replace every live secret in ``text``.

    A live administrator token may legitimately have the exact
    ``sha256:<64 hex>`` shape, so a digest is only skipped when the caller
    explicitly says its ``secrets`` list comes from stored configuration
    (``skip_stored_digests=True``); secrets captured from the request are always
    redacted.
    """
    for secret in sorted(
        (
            s
            for s in secrets
            if s and (not skip_stored_digests or not _is_stored_digest(s))
        ),
        key=len,
        reverse=True,
    ):
        text = text.replace(secret, "[REDACTED]")
        encoded = quote(secret, safe="")
        if encoded != secret:
            text = text.replace(encoded, "[REDACTED]")
    return text


#: Third-party credentials inside ``config.yaml`` that must never reach a log,
#: an API response or a persisted error message (S4).
CONFIG_SECRET_PATHS: tuple[tuple[str, ...], ...] = (
    ("api", "key"),
    ("whisper", "elevenlabs_api_key"),
    ("whisper", "mai_api_key"),
    ("whisper", "mai_openrouter_api_key"),
    ("sf_fish_tts", "api_key"),
    ("openai_tts", "api_key"),
    ("fish_audio", "api_key"),
    ("sf_cosyvoice2", "api_key"),
    ("f5tts", "302_api"),
)

_SECRET_PLACEHOLDERS = frozenset(
    {
        "",
        "none",
        "null",
        "sk-...",
        "...",
        "无",
        "请填写",
        "请填入",
    }
)


def _is_placeholder_secret(value: str) -> bool:
    text = value.strip()
    lowered = text.lower()
    if lowered in _SECRET_PLACEHOLDERS:
        return True
    if lowered.startswith(("your_", "your-", "your ")):
        return True
    stripped = lowered[3:] if lowered.startswith("sk-") else lowered
    return bool(stripped) and set(stripped) <= {".", "-", "*", "x", "_"}


def collect_config_secrets(config_path: Path) -> tuple[str, ...]:
    """Read the known third-party secrets of one ``config.yaml`` (never raises).

    Missing, unreadable or malformed configuration files yield ``()`` so a
    startup is never blocked by redaction bookkeeping.
    """
    path = Path(config_path)
    try:
        if path.is_symlink() or not path.is_file():
            return ()
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return ()
    try:
        from .compat import parse_config_text

        data = parse_config_text(text)
    except Exception:
        return ()
    secrets: list[str] = []
    for parts in CONFIG_SECRET_PATHS:
        value: Any = data
        for part in parts:
            if not isinstance(value, Mapping) or part not in value:
                value = None
                break
            value = value[part]
        if not isinstance(value, str):
            continue
        secret = value.strip()
        if secret and not _is_placeholder_secret(secret) and secret not in secrets:
            secrets.append(secret)
    return tuple(secrets)


def _api_error(code: str, message: str):
    from .auth import VlApiError

    return VlApiError(code, message)


_BLOCKED_V6_NETWORKS = (
    ipaddress.ip_network("64:ff9b::/96"),
    ipaddress.ip_network("64:ff9b:1::/48"),
    ipaddress.ip_network("fec0::/10"),
)
_CGNAT = ipaddress.ip_network("100.64.0.0/10")


def _is_public_address(address: str) -> bool:
    try:
        parsed = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(parsed, ipaddress.IPv6Address):
        if parsed.ipv4_mapped is not None:
            return _is_public_address(str(parsed.ipv4_mapped))
        if parsed.sixtofour is not None:
            return _is_public_address(str(parsed.sixtofour))
        if parsed.teredo is not None:
            return all(_is_public_address(str(item)) for item in parsed.teredo)
        if getattr(parsed, "is_site_local", False):
            return False
        if any(parsed in network for network in _BLOCKED_V6_NETWORKS):
            return False
    elif isinstance(parsed, ipaddress.IPv4Address) and parsed in _CGNAT:
        return False
    return parsed.is_global is True and not (
        parsed.is_private
        or parsed.is_loopback
        or parsed.is_link_local
        or parsed.is_multicast
        or parsed.is_reserved
        or parsed.is_unspecified
    )

def _resolve_addresses(host: str, resolver: Callable[[str], Sequence[str]] | None) -> list[str]:
    try:
        literal = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        literal = None
    if literal is not None:
        return [str(literal)]
    if resolver is not None:
        try:
            return [str(item) for item in resolver(host)]
        except Exception:
            return []
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        return []
    addresses: list[str] = []
    for info in infos:
        sockaddr = info[4] if len(info) > 4 else None
        if sockaddr:
            addresses.append(str(sockaddr[0]))
    return addresses


def validate_url_target(
    url: str,
    *,
    allow_private_urls: bool,
    resolver: Callable[[str], Sequence[str]] | None = None,
) -> str:
    """Validate one outbound HTTP(S) target (entry, redirect hop or media URL).

    This is the ``validate_outbound_url`` core without the global
    ``url_download_enabled`` gate, so the input worker can reuse it for every
    3xx ``Location`` and every yt-dlp ``urlopen`` target (R4/S3).
    """
    if not isinstance(url, str) or any(
        ch.isspace() or ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in url
    ):
        raise _api_error("PRIVATE_URL_DISABLED", "URL 含空白或控制字符")
    try:
        parsed = urlsplit(url)
    except ValueError:
        raise _api_error("PRIVATE_URL_DISABLED", "URL 格式非法") from None
    try:
        parsed.port
        hostname = parsed.hostname
    except ValueError:
        raise _api_error("PRIVATE_URL_DISABLED", "URL 端口或主机非法") from None
    if parsed.scheme.lower() not in {"http", "https"} or not hostname:
        raise _api_error("PRIVATE_URL_DISABLED", "仅允许带主机的 http/https URL")
    if "\\" in parsed.netloc:
        raise _api_error("PRIVATE_URL_DISABLED", "URL 主机禁止反斜杠")
    if parsed.username is not None or parsed.password is not None:
        raise _api_error("PRIVATE_URL_DISABLED", "URL 禁止内联凭据")
    addresses = _resolve_addresses(hostname, resolver)
    if not addresses:
        raise _api_error("PRIVATE_URL_DISABLED", "URL 主机无法解析")
    if not allow_private_urls:
        for address in addresses:
            if not _is_public_address(address):
                raise _api_error("PRIVATE_URL_DISABLED", "URL 指向私网、回环或保留地址")
    return url


def validate_outbound_url(
    url: str,
    settings: ServerSettings,
    *,
    resolver: Callable[[str], Sequence[str]] | None = None,
    for_url_download: bool = True,
) -> str:
    if for_url_download and not settings.url_download_enabled:
        raise _api_error("URL_DOWNLOAD_DISABLED", "URL 下载未启用")
    return validate_url_target(
        url, allow_private_urls=settings.allow_private_urls, resolver=resolver
    )


def validate_server_local_path_allowed(settings: ServerSettings) -> None:
    if not settings.allow_server_local_paths:
        raise _api_error("SERVER_LOCAL_PATH_DISABLED", "服务端本地路径已禁用")


def validate_cookies_source(
    settings: ServerSettings,
    *,
    cookies_path: str | None = None,
    cookies_upload_id: str | None = None,
) -> None:
    if cookies_path and not settings.allow_server_local_paths:
        raise _api_error("SERVER_LOCAL_PATH_DISABLED", "公网/已鉴权模式禁止 cookies_path")
    if cookies_upload_id is not None and not UUID_RE.fullmatch(cookies_upload_id):
        raise _api_error("REVIEW_INVALID", "cookies_upload_id 必须是 UUID")
