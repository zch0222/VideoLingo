"""Versioned global ``config.yaml`` management and external capability probes (T2-1).

All reads, writes and task workspace clones share one process-wide lock.  A
``base_revision`` guards against lost updates: the revision is persisted next
to the node state together with a SHA256 digest of ``config.yaml``, so even a
concurrent external writer (Streamlit / upstream ``api.py``) changes the
digest and makes a stale ``base_revision`` fail with ``409``.

Secrets are never returned by value: ``GET`` only exposes
``{configured, hint}`` metadata and callers update them through
``secret_values`` / ``clear_secrets``.  YAML files are rewritten atomically
(temp file + fsync + ``os.replace``).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import socket
import threading
import time
import uuid
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from pathlib import Path
from typing import Any
from urllib import request as urllib_request
from urllib.parse import urlsplit

from llm_provider_headers import opencode_chat_headers

from . import compat, schemas
from .auth import VlApiError
from .settings import (
    CONFIG_SECRET_PATHS,
    ServerSettings,
    _atomic_write_json,
    _is_placeholder_secret,
    collect_config_secrets,
    redact_secrets,
)

CONFIG_FILE = "config.yaml"
CONFIG_STATE_FILE = "config_state.json"

SECRET_PATH_STRINGS: tuple[str, ...] = tuple(
    ".".join(parts) for parts in CONFIG_SECRET_PATHS
)
_SECRET_PATH_SET = frozenset(SECRET_PATH_STRINGS)

#: Fallback provider -> key path mapping matching ``core/st_utils/tts_settings.py``.
DEFAULT_TTS_KEY_PATHS: dict[str, tuple[str, ...]] = {
    "OpenLux": ("openai_tts.api_key",),
    "302.ai": ("f5tts.302_api",),
    "SiliconFlow": ("sf_fish_tts.api_key", "sf_cosyvoice2.api_key"),
    "Fish Audio": ("fish_audio.api_key",),
}
_FISH_VOICE_ID = re.compile(r"[0-9a-f]{32}")


def _config_error(message: str, **extra: Any) -> VlApiError:
    return VlApiError(
        schemas.ErrorCode.CAPABILITY_NOT_SUPPORTED, message, extra=dict(extra)
    )


def _conflict(latest_revision: int) -> VlApiError:
    return VlApiError(
        schemas.ErrorCode.REMOTE_STATE_CONFLICT,
        "配置版本已变化，请刷新后重试",
        extra={"revision": int(latest_revision)},
    )


def _to_plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(item) for item in value]
    return value


def _lookup(data: Mapping[str, Any], parts: Sequence[str]) -> Any:
    current: Any = data
    for part in parts:
        if not isinstance(current, Mapping) or part not in current:
            return None
        current = current[part]
    return current


def _set_path(data: Any, parts: Sequence[str], value: Any) -> None:
    current = data
    for part in parts[:-1]:
        child = current.get(part) if isinstance(current, Mapping) else None
        if not isinstance(child, MutableMapping):
            child = {}
            current[part] = child
        current = child
    current[parts[-1]] = value


def _delete_path(data: dict[str, Any], parts: Sequence[str]) -> None:
    if not parts:
        return
    if len(parts) == 1:
        data.pop(parts[0], None)
        return
    child = data.get(parts[0])
    if isinstance(child, dict):
        _delete_path(child, parts[1:])


def _deep_merge_yaml(target: Any, patch: Mapping[str, Any]) -> Any:
    if not isinstance(target, Mapping):
        target = {}
    for key, value in patch.items():
        if isinstance(value, Mapping):
            existing = target.get(key)
            if isinstance(existing, Mapping):
                _deep_merge_yaml(existing, value)
            else:
                target[key] = _deep_merge_yaml({}, value)
        else:
            target[key] = _to_plain(value)
    return target


def _validate_values_patch(patch: Any, prefix: str = "") -> None:
    if not isinstance(patch, Mapping):
        raise _config_error("values 必须是对象", field="values")
    for key, value in patch.items():
        if not isinstance(key, str) or not key:
            raise _config_error("values 的键必须是非空字符串", field="values")
        dotted = f"{prefix}.{key}" if prefix else key
        if dotted in _SECRET_PATH_SET:
            raise _config_error(
                f"敏感配置项必须通过 secret_values/clear_secrets 更新：{dotted}",
                field=f"values.{dotted}",
            )
        if isinstance(value, Mapping):
            # Reject a secret leaf nested below a mapping prefix too.
            _validate_values_patch(value, dotted)


class ConfigService:
    """Owns the repository ``config.yaml`` with revisioned, secret-safe access."""

    def __init__(
        self,
        repo_root: str | os.PathLike[str],
        data_dir: str | os.PathLike[str],
        settings: ServerSettings,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.config_path = self.repo_root / CONFIG_FILE
        self.data_dir = Path(data_dir).resolve()
        self.settings = settings
        self.clock = clock or time.time
        self.lock = threading.RLock()
        self._state_path = self.data_dir / CONFIG_STATE_FILE
        self._secrets_listener: Callable[[tuple[str, ...]], None] | None = None

    # ---- listeners ---------------------------------------------------------

    def set_secrets_listener(
        self, listener: Callable[[tuple[str, ...]], None] | None
    ) -> None:
        self._secrets_listener = listener

    def _notify_secrets(self) -> None:
        listener = self._secrets_listener
        if listener is None:
            return
        try:
            listener(self.current_secrets())
        except Exception:
            pass

    def current_secrets(self) -> tuple[str, ...]:
        with self.lock:
            return collect_config_secrets(self.config_path)

    # ---- YAML helpers ------------------------------------------------------

    @staticmethod
    def _load_yaml(text: str) -> Any:
        from ruamel.yaml import YAML

        yaml = YAML()
        yaml.preserve_quotes = True
        data = yaml.load(text) if text.strip() else None
        if data is None:
            data = {}
        if not isinstance(data, Mapping):
            raise ValueError("config.yaml 顶层必须是映射")
        return data

    @staticmethod
    def _dump_yaml(data: Any) -> str:
        from ruamel.yaml import YAML

        yaml = YAML()
        yaml.preserve_quotes = True
        stream = io.StringIO()
        yaml.dump(data, stream)
        return stream.getvalue()

    def _read_text_locked(self) -> str:
        path = self.config_path
        if path.is_symlink():
            raise _config_error("config.yaml 不允许为符号链接")
        try:
            return path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return ""
        except OSError as exc:
            raise _config_error(f"config.yaml 读取失败：{type(exc).__name__}") from None

    def _parse_text_locked(self, text: str) -> Any:
        try:
            return self._load_yaml(text)
        except Exception as exc:
            raise _config_error(
                f"config.yaml 无法解析：{type(exc).__name__}"
            ) from None

    # ---- revision state ----------------------------------------------------

    @staticmethod
    def _digest(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _load_state_locked(self) -> dict[str, Any] | None:
        path = self._state_path
        if path.is_symlink() or not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(payload, dict):
            return None
        revision = payload.get("revision")
        digest = payload.get("digest")
        if not isinstance(revision, int) or revision < 0:
            return None
        if digest is not None and not isinstance(digest, str):
            return None
        return {"revision": revision, "digest": digest}

    def _save_state_locked(self, revision: int, digest: str) -> None:
        _atomic_write_json(
            self._state_path,
            {"revision": int(revision), "digest": digest},
        )

    def _effective_revision_locked(self, digest: str) -> int:
        state = self._load_state_locked()
        if state is None:
            self._save_state_locked(0, digest)
            return 0
        if state.get("digest") != digest:
            revision = int(state["revision"]) + 1
            self._save_state_locked(revision, digest)
            return revision
        return int(state["revision"])

    # ---- public read / write ----------------------------------------------

    def read_snapshot_text(self) -> str:
        """Full config text for task cloning (taken under the shared lock)."""
        with self.lock:
            try:
                return self._read_text_locked()
            except VlApiError:
                return ""

    #: Backwards compatible alias used by the app factory snapshot provider.
    snapshot_text = read_snapshot_text

    def _build_out_locked(self, data: Mapping[str, Any], revision: int) -> schemas.ConfigOut:
        values = _to_plain(data)
        for parts in CONFIG_SECRET_PATHS:
            _delete_path(values, parts)
        secrets: dict[str, schemas.SecretMetaOut] = {}
        for parts, dotted in zip(CONFIG_SECRET_PATHS, SECRET_PATH_STRINGS):
            raw = _lookup(data, parts)
            configured = (
                isinstance(raw, str)
                and bool(raw.strip())
                and not _is_placeholder_secret(raw)
            )
            hint: str | None = None
            if configured and isinstance(raw, str):
                suffix = "".join(
                    ch for ch in raw[-4:] if ch >= " " and ch != "\x7f" and ch != "\n"
                )
                hint = "****" + suffix
            secrets[dotted] = schemas.SecretMetaOut(configured=configured, hint=hint)
        return schemas.ConfigOut(values=values, secrets=secrets, revision=revision)

    def get_config(self) -> schemas.ConfigOut:
        with self.lock:
            text = self._read_text_locked()
            data = self._parse_text_locked(text)
            revision = self._effective_revision_locked(self._digest(text))
            return self._build_out_locked(data, revision)

    def _write_config_locked(self, data: Any, revision: int) -> str:
        path = self.config_path
        if path.is_symlink():
            raise _config_error("config.yaml 不允许为符号链接")
        rendered = self._dump_yaml(data)
        temporary = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(temporary, flags, 0o600)
            try:
                with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                    handle.write(rendered)
                    handle.flush()
                    os.fsync(handle.fileno())
                if hasattr(os, "chmod"):
                    os.chmod(temporary, 0o600)
                os.replace(temporary, path)
            except BaseException:
                try:
                    os.close(descriptor)
                except OSError:
                    pass
                raise
        except VlApiError:
            raise
        except Exception as exc:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            raise _config_error(
                f"config.yaml 写入失败：{type(exc).__name__}"
            ) from None
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
        digest = self._digest(rendered)
        self._save_state_locked(revision, digest)
        return rendered

    def _commit_locked(
        self, data: Any, *, previous_revision: int
    ) -> schemas.ConfigOut:
        revision = previous_revision + 1
        self._write_config_locked(data, revision)
        self._notify_secrets()
        return self._build_out_locked(_to_plain(data), revision)

    def update_config(self, payload: schemas.ConfigUpdateRequest) -> schemas.ConfigOut:
        with self.lock:
            text = self._read_text_locked()
            data = self._parse_text_locked(text)
            revision = self._effective_revision_locked(self._digest(text))
            if int(payload.base_revision) != revision:
                raise _conflict(revision)
            secret_values = dict(payload.secret_values or {})
            clear_secrets = list(payload.clear_secrets or [])
            for key in secret_values:
                if key not in _SECRET_PATH_SET:
                    raise _config_error(
                        f"未知敏感配置项：{key}", field=f"secret_values.{key}"
                    )
                if not isinstance(secret_values[key], str) or not secret_values[key].strip():
                    raise _config_error(
                        "secret_values 不能为空字符串；清空请使用 clear_secrets",
                        field=f"secret_values.{key}",
                    )
            seen_clear: set[str] = set()
            for key in clear_secrets:
                if not isinstance(key, str) or key not in _SECRET_PATH_SET:
                    raise _config_error(
                        f"未知敏感配置项：{key}", field="clear_secrets"
                    )
                if key in seen_clear:
                    raise _config_error(
                        f"clear_secrets 含重复项：{key}", field="clear_secrets"
                    )
                seen_clear.add(key)
            overlap = sorted(set(secret_values) & seen_clear)
            if overlap:
                raise _config_error(
                    f"同一敏感项不能同时赋值与清空：{', '.join(overlap)}",
                    field="clear_secrets",
                )
            if payload.values is not None:
                _validate_values_patch(payload.values)
                if payload.values:
                    _deep_merge_yaml(data, payload.values)
            for key, value in secret_values.items():
                _set_path(data, key.split("."), value)
            for key in clear_secrets:
                _set_path(data, key.split("."), "")
            return self._commit_locked(data, previous_revision=revision)

    def reset_subtitle_length(self) -> schemas.ConfigOut:
        with self.lock:
            text = self._read_text_locked()
            data = self._parse_text_locked(text)
            revision = self._effective_revision_locked(self._digest(text))
            subtitle = data.get("subtitle")
            if not isinstance(subtitle, dict) and not isinstance(subtitle, Mapping):
                subtitle = {}
                data["subtitle"] = subtitle
            data["max_split_length"] = 20
            subtitle["max_length"] = 80
            subtitle["target_multiplier"] = 1.0
            return self._commit_locked(data, previous_revision=revision)

    # ---- outbound probe URL validation ------------------------------------

    def _validate_probe_url(self, url: Any) -> str:
        if not isinstance(url, str) or len(url) > 4096 or any(
            ch.isspace() or ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in url
        ):
            raise VlApiError(
                schemas.ErrorCode.PRIVATE_URL_DISABLED, "URL 含空白或控制字符"
            )
        try:
            parsed = urlsplit(url)
            parsed.port
            hostname = parsed.hostname
        except ValueError:
            raise VlApiError(
                schemas.ErrorCode.PRIVATE_URL_DISABLED, "URL 格式或端口非法"
            ) from None
        if parsed.scheme.lower() not in {"http", "https"} or not hostname:
            raise VlApiError(
                schemas.ErrorCode.PRIVATE_URL_DISABLED, "仅允许带主机的 http/https URL"
            )
        if "\\" in parsed.netloc:
            raise VlApiError(
                schemas.ErrorCode.PRIVATE_URL_DISABLED, "URL 主机禁止反斜杠"
            )
        if parsed.username is not None or parsed.password is not None:
            raise VlApiError(schemas.ErrorCode.PRIVATE_URL_DISABLED, "URL 禁止内联凭据")
        if self.settings.allow_private_urls:
            return url
        lowered = hostname.lower().rstrip(".")
        if lowered in {"localhost", "host.docker.internal"} or lowered.endswith(
            (".local", ".localhost")
        ):
            raise VlApiError(
                schemas.ErrorCode.PRIVATE_URL_DISABLED, "公网安全策略禁止访问私网/回环主机"
            )
        from .settings import _is_public_address

        try:
            infos = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
        except (OSError, UnicodeError):
            # A host that cannot be resolved now will fail at connect time; do
            # not turn a DNS outage into an unexpected 403 for admin config.
            return url
        addresses = []
        for info in infos:
            sockaddr = info[4] if len(info) > 4 else None
            if sockaddr:
                addresses.append(str(sockaddr[0]))
        for address in addresses:
            if not _is_public_address(address):
                raise VlApiError(
                    schemas.ErrorCode.PRIVATE_URL_DISABLED,
                    "URL 指向私网、回环或保留地址",
                )
        return url

    def _resolved_llm_settings(
        self, base_url: str | None, api_key: str | None, model: str | None = None
    ) -> tuple[str, str, str]:
        with self.lock:
            text = self._read_text_locked()
            data = _to_plain(self._parse_text_locked(text))
        config_base = str(_lookup(data, ("api", "base_url")) or "")
        config_key = str(_lookup(data, ("api", "key")) or "")
        config_model = str(_lookup(data, ("api", "model")) or "")
        resolved_base = base_url if base_url is not None else config_base
        resolved_key = api_key if api_key is not None else config_key
        resolved_model = model if model is not None else config_model
        return resolved_base, resolved_key, resolved_model

    @staticmethod
    def _normalize_base_url(base_url: str) -> str:
        base = str(base_url or "").strip()
        if "ark" in base:
            return "https://ark.cn-beijing.volces.com/api/v3"
        base = re.sub(r"/chat/completions/?$", "", base.rstrip("/"))
        if "v1" not in base and not re.search(r"/v\d+$", base):
            base = base.strip("/") + "/v1"
        return base

    def _probe_llm_chat(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        llm_support_json: bool = False,
    ) -> tuple[bool, str]:
        """One real OpenAI-compatible chat request without any cache (test seam)."""
        prompt = (
            f"This is a test ({time.time():.0f}), "
            "response 'message':'success' in json format."
        )
        url = self._normalize_base_url(base_url) + "/chat/completions"
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
        }
        if llm_support_json:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        headers.update(opencode_chat_headers(url))
        try:
            req = urllib_request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib_request.urlopen(req, timeout=30) as response:
                body = response.read(2 * 1024 * 1024)
            parsed = json.loads(body.decode("utf-8"))
            content = parsed["choices"][0]["message"]["content"]
            text = str(content)
            result: Any
            try:
                result = json.loads(text)
            except ValueError:
                match = re.search(r"\{.*\}", text, flags=re.DOTALL)
                result = json.loads(match.group(0)) if match else None
            if isinstance(result, dict) and result.get("message") == "success":
                return True, ""
            return False, f"Unexpected response: {text[:300]}"
        except Exception as exc:  # noqa: BLE001 - surfaced as an error string
            return False, f"{type(exc).__name__}: {str(exc)[:500]}"

    def _redact_probe_error(self, message: str, extra_secrets: Sequence[str] = ()) -> str:
        secrets = tuple(self.current_secrets()) + tuple(extra_secrets)
        return redact_secrets(message, secrets)

    def probe_llm_models(self, payload: schemas.LlmProbeRequest | None) -> dict[str, Any]:
        base_url, api_key, _model = self._resolved_llm_settings(
            payload.base_url if payload is not None else None,
            payload.api_key if payload is not None else None,
        )
        self._validate_probe_url(base_url)
        try:
            models = compat.fetch_model_list(base_url, api_key)
        except VlApiError:
            raise
        except Exception as exc:  # noqa: BLE001
            message = self._redact_probe_error(
                f"{type(exc).__name__}: {exc}", (api_key,)
            )
            raise _config_error(f"模型列表探测失败：{message}") from None
        return {"models": [str(item) for item in (models or [])]}

    def probe_llm_check(self, payload: schemas.LlmCheckRequest | None) -> dict[str, Any]:
        base_url, api_key, model = self._resolved_llm_settings(
            payload.base_url if payload is not None else None,
            payload.api_key if payload is not None else None,
            payload.model if payload is not None else None,
        )
        self._validate_probe_url(base_url)
        overrides = payload is not None and (
            payload.base_url is not None
            or payload.api_key is not None
            or payload.model is not None
        )
        if not overrides:
            try:
                valid, error = compat.check_api()
            except Exception as exc:  # noqa: BLE001
                valid, error = False, f"{type(exc).__name__}: {exc}"
        else:
            with self.lock:
                text = self._read_text_locked()
                config = _to_plain(self._parse_text_locked(text))
            valid, error = self._probe_llm_chat(
                base_url,
                api_key,
                model,
                llm_support_json=bool(_lookup(config, ("api", "llm_support_json"))),
            )
        error_text = (
            self._redact_probe_error(str(error), (api_key,)) if error else ""
        )
        return {"valid": bool(valid), "error": error_text or None}

    def detect_mai_region(
        self, payload: schemas.MaiDetectRegionRequest | None
    ) -> dict[str, Any]:
        with self.lock:
            text = self._read_text_locked()
            config = _to_plain(self._parse_text_locked(text))
        configured_key = str(_lookup(config, ("whisper", "mai_api_key")) or "")
        api_key = (
            payload.api_key
            if payload is not None and payload.api_key is not None
            else configured_key
        )
        regions = payload.regions if payload is not None else None
        try:
            region = compat.detect_region(api_key, regions)
        except VlApiError:
            raise
        except Exception as exc:  # noqa: BLE001
            message = self._redact_probe_error(
                f"{type(exc).__name__}: {exc}", (api_key,)
            )
            raise _config_error(f"MAI 区域探测失败：{message}") from None
        return {"region": region if isinstance(region, str) and region else None}

    def _tts_key_paths(self) -> dict[str, tuple[str, ...]]:
        # Mirror ``core/st_utils/tts_settings.py::KEY_PATHS`` without importing
        # an upstream module into the HTTP process.
        return dict(DEFAULT_TTS_KEY_PATHS)

    def share_tts_key(self, payload: schemas.TtsShareKeyRequest) -> dict[str, Any]:
        provider = payload.provider
        key_paths = self._tts_key_paths()
        paths = key_paths.get(provider)
        if not paths:
            raise _config_error(
                f"TTS Provider 不支持共享 Key：{provider}", field="provider"
            )
        with self.lock:
            text = self._read_text_locked()
            data = self._parse_text_locked(text)
            plain = _to_plain(data)
            revision = self._effective_revision_locked(self._digest(text))
            value: str
            if payload.api_key is not None:
                if not payload.api_key.strip():
                    raise _config_error("api_key 不能为空", field="api_key")
                value = payload.api_key
            elif payload.source_key_path is not None:
                if payload.source_key_path not in paths:
                    raise _config_error(
                        "source_key_path 不属于该 Provider",
                        field="source_key_path",
                    )
                raw = _lookup(plain, payload.source_key_path.split("."))
                if (
                    not isinstance(raw, str)
                    or not raw.strip()
                    or _is_placeholder_secret(raw)
                ):
                    raise _config_error(
                        "source_key_path 当前未配置有效密钥",
                        field="source_key_path",
                    )
                value = raw.strip()
            else:
                usable = {
                    str(_lookup(plain, path.split(".")) or "").strip()
                    for path in paths
                }
                usable = {
                    item
                    for item in usable
                    if item and not _is_placeholder_secret(item)
                }
                if len(usable) > 1:
                    raise _config_error(
                        "各方法当前密钥不一致，请显式提供 source_key_path 或 api_key",
                        field="provider",
                    )
                if not usable:
                    raise _config_error(
                        "该 Provider 当前没有可共享的已配置密钥",
                        field="provider",
                    )
                value = next(iter(usable))
            for path in paths:
                _set_path(data, path.split("."), value)
            out_revision = revision + 1
            self._write_config_locked(data, out_revision)
            self._notify_secrets()
            return {
                "provider": provider,
                "shared_key_paths": list(paths),
                "revision": out_revision,
            }

    def parse_fish_voice(self, payload: schemas.FishAudioParseVoiceRequest) -> dict[str, Any]:
        # Same rule as ``core/tts_backend/fish_audio_tts.py::VOICE_ID`` /
        # ``voice_id_of``: the first 32-hex ID in the input, else the trimmed
        # input itself (an ID or an unrecognised string).
        value = str(payload.voice_input or "").strip()
        found = _FISH_VOICE_ID.search(value.lower())
        voice_id = found.group() if found else value
        if not voice_id:
            raise _config_error("无法从输入解析出 voice_id", field="voice_input")
        return {"voice_id": voice_id}


__all__ = [
    "CONFIG_FILE",
    "CONFIG_STATE_FILE",
    "DEFAULT_TTS_KEY_PATHS",
    "SECRET_PATH_STRINGS",
    "ConfigService",
]
