"""Unit tests for OpenCode Go request header compatibility (offline only)."""

from __future__ import annotations

import io
import json
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest
from ruamel.yaml import YAML

import llm_provider_headers as mod
from llm_provider_headers import (
    OPENCODE_USER_AGENT,
    SESSION_HEADER,
    chat_client_kwargs,
    is_opencode_url,
    opencode_chat_headers,
)
from vl_server.config_service import ConfigService


@pytest.fixture(autouse=True)
def _isolate_session_state(monkeypatch):
    monkeypatch.delenv(mod.SESSION_ENV, raising=False)
    mod.reset_opencode_session_id()
    yield
    mod.reset_opencode_session_id()


@pytest.mark.parametrize(
    "url",
    [
        "https://opencode.ai/inference/go/openai/v1",
        "https://opencode.ai/zen/go/v1",
        "https://opencode.ai/inference/go/openai/v1/chat/completions",
        "opencode.ai/zen/go/v1",
        "https://console.opencode.ai/api/v1",
    ],
)
def test_is_opencode_url_accepts_opencode_hosts(url):
    assert is_opencode_url(url) is True


@pytest.mark.parametrize(
    "url",
    [
        "https://api.openai.com/v1",
        "https://api.deepseek.com/v1",
        "https://notopencode.ai/v1",
        "https://opencode.ai.evil.example/v1",
        "http://127.0.0.1:8000/v1",
        "",
        None,
    ],
)
def test_is_opencode_url_rejects_other_hosts(url):
    assert is_opencode_url(url) is False


def test_headers_stable_session_and_not_urllib_ua():
    url = "https://opencode.ai/inference/go/openai/v1"
    first = opencode_chat_headers(url)
    second = opencode_chat_headers(url)

    assert first["User-Agent"] == OPENCODE_USER_AGENT
    assert "urllib" not in first["User-Agent"].lower()
    assert first[SESSION_HEADER] == second[SESSION_HEADER]
    uuid.UUID(first[SESSION_HEADER])


def test_non_opencode_gets_no_extra_headers_or_kwargs():
    assert opencode_chat_headers("https://api.openai.com/v1") == {}
    assert chat_client_kwargs("https://api.openai.com/v1") == {}
    assert chat_client_kwargs("https://api.openai.com/v1") == chat_client_kwargs(None)


def test_session_env_override(monkeypatch):
    monkeypatch.setenv(mod.SESSION_ENV, "session-from-env-1")
    assert opencode_chat_headers("https://opencode.ai/v1")[SESSION_HEADER] == "session-from-env-1"
    monkeypatch.delenv(mod.SESSION_ENV)
    assert opencode_chat_headers("https://opencode.ai/v1")[SESSION_HEADER] != "session-from-env-1"


def _ask_gpt_module():
    import core.utils  # noqa: F401

    return sys.modules["core.utils.ask_gpt"]


def _chat_response(content: str):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def _configure_ask_gpt(monkeypatch, tmp_path, base_url: str):
    module = _ask_gpt_module()
    config = {
        "api.key": "sk-synthetic-ask-key",
        "api.base_url": base_url,
        "api.model": "deepseek-v4.1-flash",
        "api.llm_support_json": False,
    }
    monkeypatch.setattr(module, "load_key", config.get)
    monkeypatch.setattr(module, "GPT_LOG_FOLDER", str(tmp_path / "gpt_logs"))
    return module


def test_ask_gpt_passes_opencode_default_headers(monkeypatch, tmp_path):
    module = _configure_ask_gpt(
        monkeypatch, tmp_path, "https://opencode.ai/inference/go/openai/v1"
    )
    captured = {}

    def fake_openai(**kwargs):
        captured["client_kwargs"] = kwargs

        def create(**params):
            captured["params"] = params
            return _chat_response('```json\n{"message": "success"}\n```')

        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setattr(module, "OpenAI", fake_openai)
    result = module.ask_gpt.__wrapped__("say hi", resp_type="json", log_title="oc-headers")

    assert result == {"message": "success"}
    client_kwargs = captured["client_kwargs"]
    assert client_kwargs["api_key"] == "sk-synthetic-ask-key"
    assert client_kwargs["base_url"] == "https://opencode.ai/inference/go/openai/v1"
    headers = client_kwargs["default_headers"]
    assert headers["User-Agent"] == OPENCODE_USER_AGENT
    assert headers[SESSION_HEADER]
    assert "response_format" not in captured["params"]


def test_ask_gpt_non_opencode_keeps_exact_legacy_call_signature(monkeypatch, tmp_path):
    module = _configure_ask_gpt(monkeypatch, tmp_path, "https://api.example.com/v1")

    def strict_fake_openai(api_key, base_url):
        assert api_key == "sk-synthetic-ask-key"
        assert base_url == "https://api.example.com/v1"

        def create(**params):
            return _chat_response('{"message": "success"}')

        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setattr(module, "OpenAI", strict_fake_openai)
    result = module.ask_gpt.__wrapped__("say hi", resp_type="json", log_title="legacy-client")

    assert result == {"message": "success"}


class _FakeHttpResponse:
    def __init__(self, payload: bytes):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, _n=-1):
        return self.payload


def _req_header(request, name: str):
    for key, value in request.headers.items():
        if key.lower() == name.lower():
            return value
    return None


def test_probe_llm_chat_sends_opencode_headers_and_passes(monkeypatch):
    captured = {}
    body = json.dumps(
        {"choices": [{"message": {"content": '```json\n{"message": "success"}\n```'}}]}
    ).encode("utf-8")

    def fake_urlopen(request, timeout=0):
        captured["request"] = request
        return _FakeHttpResponse(body)

    monkeypatch.setattr("vl_server.config_service.urllib_request.urlopen", fake_urlopen)
    service = object.__new__(ConfigService)
    ok, error = service._probe_llm_chat(
        "https://opencode.ai/inference/go/openai/v1",
        "sk-probe-key",
        "deepseek-v4.1-flash",
    )

    assert (ok, error) == (True, "")
    req = captured["request"]
    assert req.full_url == "https://opencode.ai/inference/go/openai/v1/chat/completions"
    assert _req_header(req, "User-Agent") == OPENCODE_USER_AGENT
    assert _req_header(req, SESSION_HEADER)
    assert _req_header(req, "Authorization") == "Bearer sk-probe-key"


def test_probe_llm_chat_non_opencode_keeps_urllib_default_headers(monkeypatch):
    captured = {}
    body = json.dumps(
        {"choices": [{"message": {"content": '{"message": "success"}'}}]}
    ).encode("utf-8")

    def fake_urlopen(request, timeout=0):
        captured["request"] = request
        return _FakeHttpResponse(body)

    monkeypatch.setattr("vl_server.config_service.urllib_request.urlopen", fake_urlopen)
    service = object.__new__(ConfigService)
    ok, error = service._probe_llm_chat("https://api.example.com/v1", "sk-key", "m")

    assert (ok, error) == (True, "")
    req = captured["request"]
    assert _req_header(req, SESSION_HEADER) is None
    assert _req_header(req, "User-Agent") != OPENCODE_USER_AGENT


def test_probe_llm_chat_http_error_returns_tuple_without_leaking_key(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout=0):
        captured["request"] = request
        raise HTTPError(request.full_url, 403, "Forbidden", {}, io.BytesIO(b"error code: 1010"))

    monkeypatch.setattr("vl_server.config_service.urllib_request.urlopen", fake_urlopen)
    service = object.__new__(ConfigService)
    ok, error = service._probe_llm_chat("https://opencode.ai/zen/go/v1", "sk-secret-probe", "m")

    assert ok is False
    assert "HTTPError: HTTP Error 403: Forbidden" in error
    assert "sk-secret-probe" not in error
    assert _req_header(captured["request"], "User-Agent") == OPENCODE_USER_AGENT


def test_config_route_llm_check_override_uses_patched_headers(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from vl_server.app import create_app
    from vl_server.settings import load_settings

    repo = tmp_path / "repo"
    repo.mkdir()
    yaml = YAML()
    data = yaml.load(Path("config.yaml").read_text(encoding="utf-8"))
    data["api"]["key"] = "sk-synthetic-route-key"
    data["api"]["base_url"] = "https://opencode.ai/inference/go/openai/v1"
    data["api"]["model"] = "deepseek-v4.1-flash"
    with open(repo / "config.yaml", "w", encoding="utf-8") as f:
        yaml.dump(data, f)

    settings = load_settings(
        host="127.0.0.1",
        port=8000,
        data_dir=tmp_path / "data",
        repo_root=repo,
        cli_tokens=("test-token",),
        env={},
    )
    app = create_app(settings=settings)

    captured = {}

    def fake_urlopen(request, timeout=0):
        captured["request"] = request
        payload = json.dumps(
            {"choices": [{"message": {"content": '{"message":"success"}'}}]}
        ).encode("utf-8")
        return _FakeHttpResponse(payload)

    monkeypatch.setattr("vl_server.config_service.urllib_request.urlopen", fake_urlopen)
    client = TestClient(app, client=("127.0.0.1", 50001))
    response = client.post(
        "/api/v1/config/llm/check",
        headers={"Authorization": "Bearer test-token"},
        json={
            "base_url": "https://opencode.ai/inference/go/openai/v1",
            "model": "deepseek-v4.1-flash",
        },
    )

    assert response.status_code == 200
    assert response.json() == {"valid": True, "error": None}
    req = captured["request"]
    assert _req_header(req, "User-Agent") == OPENCODE_USER_AGENT
    assert _req_header(req, SESSION_HEADER)
    assert _req_header(req, "Authorization") == "Bearer sk-synthetic-route-key"
