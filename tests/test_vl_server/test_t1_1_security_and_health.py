"""T1-1 security, identity, egress and health contract tests."""

from __future__ import annotations

import ast
import hashlib
import ipaddress
import json
import os
import stat
from pathlib import Path
from urllib.parse import quote

import jsonschema
import pytest
import yaml
from fastapi.testclient import TestClient
from pydantic import BaseModel

from vl_server.app import create_app
from vl_server.auth import AuthRateLimiter, VlApiError
from vl_server.schemas import ErrorCode
from vl_server.settings import (
    EgressCheckResult,
    ServerSettings,
    ensure_data_dir_and_identity,
    load_settings,
    validate_cookies_source,
    validate_outbound_url,
    validate_server_local_path_allowed,
)

CONTRACTS = Path("/home/yxlm/code/v/docs/contracts/vl-server-v1.openapi.yaml")


def _settings(tmp_path: Path, **overrides):
    values = {
        "host": "127.0.0.1",
        "data_dir": tmp_path / "data",
        "cli_tokens": ("test-token",),
        "env": {},
    }
    values.update(overrides)
    return load_settings(**values)


def _client(settings, *, clock=None, raise_server_exceptions: bool = True) -> TestClient:
    app = create_app(settings=settings, clock=clock)
    return TestClient(
        app,
        client=("127.0.0.1", 50000),
        raise_server_exceptions=raise_server_exceptions,
    )


def _schema_validator(name: str) -> jsonschema.Draft202012Validator:
    import warnings

    openapi = yaml.safe_load(CONTRACTS.read_text(encoding="utf-8"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        resolver = jsonschema.RefResolver.from_schema(openapi)
    return jsonschema.Draft202012Validator(
        {"$ref": f"#/components/schemas/{name}"}, resolver=resolver
    )


def test_health_is_public_and_has_exactly_four_fields(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    client = _client(settings)
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "videolingo-vl-server",
        "api_version": "1",
        "auth_required": True,
    }
    _schema_validator("HealthOut").validate(response.json())
    assert "instance_id" not in response.json()
    assert "platform" not in response.json()


def test_auth_header_priority_query_token_and_docs(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    client = _client(settings)
    assert client.get("/api/v1/capabilities").status_code == 401
    assert client.get("/api/v1/capabilities?token=test-token").status_code == 401
    assert client.get("/api/v1/capabilities?api_key=test-token").status_code == 401
    assert (
        client.get("/api/v1/capabilities", headers={"Authorization": "Bearer test-token"}).status_code
        == 200
    )
    assert (
        client.get("/api/v1/capabilities", headers={"X-API-Token": "test-token"}).status_code
        == 200
    )
    conflict = client.get(
        "/api/v1/capabilities",
        headers={"Authorization": "Bearer wrong", "X-API-Token": "test-token"},
    )
    assert conflict.status_code == 401
    assert conflict.json()["detail"]["code"] == "AUTH_INVALID_TOKEN"
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404


def test_missing_and_invalid_tokens_are_distinct(tmp_path: Path) -> None:
    client = _client(_settings(tmp_path))
    missing = client.get("/api/v1/status")
    assert missing.status_code == 401
    assert missing.json()["detail"]["code"] == "AUTH_TOKEN_REQUIRED"
    invalid = client.get(
        "/api/v1/status", headers={"Authorization": "Bearer definitely-wrong"}
    )
    assert invalid.status_code == 401
    assert invalid.json()["detail"]["code"] == "AUTH_INVALID_TOKEN"


def test_token_rotation_plain_and_sha256(tmp_path: Path) -> None:
    digest = hashlib.sha256(b"digest-token").hexdigest()
    settings = _settings(
        tmp_path, cli_tokens=("old-token", "new-token", "sha256:" + digest.upper())
    )
    client = _client(settings)
    for token in ("old-token", "new-token", "digest-token"):
        response = client.get(
            "/api/v1/status", headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == 200, token
    for token in (digest, "sha256:" + digest):
        response = client.get(
            "/api/v1/status", headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == 401, token
    with pytest.raises(ValueError):
        _settings(tmp_path / "bad", cli_tokens=("sha256:not-hex",))


def test_rate_limiter_ban_retry_after_and_recovery(tmp_path: Path) -> None:
    class FakeClock:
        now = 1000.0

        def __call__(self) -> float:
            return self.now

    clock = FakeClock()
    settings = _settings(tmp_path)
    client = _client(settings, clock=clock)
    for _ in range(9):
        response = client.get("/api/v1/status")
        assert response.status_code == 401
    tenth = client.get("/api/v1/status")
    assert tenth.status_code == 429
    assert tenth.json()["detail"]["code"] == "AUTH_RATE_LIMITED"
    assert tenth.json()["detail"]["retryable"] is True
    assert int(tenth.headers["Retry-After"]) >= 1
    _schema_validator("ErrorResponse").validate(tenth.json())
    during_ban = client.get(
        "/api/v1/status", headers={"Authorization": "Bearer test-token"}
    )
    assert during_ban.status_code == 429
    clock.now += 301
    after_ban = client.get(
        "/api/v1/status", headers={"Authorization": "Bearer test-token"}
    )
    assert after_ban.status_code == 200


def test_x_forwarded_for_is_ignored_without_trusted_proxies(tmp_path: Path) -> None:
    client = _client(_settings(tmp_path, trusted_proxies=()))
    for index in range(9):
        assert (
            client.get(
                "/api/v1/status",
                headers={"X-Forwarded-For": f"198.51.100.{index + 1}"},
            ).status_code
            == 401
        )
    assert client.get(
        "/api/v1/status", headers={"X-Forwarded-For": "203.0.113.99"}
    ).status_code == 429


def test_x_forwarded_for_uses_trusted_proxy_chain(tmp_path: Path) -> None:
    client = _client(_settings(tmp_path, trusted_proxies=("127.0.0.1/32",)))
    for _ in range(9):
        assert (
            client.get(
                "/api/v1/status",
                headers={"X-Forwarded-For": "198.51.100.1, 127.0.0.1"},
            ).status_code
            == 401
        )
    assert client.get(
        "/api/v1/status", headers={"X-Forwarded-For": "198.51.100.1, 127.0.0.1"}
    ).status_code == 429
    other = client.get(
        "/api/v1/status",
        headers={
            "X-Forwarded-For": "198.51.100.2",
            "Authorization": "Bearer test-token",
        },
    )
    assert other.status_code == 200


def test_public_without_token_is_refused_and_loopback_without_token_is_allowed(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError):
        load_settings(host="0.0.0.0", data_dir=tmp_path / "public", cli_tokens=(), env={})
    settings = load_settings(
        host="127.0.0.1", data_dir=tmp_path / "loopback", cli_tokens=(), env={}
    )
    assert settings.public_mode is False
    client = _client(settings)
    assert client.get("/api/v1/health").json()["auth_required"] is False
    assert client.get("/api/v1/capabilities").status_code == 200


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission semantics")
def test_identity_permissions_and_reuse(tmp_path: Path) -> None:
    first = _settings(tmp_path, cli_tokens=())
    directory = tmp_path / "data"
    server_json = directory / "server.json"
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    assert stat.S_IMODE(server_json.stat().st_mode) == 0o600
    second = _settings(tmp_path, cli_tokens=())
    assert first.instance_id == second.instance_id
    assert first.server_boot_id != second.server_boot_id
    server_json.write_text("{ not json", encoding="utf-8")
    with pytest.raises(ValueError):
        _settings(tmp_path, cli_tokens=())
    server_json.write_text(json.dumps({"instance_id": "not-a-uuid"}), encoding="utf-8")
    with pytest.raises(ValueError):
        _settings(tmp_path, cli_tokens=())


def test_load_settings_token_priority(tmp_path: Path) -> None:
    data_dir = tmp_path / "priority"
    data_dir.mkdir()
    (data_dir / "server.json").write_text(
        json.dumps({"auth": {"tokens": ["from-json"]}}), encoding="utf-8"
    )
    assert load_settings(
        host="127.0.0.1",
        data_dir=data_dir,
        cli_tokens=("from-cli",),
        env={"VL_API_TOKEN": "from-env"},
    ).tokens == ("from-cli",)
    assert load_settings(
        host="127.0.0.1",
        data_dir=data_dir,
        cli_tokens=(),
        env={"VL_API_TOKEN": "from-env"},
    ).tokens == ("from-env",)
    assert load_settings(
        host="127.0.0.1",
        data_dir=data_dir,
        cli_tokens=(),
        env={"VL_API_TOKEN": " , "},
    ).tokens == ("from-json",)
    assert load_settings(
        host="127.0.0.1", data_dir=data_dir, cli_tokens=(), env={}
    ).tokens == ("from-json",)


def test_public_egress_is_fail_closed_until_both_checks_pass(tmp_path: Path) -> None:
    public = load_settings(
        host="0.0.0.0",
        data_dir=tmp_path / "public",
        cli_tokens=("test-token",),
        env={},
        public_mode=True,
        url_download_requested=True,
    )
    assert public.url_download_enabled is False
    assert public.url_egress_enforced is False
    default_public = load_settings(
        host="0.0.0.0",
        data_dir=tmp_path / "default-public",
        cli_tokens=("test-token",),
        env={},
        public_mode=True,
    )
    assert default_public.url_download_requested is False
    assert default_public.url_download_enabled is False
    with pytest.raises(VlApiError) as disabled:
        validate_outbound_url("https://93.184.216.34/v", public)
    assert disabled.value.code.value == "URL_DOWNLOAD_DISABLED"

    def verifier(url: str) -> EgressCheckResult:
        assert url == "http://127.0.0.1:7890"
        return EgressCheckResult(True, True)

    enabled = load_settings(
        host="0.0.0.0",
        data_dir=tmp_path / "enabled",
        cli_tokens=("test-token",),
        env={},
        public_mode=True,
        url_download_requested=True,
        egress_proxy_url="http://127.0.0.1:7890",
        egress_verifier=verifier,
    )
    assert enabled.url_download_enabled is True
    assert enabled.url_egress_enforced is True
    client = _client(enabled)
    capabilities = client.get(
        "/api/v1/capabilities", headers={"Authorization": "Bearer test-token"}
    )
    assert capabilities.status_code == 200
    assert capabilities.json()["url_download_enabled"] is True
    assert capabilities.json()["url_egress_enforced"] is True

    def direct_open(url: str) -> EgressCheckResult:
        return EgressCheckResult(True, False)

    still_closed = load_settings(
        host="0.0.0.0",
        data_dir=tmp_path / "closed",
        cli_tokens=("test-token",),
        env={},
        public_mode=True,
        url_download_requested=True,
        egress_proxy_url="http://127.0.0.1:7890",
        egress_verifier=direct_open,
    )
    assert still_closed.url_download_enabled is False
    assert still_closed.url_egress_enforced is False


def test_outbound_url_rejects_ssrf_and_bad_urls(tmp_path: Path) -> None:
    settings = load_settings(
        host="127.0.0.1",
        data_dir=tmp_path / "local",
        cli_tokens=(),
        env={},
        url_download_requested=True,
        allow_private_urls=False,
    )
    assert settings.url_download_enabled is True
    default_loopback = load_settings(
        host="127.0.0.1",
        data_dir=tmp_path / "default-loopback",
        cli_tokens=(),
        env={},
    )
    assert default_loopback.url_download_requested is True
    assert default_loopback.url_download_enabled is True
    assert (
        validate_outbound_url("https://93.184.216.34/v", settings)
        == "https://93.184.216.34/v"
    )
    assert (
        validate_outbound_url(
            "https://example.com/v", settings, resolver=lambda host: ["93.184.216.34"]
        )
        == "https://example.com/v"
    )
    for url, resolver in (
        ("file:///etc/passwd", None),
        ("https://", None),
        ("https://example.com/v\n", None),
        ("https://user:pass@example.com/v", None),
        ("https://example.com/v", lambda host: ["127.0.0.1"]),
        ("http://10.0.0.1/v", None),
        ("http://169.254.169.254/latest/meta-data", None),
        ("http://100.100.100.200/v", None),
        ("http://100.64.0.1/v", None),
        ("http://[::1]/v", None),
        ("http://[::ffff:127.0.0.1]/v", None),
        ("http://[::ffff:100.100.100.200]/v", None),
        ("http://[fec0::1]/v", None),
        ("http://127.0.0.1\\.example.com/v", None),
        ("http://example.com:99999/v", None),
        ("https://example.com/v\x80", None),
        ("https://example.com/v", lambda host: []),
    ):
        with pytest.raises(VlApiError) as error:
            validate_outbound_url(url, settings, resolver=resolver, for_url_download=False)
        assert error.value.code.value == "PRIVATE_URL_DISABLED", url


def test_local_path_and_cookies_boundaries(tmp_path: Path) -> None:
    public = load_settings(
        host="0.0.0.0",
        data_dir=tmp_path / "public",
        cli_tokens=("test-token",),
        env={},
        public_mode=True,
    )
    assert public.allow_server_local_paths is False
    token_bound = _settings(tmp_path / "token-bound")
    assert token_bound.allow_server_local_paths is False
    with pytest.raises(VlApiError) as local:
        validate_server_local_path_allowed(public)
    assert local.value.code.value == "SERVER_LOCAL_PATH_DISABLED"
    with pytest.raises(VlApiError) as cookies:
        validate_cookies_source(public, cookies_path="/tmp/c.txt")
    assert cookies.value.code.value == "SERVER_LOCAL_PATH_DISABLED"
    validate_cookies_source(
        public, cookies_upload_id="11111111-1111-4111-8111-111111111111"
    )


def test_error_redaction_and_openapi_response_contracts(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    app = create_app(settings=settings)
    token = "test-token"

    class Payload(BaseModel):
        value: int

    @app.post("/api/v1/_t1_1_validate")
    def _validate(payload: Payload) -> dict[str, int]:
        return {"value": payload.value}

    @app.get("/api/v1/_t1_1_secret_error")
    def _secret_error() -> None:
        raise VlApiError(ErrorCode.REVIEW_INVALID, f"secret value {token}")

    @app.get("/api/v1/_t1_1_boom")
    def _boom() -> None:
        raise RuntimeError("internal failure without a token")

    client = TestClient(
        app,
        client=("127.0.0.1", 50000),
        raise_server_exceptions=False,
    )
    capabilities = client.get(
        "/api/v1/capabilities", headers={"Authorization": f"Bearer {token}"}
    )
    status = client.get("/api/v1/status", headers={"Authorization": f"Bearer {token}"})
    assert capabilities.status_code == status.status_code == 200
    _schema_validator("CapabilitiesOut").validate(capabilities.json())
    _schema_validator("StatusOut").validate(status.json())
    assert isinstance(capabilities.json()["features"]["ffprobe_available"], bool)

    unauthorized = client.get("/api/v1/status")
    assert unauthorized.status_code == 401
    _schema_validator("ErrorResponse").validate(unauthorized.json())

    invalid = client.post("/api/v1/_t1_1_validate", json={})
    assert invalid.status_code == 422
    _schema_validator("ErrorResponse").validate(invalid.json())

    secret_error = client.get("/api/v1/_t1_1_secret_error")
    assert secret_error.status_code == 422
    secret_body = secret_error.json()
    assert "[REDACTED]" in json.dumps(secret_body)
    assert token not in json.dumps(secret_body)

    boom = client.get("/api/v1/_t1_1_boom")
    assert boom.status_code == 500
    body = boom.json()
    assert body["detail"]["code"] == "INTERNAL_ERROR"
    assert body["detail"]["retryable"] is False
    assert token not in json.dumps(body)

    openapi = yaml.safe_load(CONTRACTS.read_text(encoding="utf-8"))
    catalog = openapi["x-error-catalog"]
    for code in ErrorCode:
        error = VlApiError(code, "x")
        assert error.status_code in catalog[code.value]["http_statuses"], code


def test_non_ascii_tokens_are_bytes_compared_and_not_500(tmp_path: Path) -> None:
    settings = _settings(tmp_path / "config", cli_tokens=("päss-令牌", "ascii-token"))
    client = _client(settings)
    for token in ("päss-令牌", "ascii-token"):
        assert client.get(
            "/api/v1/status",
            headers=[(b"authorization", f"Bearer {token}".encode("utf-8"))],
        ).status_code == 200

    bad_settings = _settings(tmp_path / "bad")
    bad_client = _client(bad_settings)
    for index in range(12):
        response = bad_client.get(
            "/api/v1/status",
            headers=[(b"authorization", b"Bearer bad\xe9")],
        )
        assert response.status_code == (401 if index < 9 else 429)


def test_multiple_xff_headers_and_invalid_chain_fail_closed(tmp_path: Path) -> None:
    trusted = _client(_settings(tmp_path / "trusted", trusted_proxies=("127.0.0.1/32",)))
    for index in range(9):
        response = trusted.get(
            "/api/v1/status",
            headers=[
                (b"x-forwarded-for", f"198.51.100.{index + 1}".encode()),
                (b"x-forwarded-for", b"203.0.113.5"),
            ],
        )
        assert response.status_code == 401
    assert trusted.get(
        "/api/v1/status",
        headers=[
            (b"x-forwarded-for", b"198.51.100.9"),
            (b"x-forwarded-for", b"203.0.113.5"),
        ],
    ).status_code == 429

    failed_closed = _client(
        _settings(tmp_path / "invalid-chain", trusted_proxies=("127.0.0.1/32",))
    )
    for index in range(9):
        response = failed_closed.get(
            "/api/v1/status",
            headers={"X-Forwarded-For": f"198.51.100.{index + 1}, unknown"},
        )
        assert response.status_code == 401
    assert failed_closed.get(
        "/api/v1/status",
        headers={"X-Forwarded-For": "198.51.100.99, unknown"},
    ).status_code == 429


def test_rate_limiter_ipv6_slash64_and_bucket_retention() -> None:
    class FakeClock:
        now = 0.0

        def __call__(self) -> float:
            return self.now

    clock = FakeClock()
    limiter = AuthRateLimiter(max_failures=10, max_buckets=20, clock=clock)
    for index in range(10):
        result = limiter.record_failure(f"2001:db8::{index}")
    assert result is not None
    assert "2001:db8::/64" in limiter._bans

    limiter = AuthRateLimiter(max_failures=10, max_buckets=20, clock=clock)
    for _ in range(9):
        assert limiter.record_failure("198.51.100.1") is None
    for index in range(30):
        limiter.record_failure(f"203.0.113.{index}")
    assert "198.51.100.1" in limiter._failures
    assert limiter.record_failure("198.51.100.1") is not None

    limiter = AuthRateLimiter(max_failures=1, max_buckets=2, ban_s=300, clock=clock)
    clock.now = 0
    assert limiter.record_failure("192.0.2.1") is not None
    clock.now = 100
    limiter.record_failure("192.0.2.2")
    limiter.record_failure("192.0.2.3")
    clock.now = 200
    limiter.record_failure("192.0.2.1")
    limiter.record_failure("192.0.2.4")
    assert "192.0.2.1" in limiter._bans


def test_proxy_and_settings_constructors_reject_unsafe_values(tmp_path: Path) -> None:
    for bad in (
        "socks5://127.0.0.1:1080",
        "http://127.0.0.1:99999",
        "http://127.0.0.1:7890/foo?a=1",
    ):
        with pytest.raises(ValueError):
            load_settings(
                host="127.0.0.1",
                data_dir=tmp_path / f"bad-{len(bad)}",
                cli_tokens=(),
                env={},
                egress_proxy_url=bad,
            )
    for good in ("socks5h://127.0.0.1:1080", "http://127.0.0.1:7890"):
        settings = load_settings(
            host="127.0.0.1",
            data_dir=tmp_path / f"good-{len(good)}",
            cli_tokens=(),
            env={},
            egress_proxy_url=good,
        )
        assert settings.egress_proxy_url == good

    with pytest.raises(ValueError):
        ServerSettings(host="0.0.0.0", public_mode=False)
    with pytest.raises(ValueError):
        ServerSettings(public_mode=True, tokens=())
    with pytest.raises(ValueError):
        ServerSettings(
            public_mode=True,
            tokens=("tok",),
            url_download_enabled=True,
            url_egress_enforced=False,
            egress_proxy_url="http://127.0.0.1:7890",
        )
    with pytest.raises(ValueError):
        ServerSettings(tokens=("sha256:bad",))
    with pytest.raises(ValueError):
        ServerSettings(trusted_proxies=("not-an-ip",))


@pytest.mark.skipif(os.name == "nt", reason="POSIX symlink semantics")
def test_symlink_identity_is_rejected_without_touching_target(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    os.chmod(outside, 0o644)
    (data_dir / "server.json").symlink_to(outside)
    with pytest.raises(ValueError):
        ensure_data_dir_and_identity(data_dir)
    assert stat.S_IMODE(outside.stat().st_mode) == 0o644

    real_dir = tmp_path / "real"
    real_dir.mkdir()
    linked_dir = tmp_path / "linked"
    linked_dir.symlink_to(real_dir, target_is_directory=True)
    with pytest.raises(ValueError):
        ensure_data_dir_and_identity(linked_dir)


def _ast_dict(path: Path, name: str):
    module = ast.parse(path.read_text(encoding="utf-8"))
    for node in module.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found in {path}")


def test_capabilities_languages_and_tts_match_upstream_catalogs(tmp_path: Path) -> None:
    labels = _ast_dict(
        Path("/home/yxlm/code/v/VideoLingo/core/st_utils/sidebar_setting.py"),
        "LANGUAGE_LABELS",
    )
    providers = _ast_dict(
        Path("/home/yxlm/code/v/VideoLingo/core/st_utils/tts_settings.py"), "PROVIDERS"
    )
    key_paths = _ast_dict(
        Path("/home/yxlm/code/v/VideoLingo/core/st_utils/tts_settings.py"), "KEY_PATHS"
    )
    expected_languages = [{"code": "auto", "label": "Auto"}] + [
        {"code": code, "label": label} for code, label in labels.items()
    ]
    expected_tts = {
        name: {
            "methods": list(methods),
            "shared_key_paths": list(key_paths.get(name, ())),
        }
        for name, methods in providers.items()
    }
    client = _client(_settings(tmp_path))
    payload = client.get(
        "/api/v1/capabilities", headers={"Authorization": "Bearer test-token"}
    ).json()
    assert len(expected_languages) == 31
    assert len(expected_tts) == 7
    assert payload["recognition_languages"] == expected_languages
    assert payload["tts_providers"] == expected_tts

def test_sha256_mode_redacts_live_token_urlencoded_and_dict_keys(tmp_path: Path) -> None:
    digest = hashlib.sha256("päss token!".encode("utf-8")).hexdigest()
    settings = _settings(tmp_path / "sha", cli_tokens=("sha256:" + digest,))
    app = create_app(settings=settings)
    plain = "päss token!"
    encoded = quote(plain, safe="")

    @app.get("/api/v1/_t1_1_sha_redact")
    def _redact() -> None:
        raise VlApiError(
            ErrorCode.REVIEW_INVALID,
            f"plain={plain} encoded={encoded}",
            extra={plain: f"value={plain}"},
        )

    client = TestClient(app, client=("127.0.0.1", 50000))
    response = client.get(
        "/api/v1/_t1_1_sha_redact",
        headers=[(b"authorization", f"Bearer {plain}".encode("utf-8"))],
    )
    dumped = json.dumps(response.json())
    assert response.status_code == 422
    assert plain not in dumped
    assert encoded not in dumped
    assert "[REDACTED]" in dumped


def test_live_token_with_sha256_prefix_is_still_redacted(tmp_path: Path) -> None:
    # A live token may itself start with "sha256:"; only a stored
    # ``sha256:<64 hex>`` digest entry is a non-secret and may be skipped.
    plain = "sha256:live-admin-token!"
    digest = hashlib.sha256(plain.encode("utf-8")).hexdigest()
    settings = _settings(tmp_path / "sha-live", cli_tokens=("sha256:" + digest,))
    app = create_app(settings=settings)
    encoded = quote(plain, safe="")

    @app.get("/api/v1/_t1_1_sha_live_redact")
    def _redact() -> None:
        raise VlApiError(
            ErrorCode.REVIEW_INVALID,
            f"raw={plain} encoded={encoded}",
            extra={plain: f"value={plain}"},
        )

    client = TestClient(app, client=("127.0.0.1", 50000))
    response = client.get(
        "/api/v1/_t1_1_sha_live_redact",
        headers=[(b"authorization", f"Bearer {plain}".encode("utf-8"))],
    )
    dumped = json.dumps(response.json())
    assert response.status_code == 422
    assert plain not in dumped
    assert encoded not in dumped
    assert "[REDACTED]" in dumped


def test_live_token_with_full_sha256_digest_shape_is_redacted(tmp_path: Path) -> None:
    # R1: a live administrator token may be exactly ``sha256:<64 hex>``; it is
    # still a live secret and must be redacted even though it has the stored
    # digest shape.
    plain = "sha256:" + "a" * 64
    digest = hashlib.sha256(plain.encode("utf-8")).hexdigest()
    settings = _settings(tmp_path / "sha-full", cli_tokens=("sha256:" + digest,))
    client = _client(settings)
    response = client.get(
        f"/api/v1/tasks?status={quote(plain, safe='')}",
        headers={"Authorization": f"Bearer {plain}"},
    )
    dumped = json.dumps(response.json())
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "CAPABILITY_NOT_SUPPORTED"
    assert plain not in dumped
    assert "[REDACTED]" in dumped


def test_blank_egress_proxy_cannot_satisfy_the_public_guard(tmp_path: Path) -> None:
    kwargs = dict(
        host="0.0.0.0",
        public_mode=True,
        tokens=("valid-token",),
        url_download_enabled=True,
        url_egress_enforced=True,
    )
    for blank in ("   ", "\t", " \n "):
        with pytest.raises(ValueError):
            ServerSettings(**kwargs, egress_proxy_url=blank)
        with pytest.raises(ValueError):
            create_app(ServerSettings(**kwargs, egress_proxy_url=blank))
    with pytest.raises(ValueError):
        ServerSettings(**kwargs, egress_proxy_url=None)
    # A real proxy still passes the constructor and the app entry.
    settings = ServerSettings(**kwargs, egress_proxy_url="http://127.0.0.1:7890")
    create_app(settings=settings)

