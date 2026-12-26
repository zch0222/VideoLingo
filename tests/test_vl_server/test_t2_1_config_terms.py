"""T2-1 capability probes, versioned config and global custom terms."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from vl_server import compat

from ._m2_harness import (
    AUTH,
    create_task,
    load_yaml,
    make_app,
    make_client,
    make_repo,
    schema_validator,
)


def _app(tmp_path: Path, **overrides):
    repo = make_repo(tmp_path)
    return make_app(tmp_path, repo_root=repo, **overrides), repo


def test_config_get_redacts_secrets_and_reports_revision(tmp_path: Path) -> None:
    app, repo = _app(tmp_path)
    client = make_client(app)
    response = client.get("/api/v1/config", headers=AUTH)
    assert response.status_code == 200, response.text
    payload = response.json()
    schema_validator("ConfigOut").validate(payload)
    assert payload["revision"] == 0
    assert payload["values"]["target_language"] == "简体中文"
    assert "key" not in payload["values"]["api"]
    assert "302_api" not in payload["values"]["f5tts"]
    assert "api_key" not in payload["values"]["fish_audio"]
    assert len(payload["secrets"]) == 9
    assert payload["secrets"]["api.key"] == {"configured": False, "hint": None}
    assert "secret_values" not in payload

    updated = client.put(
        "/api/v1/config",
        headers=AUTH,
        json={
            "base_revision": 0,
            "secret_values": {"api.key": "sk-test-secret-abcd"},
        },
    )
    assert updated.status_code == 200, updated.text
    body = updated.json()
    schema_validator("ConfigOut").validate(body)
    assert body["revision"] == 1
    assert body["secrets"]["api.key"] == {"configured": True, "hint": "****abcd"}
    assert "sk-test-secret-abcd" not in updated.text
    assert "key" not in body["values"]["api"]
    raw = (repo / "config.yaml").read_text(encoding="utf-8")
    assert "sk-test-secret-abcd" in raw
    if os.name != "nt":
        assert stat.S_IMODE((repo / "config.yaml").stat().st_mode) == 0o600

    again = client.get("/api/v1/config", headers=AUTH)
    assert again.json()["revision"] == 1


def test_config_put_revision_conflict_and_external_change(tmp_path: Path) -> None:
    app, repo = _app(tmp_path)
    client = make_client(app)
    first = client.put(
        "/api/v1/config",
        headers=AUTH,
        json={
            "base_revision": 0,
            "values": {"target_language": "English", "subtitle": {"max_length": 60}},
        },
    )
    assert first.status_code == 200, first.text
    assert first.json()["revision"] == 1
    assert first.json()["values"]["target_language"] == "English"
    assert first.json()["values"]["subtitle"]["max_length"] == 60
    # Deep partial update keeps sibling keys.
    assert first.json()["values"]["subtitle"]["target_multiplier"] == 1.0

    stale = client.put(
        "/api/v1/config",
        headers=AUTH,
        json={"base_revision": 0, "values": {"target_language": "Français"}},
    )
    assert stale.status_code == 409
    schema_validator("ErrorResponse").validate(stale.json())
    assert stale.json()["detail"]["code"] == "REMOTE_STATE_CONFLICT"
    assert stale.json()["detail"]["extra"]["revision"] == 1

    retry = client.put(
        "/api/v1/config",
        headers=AUTH,
        json={"base_revision": 1, "values": {"target_language": "Français"}},
    )
    assert retry.status_code == 200
    assert retry.json()["revision"] == 2

    # An external writer (Streamlit / api.py) changes the file digest.
    path = repo / "config.yaml"
    text = path.read_text(encoding="utf-8")
    path.write_text(
        text.replace("target_language: 'Français'", "target_language: '日本語'"),
        encoding="utf-8",
    )
    observed = client.get("/api/v1/config", headers=AUTH)
    assert observed.status_code == 200
    assert observed.json()["revision"] == 3
    assert observed.json()["values"]["target_language"] == "日本語"
    stale_after_external = client.put(
        "/api/v1/config",
        headers=AUTH,
        json={"base_revision": 2, "values": {"target_language": "Deutsch"}},
    )
    assert stale_after_external.status_code == 409
    assert stale_after_external.json()["detail"]["extra"]["revision"] == 3


def test_config_put_secret_semantics_and_validation(tmp_path: Path) -> None:
    app, repo = _app(tmp_path)
    client = make_client(app)
    path = repo / "config.yaml"
    before = path.read_bytes()

    cases = [
        ({"base_revision": 0, "values": {"api": {"key": "x"}}}, 422),
        ({"base_revision": 0, "values": {"fish_audio": {"api_key": "x"}}}, 422),
        ({"base_revision": 0, "secret_values": {"unknown.key": "x"}}, 422),
        ({"base_revision": 0, "clear_secrets": ["api.model"]}, 422),
        (
            {
                "base_revision": 0,
                "secret_values": {"api.key": "x"},
                "clear_secrets": ["api.key"],
            },
            422,
        ),
        ({"base_revision": 0, "secret_values": {"api.key": "   "}}, 422),
        ({"base_revision": 0, "unknown": 1}, 422),
        ({"values": {"target_language": "English"}}, 422),
    ]
    for payload, expected in cases:
        response = client.put("/api/v1/config", headers=AUTH, json=payload)
        assert response.status_code == expected, (payload, response.text)
    assert path.read_bytes() == before
    assert client.get("/api/v1/config", headers=AUTH).json()["revision"] == 0

    updated = client.put(
        "/api/v1/config",
        headers=AUTH,
        json={
            "base_revision": 0,
            "values": {"subtitle": {"max_length": 72}},
            "secret_values": {
                "api.key": "sk-one-1111",
                "fish_audio.api_key": "sk-fish-2222",
            },
            "clear_secrets": ["whisper.mai_api_key"],
        },
    )
    assert updated.status_code == 200, updated.text
    body = updated.json()
    assert body["secrets"]["api.key"] == {"configured": True, "hint": "****1111"}
    assert body["secrets"]["fish_audio.api_key"]["configured"] is True
    assert body["values"]["subtitle"]["max_length"] == 72
    data = load_yaml(path)
    assert data["api"]["key"] == "sk-one-1111"
    assert data["fish_audio"]["api_key"] == "sk-fish-2222"
    assert data["whisper"]["mai_api_key"] == ""
    assert data["subtitle"]["target_multiplier"] == 1.0

    kept = client.put(
        "/api/v1/config",
        headers=AUTH,
        json={
            "base_revision": body["revision"],
            "secret_values": {"openai_tts.api_key": "sk-tts-3333"},
        },
    )
    assert kept.status_code == 200
    assert kept.json()["secrets"]["api.key"]["configured"] is True
    assert kept.json()["secrets"]["openai_tts.api_key"] == {
        "configured": True,
        "hint": "****3333",
    }
    cleared = client.put(
        "/api/v1/config",
        headers=AUTH,
        json={
            "base_revision": kept.json()["revision"],
            "clear_secrets": ["fish_audio.api_key"],
        },
    )
    assert cleared.status_code == 200
    assert cleared.json()["secrets"]["fish_audio.api_key"] == {
        "configured": False,
        "hint": None,
    }
    assert load_yaml(path)["fish_audio"]["api_key"] == ""


def test_subtitle_length_reset(tmp_path: Path) -> None:
    app, _repo = _app(tmp_path)
    client = make_client(app)
    changed = client.put(
        "/api/v1/config",
        headers=AUTH,
        json={
            "base_revision": 0,
            "values": {
                "max_split_length": 33,
                "subtitle": {"max_length": 120, "target_multiplier": 1.4},
            },
        },
    )
    assert changed.status_code == 200
    reset = client.post("/api/v1/config/subtitle-length/reset", headers=AUTH)
    assert reset.status_code == 200, reset.text
    schema_validator("ConfigOut").validate(reset.json())
    values = reset.json()["values"]
    assert values["max_split_length"] == 20
    assert values["subtitle"]["max_length"] == 80
    assert values["subtitle"]["target_multiplier"] == 1.0
    assert reset.json()["revision"] == changed.json()["revision"] + 1


def test_task_clone_snapshots_config_and_terms_without_copying_secrets(
    tmp_path: Path,
) -> None:
    app, repo = _app(tmp_path)
    client = make_client(app)
    first = client.put(
        "/api/v1/config",
        headers=AUTH,
        json={
            "base_revision": 0,
            "values": {"target_language": "CloneLang"},
            "secret_values": {"api.key": "sk-clone-secret-wxyz"},
        },
    )
    assert first.status_code == 200
    terms = [
        {"src": "vgrep", "tgt": "vgrep", "note": "项目名不翻译"},
        {"src": "API", "tgt": "接口", "note": ""},
    ]
    put_terms = client.put("/api/v1/custom-terms", headers=AUTH, json=terms)
    assert put_terms.status_code == 200, put_terms.text
    assert put_terms.json() == terms

    task_id = create_task(client)
    task_dir = app.state.task_store.task_dir(task_id)
    task_config = load_yaml(task_dir / "config.yaml")
    assert task_config["target_language"] == "CloneLang"
    assert task_config["api"]["key"] == "sk-clone-secret-wxyz"

    from openpyxl import load_workbook

    workbook = load_workbook(task_dir / "custom_terms.xlsx", read_only=True, data_only=True)
    rows = list(workbook.active.iter_rows(values_only=True))
    workbook.close()
    assert rows[0] == ("Source", "Trans", "Explain")
    assert rows[1] == ("vgrep", "vgrep", "项目名不翻译")
    assert rows[2] == ("API", "接口", None)

    # The task keeps its snapshot after the global config/terms change.
    changed = client.put(
        "/api/v1/config",
        headers=AUTH,
        json={
            "base_revision": first.json()["revision"],
            "values": {"target_language": "NewGlobal"},
        },
    )
    assert changed.status_code == 200
    client.put("/api/v1/custom-terms", headers=AUTH, json=[])
    assert load_yaml(task_dir / "config.yaml")["target_language"] == "CloneLang"

    # Non-sensitive clone: values copied to another node never include or
    # overwrite target secrets.
    source_values = client.get("/api/v1/config", headers=AUTH).json()["values"]
    assert "key" not in source_values["api"]
    other_tmp = tmp_path / "other"
    other_repo = make_repo(other_tmp)
    other_app = make_app(other_tmp, repo_root=other_repo)
    other = make_client(other_app)
    other_set = other.put(
        "/api/v1/config",
        headers=AUTH,
        json={
            "base_revision": 0,
            "secret_values": {"api.key": "sk-target-keep-9999"},
        },
    )
    assert other_set.status_code == 200
    cloned = other.put(
        "/api/v1/config",
        headers=AUTH,
        json={
            "base_revision": other_set.json()["revision"],
            "values": source_values,
        },
    )
    assert cloned.status_code == 200, cloned.text
    assert cloned.json()["values"]["target_language"] == "NewGlobal"
    assert cloned.json()["secrets"]["api.key"] == {
        "configured": True,
        "hint": "****9999",
    }
    assert load_yaml(other_repo / "config.yaml")["api"]["key"] == "sk-target-keep-9999"


def test_llm_probes_reuse_upstream_helpers_with_redaction(
    tmp_path: Path, monkeypatch
) -> None:
    app, _repo = _app(tmp_path, allow_private_urls=True)
    client = make_client(app)
    calls: list[tuple[str, str]] = []

    def fake_fetch(base_url: str, api_key: str) -> list[str]:
        calls.append((base_url, api_key))
        return ["model-b", "model-a"]

    monkeypatch.setattr(compat, "fetch_model_list", fake_fetch)
    updated = client.put(
        "/api/v1/config",
        headers=AUTH,
        json={
            "base_revision": 0,
            "values": {"api": {"base_url": "http://127.0.0.1:9999/v1"}},
            "secret_values": {"api.key": "sk-configured-key-1234"},
        },
    )
    assert updated.status_code == 200, updated.text
    models = client.post("/api/v1/config/llm/models", headers=AUTH)
    assert models.status_code == 200, models.text
    assert models.json() == {"models": ["model-b", "model-a"]}
    assert calls[-1] == ("http://127.0.0.1:9999/v1", "sk-configured-key-1234")

    override = client.post(
        "/api/v1/config/llm/models",
        headers=AUTH,
        json={
            "base_url": "http://127.0.0.1:8888/v1",
            "api_key": "sk-override-key-5678",
        },
    )
    assert override.status_code == 200
    assert calls[-1] == ("http://127.0.0.1:8888/v1", "sk-override-key-5678")
    assert "sk-" not in override.text

    monkeypatch.setattr(compat, "check_api", lambda: (True, ""))
    checked = client.post("/api/v1/config/llm/check", headers=AUTH, json={})
    assert checked.status_code == 200
    assert checked.json() == {"valid": True, "error": None}

    monkeypatch.setattr(
        compat,
        "check_api",
        lambda: (False, "auth failed for sk-configured-key-1234"),
    )
    failed = client.post("/api/v1/config/llm/check", headers=AUTH)
    assert failed.status_code == 200
    assert failed.json()["valid"] is False
    assert "sk-configured-key-1234" not in failed.text
    assert "[REDACTED]" in failed.json()["error"]

    calls_chat: list[tuple[str, str, str]] = []

    def fake_chat(base_url, api_key, model, *, llm_support_json=False):
        calls_chat.append((base_url, api_key, model))
        return True, ""

    monkeypatch.setattr(app.state.config_service, "_probe_llm_chat", fake_chat)
    override_check = client.post(
        "/api/v1/config/llm/check",
        headers=AUTH,
        json={
            "base_url": "http://127.0.0.1:7777/v1",
            "api_key": "sk-chat-0000",
            "model": "m-override",
        },
    )
    assert override_check.status_code == 200
    assert override_check.json() == {"valid": True, "error": None}
    assert calls_chat[-1] == ("http://127.0.0.1:7777/v1", "sk-chat-0000", "m-override")


def test_probe_urls_fail_closed_for_private_and_invalid_hosts(
    tmp_path: Path, monkeypatch
) -> None:
    app, _repo = _app(tmp_path, allow_private_urls=False)
    client = make_client(app)
    monkeypatch.setattr(compat, "fetch_model_list", lambda base, key: [])
    for path, body in (
        ("/api/v1/config/llm/models", {"base_url": "http://127.0.0.1:8080/v1"}),
        ("/api/v1/config/llm/models", {"base_url": "http://localhost:8080/v1"}),
        ("/api/v1/config/llm/check", {"base_url": "http://169.254.169.254/latest"}),
    ):
        response = client.post(path, headers=AUTH, json=body)
        assert response.status_code == 403, (path, body, response.text)
        assert response.json()["detail"]["code"] == "PRIVATE_URL_DISABLED"
    bad = client.post(
        "/api/v1/config/llm/models", headers=AUTH, json={"base_url": "file:///etc/passwd"}
    )
    assert bad.status_code == 422
    assert bad.json()["detail"]["code"] == "CAPABILITY_NOT_SUPPORTED"


def test_mai_region_share_key_and_fish_voice(tmp_path: Path, monkeypatch) -> None:
    app, repo = _app(tmp_path)
    client = make_client(app)
    region_calls: list[tuple[str, object]] = []

    def fake_detect(api_key: str, regions=None):
        region_calls.append((api_key, regions))
        return "eastasia"

    monkeypatch.setattr(compat, "detect_region", fake_detect)
    configured = client.put(
        "/api/v1/config",
        headers=AUTH,
        json={
            "base_revision": 0,
            "secret_values": {
                "whisper.mai_api_key": "mai-key-1234",
                "sf_fish_tts.api_key": "sk-sf-aaaa",
                "sf_cosyvoice2.api_key": "sk-sf-bbbb",
            },
        },
    )
    assert configured.status_code == 200
    detected = client.post("/api/v1/config/mai/detect-region", headers=AUTH, json={})
    assert detected.status_code == 200
    assert detected.json() == {"region": "eastasia"}
    assert region_calls[-1] == ("mai-key-1234", None)

    override = client.post(
        "/api/v1/config/mai/detect-region",
        headers=AUTH,
        json={"api_key": "mai-override-9999", "regions": ["eastus", "westus"]},
    )
    assert override.status_code == 200
    assert region_calls[-1] == ("mai-override-9999", ["eastus", "westus"])
    assert "mai-override-9999" not in override.text

    conflict = client.post(
        "/api/v1/config/tts/share-key", headers=AUTH, json={"provider": "SiliconFlow"}
    )
    assert conflict.status_code == 422
    shared = client.post(
        "/api/v1/config/tts/share-key",
        headers=AUTH,
        json={"provider": "SiliconFlow", "source_key_path": "sf_fish_tts.api_key"},
    )
    assert shared.status_code == 200, shared.text
    assert shared.json()["provider"] == "SiliconFlow"
    assert shared.json()["shared_key_paths"] == [
        "sf_fish_tts.api_key",
        "sf_cosyvoice2.api_key",
    ]
    assert "sk-sf-aaaa" not in shared.text
    data = load_yaml(repo / "config.yaml")
    assert data["sf_fish_tts"]["api_key"] == "sk-sf-aaaa"
    assert data["sf_cosyvoice2"]["api_key"] == "sk-sf-aaaa"

    explicit = client.post(
        "/api/v1/config/tts/share-key",
        headers=AUTH,
        json={"provider": "SiliconFlow", "api_key": "sk-sf-new-cccc"},
    )
    assert explicit.status_code == 200
    assert "sk-sf-new-cccc" not in explicit.text
    data = load_yaml(repo / "config.yaml")
    assert data["sf_fish_tts"]["api_key"] == "sk-sf-new-cccc"
    assert data["sf_cosyvoice2"]["api_key"] == "sk-sf-new-cccc"

    for provider in ("Microsoft Edge", "Unknown"):
        unsupported = client.post(
            "/api/v1/config/tts/share-key",
            headers=AUTH,
            json={"provider": provider},
        )
        assert unsupported.status_code == 422
    bad_path = client.post(
        "/api/v1/config/tts/share-key",
        headers=AUTH,
        json={"provider": "SiliconFlow", "source_key_path": "fish_audio.api_key"},
    )
    assert bad_path.status_code == 422

    voice_id = "74c6aba5cbf94a15bbdc547ffce5cb38"
    for value in (
        voice_id,
        f"https://fish.audio/m/{voice_id}/",
        f"Fish Audio Voice {voice_id.upper()}",
    ):
        parsed = client.post(
            "/api/v1/config/fish-audio/parse-voice",
            headers=AUTH,
            json={"voice_input": value},
        )
        assert parsed.status_code == 200, parsed.text
        assert parsed.json() == {"voice_id": voice_id}
    bad = client.post(
        "/api/v1/config/fish-audio/parse-voice",
        headers=AUTH,
        json={"voice_input": "bad\nvalue"},
    )
    assert bad.status_code == 422


def test_custom_terms_crud_validation_and_atomicity(tmp_path: Path) -> None:
    app, repo = _app(tmp_path)
    client = make_client(app)
    initial = client.get("/api/v1/custom-terms", headers=AUTH)
    assert initial.status_code == 200
    assert initial.json() == []

    terms = [
        {"src": "vgrep", "tgt": "vgrep", "note": "项目名"},
        {"src": "VideoLingo", "tgt": "视频语言", "note": ""},
    ]
    put = client.put("/api/v1/custom-terms", headers=AUTH, json=terms)
    assert put.status_code == 200, put.text
    assert put.json() == terms
    fetched = client.get("/api/v1/custom-terms", headers=AUTH)
    assert fetched.json() == terms
    path = repo / "custom_terms.xlsx"
    assert path.is_file()
    if os.name != "nt":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert not list(repo.glob(".custom_terms*.tmp"))

    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True)
    rows = list(workbook.active.iter_rows(values_only=True))
    workbook.close()
    assert rows[0] == ("Source", "Trans", "Explain")
    assert rows[1:] == [("vgrep", "vgrep", "项目名"), ("VideoLingo", "视频语言", None)]

    before = path.read_bytes()
    for invalid in (
        [{"src": " ", "tgt": "x", "note": ""}],
        [{"src": "x", "tgt": "", "note": ""}],
        [{"src": "x", "tgt": "y", "note": "bad\x00note"}],
        [{"src": "x", "tgt": "y", "note": "n", "extra": 1}],
        [{"src": "x", "tgt": "y"}],
    ):
        response = client.put("/api/v1/custom-terms", headers=AUTH, json=invalid)
        assert response.status_code == 422, (invalid, response.text)
    assert path.read_bytes() == before

    outside = tmp_path / "outside.xlsx"
    outside.write_bytes(b"not-modified")
    path.unlink()
    path.symlink_to(outside)
    rejected_get = client.get("/api/v1/custom-terms", headers=AUTH)
    rejected_put = client.put("/api/v1/custom-terms", headers=AUTH, json=terms)
    assert rejected_get.status_code == 422
    assert rejected_put.status_code == 422
    assert outside.read_bytes() == b"not-modified"
