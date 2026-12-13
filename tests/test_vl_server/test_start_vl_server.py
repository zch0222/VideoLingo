"""Tests for the standalone ``start_vl_server.py`` skeleton.

The process tests exercise argument parsing, the safety guard and the T0-1
"no app yet" fallback.  Once ``vl_server.app`` exists, the app-wiring tests use
an in-process fake ``create_app``/``uvicorn.run`` so they never bind a port or
reach the network.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import start_vl_server as starter  # noqa: E402

SCRIPT = REPO / "start_vl_server.py"
TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{43}$")


def _env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if key != "VL_API_TOKEN"}
    env["VL_SERVER_NO_REEXEC"] = "1"
    if extra:
        env.update(extra)
    return env


def _run(*args: object, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *(str(argument) for argument in args)],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=120,
        env=_env(env),
    )


def _combined(result: subprocess.CompletedProcess[str]) -> str:
    return result.stdout + result.stderr


def test_gen_token_is_43_url_safe_chars_and_has_no_data_dir_side_effect(tmp_path):
    data_dir = tmp_path / "data"
    first = _run("--gen-token", "--data-dir", data_dir)
    assert first.returncode == 0, first.stderr
    token = first.stdout.strip()
    assert len(token) == 43
    assert TOKEN_RE.fullmatch(token)
    assert not data_dir.exists()

    second = _run("--gen-token", "--data-dir", data_dir)
    assert second.returncode == 0, second.stderr
    assert second.stdout.strip() != token
    assert not data_dir.exists()


def test_non_loopback_without_token_is_refused_before_anything_starts(tmp_path):
    result = _run("--host", "0.0.0.0", "--data-dir", tmp_path / "data")
    assert result.returncode == 2
    assert "--allow-insecure-no-auth" in result.stderr
    assert "安全护栏" in result.stderr
    combined = _combined(result)
    assert "Uvicorn running" not in combined
    assert "Application startup complete" not in combined
    assert "vl_server.app" not in combined


def _main_with_fake_server(monkeypatch, argv):
    import uvicorn
    import vl_server.app as app_module

    calls = {}
    monkeypatch.setattr(starter, "_reexec_in_venv", lambda *args, **kwargs: None)
    monkeypatch.setattr(app_module, "create_app", lambda settings=None: calls.setdefault("app", settings))
    monkeypatch.setattr(
        uvicorn,
        "run",
        lambda app, host, port, proxy_headers=True: calls.update(
            run=(app, host, port, proxy_headers)
        ),
    )
    return starter.main(argv), calls


def test_allow_insecure_no_auth_reaches_app_factory(tmp_path, monkeypatch, capsys):
    rc, calls = _main_with_fake_server(
        monkeypatch,
        ["--host", "0.0.0.0", "--allow-insecure-no-auth", "--data-dir", str(tmp_path / "data")],
    )
    assert rc == 0
    assert "--allow-insecure-no-auth" in capsys.readouterr().err
    assert calls["run"][1:] == ("0.0.0.0", 8000, False)
    assert calls["app"].public_mode is True


def test_server_json_tokens_reach_app_factory(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "server.json").write_text(
        json.dumps({"auth": {"tokens": ["x" * 43]}}), encoding="utf-8"
    )
    rc, calls = _main_with_fake_server(
        monkeypatch, ["--host", "0.0.0.0", "--data-dir", str(data_dir)]
    )
    assert rc == 0
    assert calls["app"].tokens == ("x" * 43,)
    assert calls["app"].public_mode is True


def test_cli_token_reaches_app_factory(tmp_path, monkeypatch):
    rc, calls = _main_with_fake_server(
        monkeypatch,
        [
            "--host",
            "0.0.0.0",
            "--api-token",
            "y" * 43,
            "--data-dir",
            str(tmp_path / "data"),
        ],
    )
    assert rc == 0
    assert calls["app"].tokens == ("y" * 43,)
    assert calls["app"].public_mode is True

def test_disable_url_download_wins_over_enable(tmp_path, monkeypatch):
    rc, calls = _main_with_fake_server(
        monkeypatch,
        [
            "--host",
            "127.0.0.1",
            "--api-token",
            "z" * 43,
            "--enable-url-download",
            "--disable-url-download",
            "--data-dir",
            str(tmp_path / "data"),
        ],
    )
    assert rc == 0
    assert calls["app"].url_download_requested is False


def test_version_prints_without_dependencies():
    result = _run("--version")
    assert result.returncode == 0, result.stderr
    assert "0.1.0" in result.stdout
    assert "videolingo-vl-server" in result.stdout


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("127.0.0.1", True),
        ("::1", True),
        ("[::1]", True),
        ("localhost", True),
        ("0.0.0.0", False),
        ("::", False),
        ("192.168.1.10", False),
        ("", False),
    ],
)
def test_is_loopback_host(host, expected):
    assert starter.is_loopback_host(host) is expected


def test_detect_venv_python_prefers_repo_then_home(tmp_path):
    repo = tmp_path / "repo"
    home = tmp_path / "home"
    repo.mkdir()
    home.mkdir()
    assert starter.detect_venv_python(repo, home=home) is None

    python_name = "python.exe" if os.name == "nt" else "python"
    bin_dir = repo / ".venv" / ("Scripts" if os.name == "nt" else "bin")
    bin_dir.mkdir(parents=True)
    repo_python = bin_dir / python_name
    repo_python.write_text("", encoding="utf-8")
    assert starter.detect_venv_python(repo, home=home) == repo_python

    other_repo = tmp_path / "other"
    other_repo.mkdir()
    home_bin = home / ".venvs" / "videolingo" / ("Scripts" if os.name == "nt" else "bin")
    home_bin.mkdir(parents=True)
    home_python = home_bin / python_name
    home_python.write_text("", encoding="utf-8")
    assert starter.detect_venv_python(other_repo, home=home) == home_python
    # A repo .venv still wins over the home fallback.
    assert starter.detect_venv_python(repo, home=home) == repo_python


def test_resolve_tokens_priority_and_tolerance(tmp_path, monkeypatch):
    parser = starter.build_parser()
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "server.json").write_text(
        json.dumps({"auth": {"tokens": ["from-json", ""]}}), encoding="utf-8"
    )

    cli_args = parser.parse_args(
        ["--api-token", "first, second", "--data-dir", str(data_dir)]
    )
    monkeypatch.setenv("VL_API_TOKEN", "from-env")
    assert starter.resolve_tokens(cli_args, data_dir) == ["first", "second"]

    args = parser.parse_args(["--data-dir", str(data_dir)])
    assert starter.resolve_tokens(args, data_dir) == ["from-env"]

    monkeypatch.delenv("VL_API_TOKEN")
    assert starter.resolve_tokens(args, data_dir) == ["from-json"]

    (data_dir / "server.json").write_text("{ this is not json", encoding="utf-8")
    assert starter.resolve_tokens(args, data_dir) == []

    (data_dir / "server.json").write_text(
        json.dumps({"auth": {"tokens": "single-token"}}), encoding="utf-8"
    )
    assert starter.resolve_tokens(args, data_dir) == ["single-token"]

    (data_dir / "server.json").write_text(json.dumps({"auth": []}), encoding="utf-8")
    assert starter.resolve_tokens(args, data_dir) == []


def _record_execv(monkeypatch) -> list[tuple[str, list[str]]]:
    calls: list[tuple[str, list[str]]] = []

    def fake_execv(path: str, argv: list[str]) -> None:
        calls.append((path, list(argv)))

    monkeypatch.setattr(starter.os, "execv", fake_execv)
    return calls


def _fake_target(tmp_path: Path) -> Path:
    target = tmp_path / "fake" / ".venv" / "bin" / "python"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("", encoding="utf-8")
    return target


@pytest.mark.skipif(os.name == "nt", reason="POSIX symlink semantics")
def test_reexec_in_venv_reexecs_even_when_the_target_is_a_symlink_to_this_interpreter(
    tmp_path, monkeypatch
):
    target = tmp_path / "fake" / ".venv" / "bin" / "python"
    target.parent.mkdir(parents=True)
    target.symlink_to(sys.executable)
    # The reported regression: ``.venv/bin/python`` is a symlink to the base
    # interpreter, so both sides resolve to the same file while the venv's
    # site-packages are still not loaded.
    assert Path(sys.executable).resolve() == target.resolve()

    monkeypatch.setattr(sys, "prefix", sys.base_prefix)  # behave like the system Python
    monkeypatch.delenv(starter.REEXEC_ENV, raising=False)
    monkeypatch.setattr(starter, "detect_venv_python", lambda *args, **kwargs: target)
    calls = _record_execv(monkeypatch)

    starter._reexec_in_venv(tmp_path, argv=["--port", "1"])

    assert len(calls) == 1
    path, argv = calls[0]
    assert path == str(target)
    assert argv[0] == str(target)
    assert argv[1] == str(SCRIPT)
    assert argv[2:] == ["--port", "1"]
    # The anti-recursion guard is armed before execv.
    assert os.environ[starter.REEXEC_ENV] == "1"


def test_reexec_in_venv_respects_the_no_reexec_guard(tmp_path, monkeypatch):
    target = _fake_target(tmp_path)
    monkeypatch.setenv(starter.REEXEC_ENV, "1")
    monkeypatch.setattr(sys, "prefix", sys.base_prefix)
    monkeypatch.setattr(starter, "detect_venv_python", lambda *args, **kwargs: target)
    calls = _record_execv(monkeypatch)

    starter._reexec_in_venv(tmp_path)

    assert calls == []


def test_reexec_in_venv_does_nothing_when_already_inside_a_virtualenv(tmp_path, monkeypatch):
    target = _fake_target(tmp_path)
    monkeypatch.setattr(sys, "prefix", sys.base_prefix + "-venv")
    monkeypatch.delenv(starter.REEXEC_ENV, raising=False)
    monkeypatch.setattr(starter, "detect_venv_python", lambda *args, **kwargs: target)
    calls = _record_execv(monkeypatch)

    starter._reexec_in_venv(tmp_path)

    assert calls == []
    assert starter.REEXEC_ENV not in os.environ


def test_reexec_in_venv_does_nothing_without_a_venv_interpreter(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "prefix", sys.base_prefix)
    monkeypatch.delenv(starter.REEXEC_ENV, raising=False)
    monkeypatch.setattr(starter, "detect_venv_python", lambda *args, **kwargs: None)
    calls = _record_execv(monkeypatch)

    starter._reexec_in_venv(tmp_path)

    assert calls == []
    assert starter.REEXEC_ENV not in os.environ
