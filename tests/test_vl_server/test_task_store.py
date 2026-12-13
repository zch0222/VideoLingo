"""T1-2 task store: idempotency, workspace isolation, restart recovery."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

from vl_server import schemas
from vl_server.auth import VlApiError
from vl_server.log_hub import LogHub
from vl_server.task_store import (
    TaskStore,
    capture_worker_identity,
    render_task_config,
    sanitize_segment,
)

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX process/permission semantics")


def _uuid(n: int) -> str:
    return f"00000000-0000-4000-8000-{n:012d}"


def _request(
    client_task: int = 1,
    *,
    config: dict | None = None,
    terms: list[dict] | None = None,
    label: str = "demo",
) -> schemas.CreateTaskRequest:
    payload = {
        "client_instance_id": _uuid(1),
        "client_task_id": _uuid(client_task),
        "config_override": config or {},
        "custom_terms_override": terms or [],
        "label": label,
        "request_hash": "0" * 64,
    }
    payload["request_hash"] = schemas.compute_request_hash(
        payload, schemas.CreateTaskRequest
    )
    return schemas.CreateTaskRequest(**payload)


def _store(tmp_path: Path, *, boot: str = "boot-1") -> TaskStore:
    return TaskStore(
        tmp_path / "data",
        instance_id=_uuid(99),
        server_boot_id=boot,
        config_snapshot=lambda: (
            "target_language: 简体中文\n"
            "burn_subtitles: true\n"
            "subtitle:\n  max_length: 80\n"
        ),
    )


def _wait(condition, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.02)
    raise AssertionError("condition did not become true")


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    stat = Path(f"/proc/{pid}/stat")
    if stat.exists():
        try:
            return stat.read_text().split()[2] != "Z"
        except OSError:
            return True
    return True


def test_create_replays_same_request_and_conflicts_on_different_hash(tmp_path: Path) -> None:
    store = _store(tmp_path)
    request = _request(config={"target_language": "English", "subtitle": {"max_length": 60}})
    meta, replay = store.create(request)
    assert replay is False
    assert meta["state"] == "idle"
    assert meta["input_state"] == "empty"
    assert meta["remote_revision"] == 1
    task_dir = store.task_dir(meta["task_id"])
    for name in ("output", "checkpoints", "uploads", "config.yaml", "meta.json"):
        assert (task_dir / name).exists()
    config = (task_dir / "config.yaml").read_text(encoding="utf-8")
    assert "English" in config and "60" in config and "burn_subtitles" in config
    if os.name != "nt":
        assert stat.S_IMODE((task_dir / "meta.json").stat().st_mode) == 0o600
        assert stat.S_IMODE(task_dir.stat().st_mode) == 0o700

    replay_meta, replay = store.create(request)
    assert replay is True
    assert replay_meta["task_id"] == meta["task_id"]
    assert replay_meta["remote_revision"] == 1

    changed = _request(config={"target_language": "日本語"})
    with pytest.raises(VlApiError) as excinfo:
        store.create(changed)
    assert excinfo.value.code == schemas.ErrorCode.IDEMPOTENCY_CONFLICT
    assert excinfo.value.status_code == 409

    tampered_payload = {
        "client_instance_id": _uuid(1),
        "client_task_id": _uuid(2),
        "config_override": {},
        "custom_terms_override": [],
        "request_hash": "0" * 64,
    }
    with pytest.raises(VlApiError) as excinfo:
        store.create(schemas.CreateTaskRequest(**tampered_payload))
    assert excinfo.value.code == schemas.ErrorCode.IDEMPOTENCY_CONFLICT


def test_terms_override_and_default_snapshot(tmp_path: Path) -> None:
    store = _store(tmp_path)
    meta, _ = store.create(
        _request(terms=[{"src": "vgrep", "tgt": "vgrep", "note": "项目名不翻译"}])
    )
    from openpyxl import load_workbook

    workbook = load_workbook(store.task_dir(meta["task_id"]) / "custom_terms.xlsx")
    rows = list(workbook.active.iter_rows(values_only=True))
    assert rows[0] == ("Source", "Trans", "Explain")
    assert rows[1] == ("vgrep", "vgrep", "项目名不翻译")
    assert meta["custom_terms_override"][0]["src"] == "vgrep"


def test_task_directory_isolation_and_symlink_rejection(tmp_path: Path) -> None:
    store = _store(tmp_path)
    meta, _ = store.create(_request())
    task_dir = store.task_dir(meta["task_id"])

    for bad in ("../../etc/passwd", "..", "not-a-uuid", meta["task_id"] + "/.."):
        with pytest.raises(VlApiError) as excinfo:
            store.get(bad)
        assert excinfo.value.code == schemas.ErrorCode.REMOTE_TASK_MISSING
        with pytest.raises(VlApiError):
            store.task_dir(bad)

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "meta.json").write_text("{}", encoding="utf-8")
    linked = store.tasks_root / _uuid(7)
    linked.symlink_to(outside, target_is_directory=True)
    restarted = _store(tmp_path, boot="boot-2")
    assert restarted.corrupt_tasks == []
    with pytest.raises(VlApiError):
        restarted.get(_uuid(7))
    assert task_dir.resolve().parent == store.tasks_root
    assert not (task_dir / "meta.json").is_symlink()


def test_sanitize_segment_is_cross_platform_safe() -> None:
    assert sanitize_segment("../../evil.mp4") == "evil.mp4"
    assert sanitize_segment("..\\..\\evil.mp4") == "evil.mp4"
    assert sanitize_segment("C:\\temp\\clip.mkv") == "Ctempclip.mkv"
    assert sanitize_segment("CON.txt") == "_CON.txt"
    assert sanitize_segment("lpt9") == "_lpt9"
    assert sanitize_segment("a. ") == "a"
    assert sanitize_segment("中文 名.srt") == "中文 名.srt"
    assert sanitize_segment("") == "file"
    assert sanitize_segment("...") == "file"
    long_name = sanitize_segment("长" * 300 + ".mp4")
    assert long_name.endswith(".mp4")
    assert len(long_name.encode("utf-8")) <= 180


def test_restart_marks_active_attempt_interrupted_and_keeps_seq(tmp_path: Path) -> None:
    store = _store(tmp_path)
    meta, _ = store.create(_request())
    task_id = meta["task_id"]
    attempt = {
        "run_attempt_id": _uuid(50),
        "request_hash": "a" * 64,
        "stage": "transcribe",
        "dubbing": False,
        "from_scratch": False,
        "state": "running",
        "created_at": 1.0,
        "finished_at": None,
    }
    store.add_run_attempt(task_id, attempt)
    store.update(task_id, state="running", input_state="ready")
    hub = LogHub(store.task_dir(task_id))
    hub.append("step", {"step_index": 0, "total_steps": 3, "label": "ASR"}, run_attempt_id=_uuid(50))
    first_seq = hub.latest_seq
    assert first_seq == 1

    restarted = _store(tmp_path, boot="boot-2")
    recovered = restarted.recover_on_startup(secrets=("SECRET",))
    assert recovered == [task_id]
    after = restarted.get(task_id)
    assert after["state"] == "interrupted"
    assert after["pause_state"] == "none"
    assert after["finished_at"] is not None
    assert after["remote_revision"] > meta["remote_revision"]
    restored_attempt = restarted.find_attempt(after, _uuid(50))
    assert restored_attempt is not None and restored_attempt["state"] == "interrupted"

    frames = LogHub(restarted.task_dir(task_id)).frames_since()
    assert frames[-1]["event"] == "end"
    assert frames[-1]["data"]["final_state"] == "interrupted"
    status = [frame for frame in frames if frame["event"] == "status"]
    assert status and status[-1]["data"]["state"] == "interrupted"
    assert all(frame["seq"] <= frames[-1]["seq"] for frame in frames)
    assert frames[-1]["seq"] > first_seq

    hub_after = LogHub(restarted.task_dir(task_id))
    frame = hub_after.append("terminal", {"chunk": "new attempt"}, run_attempt_id=_uuid(51))
    assert frame.seq == frames[-1]["seq"] + 1

    assert restarted.recover_on_startup() == []


def test_recover_kills_verified_worker_and_locks_unverifiable_identity(tmp_path: Path) -> None:
    store = _store(tmp_path)
    meta, _ = store.create(_request())
    task_id = meta["task_id"]
    attempt = {
        "run_attempt_id": _uuid(51),
        "request_hash": "b" * 64,
        "stage": "transcribe",
        "dubbing": False,
        "from_scratch": False,
        "state": "running",
        "created_at": 1.0,
        "finished_at": None,
    }
    store.add_run_attempt(task_id, attempt)
    store.update(task_id, state="running", input_state="ready")
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(120)"],
        start_new_session=True,
    )
    try:
        identity = capture_worker_identity(child.pid)
        assert identity.start_ticks is not None
        store.set_worker(task_id, identity)
        restarted = _store(tmp_path, boot="boot-2")
        assert restarted.recover_on_startup() == [task_id]
        assert restarted.execution_lock_reason() is None
        _wait(lambda: not _alive(child.pid))
        assert restarted.get(task_id)["worker"] is None
    finally:
        try:
            os.killpg(child.pid, 9)
        except OSError:
            pass
        child.wait(timeout=5)

    other, _ = store.create(_request(client_task=2))
    store.update(other["task_id"], state="running")
    store.set_worker(
        other["task_id"],
        # A live PID with a deliberately wrong start time: must never be killed
        # and must lock the node execution slot instead.
        type(identity)(
            pid=os.getpid(),
            pgid=os.getpgid(0),
            start_ticks=(identity.start_ticks or 0) + 12345,
            recorded_at=0.0,
        ),
    )
    restarted = _store(tmp_path, boot="boot-3")
    restarted.recover_on_startup()
    assert restarted.execution_lock_reason() is not None
    restarted.unlock_execution()
    assert restarted.execution_lock_reason() is None


def test_list_filters_and_delete_only_when_inactive(tmp_path: Path) -> None:
    store = _store(tmp_path)
    first, _ = store.create(_request(client_task=1))
    second, _ = store.create(_request(client_task=2))
    items, total = store.list()
    assert total == 2 and {item["task_id"] for item in items} == {
        first["task_id"],
        second["task_id"],
    }
    filtered, total = store.list(client_task_id=_uuid(2))
    assert total == 1 and filtered[0]["task_id"] == second["task_id"]
    assert store.list(status="completed") == ([], 0)
    with pytest.raises(VlApiError):
        store.list(status="not-a-state")

    store.delete(second["task_id"])
    with pytest.raises(VlApiError):
        store.get(second["task_id"])
    assert not (store.tasks_root / second["task_id"]).exists()

    store.update(first["task_id"], state="running")
    with pytest.raises(VlApiError) as excinfo:
        store.delete(first["task_id"])
    assert excinfo.value.code == schemas.ErrorCode.REMOTE_STATE_CONFLICT
    assert (store.tasks_root / first["task_id"]).exists()


def test_run_attempt_ids_are_unique_per_task(tmp_path: Path) -> None:
    store = _store(tmp_path)
    meta, _ = store.create(_request())
    attempt = {
        "run_attempt_id": _uuid(60),
        "request_hash": "c" * 64,
        "stage": "subtitles",
        "dubbing": False,
        "from_scratch": False,
        "state": "completed",
        "created_at": 1.0,
        "finished_at": 2.0,
    }
    store.add_run_attempt(meta["task_id"], attempt)
    with pytest.raises(VlApiError) as excinfo:
        store.add_run_attempt(meta["task_id"], {**attempt, "request_hash": "d" * 64})
    assert excinfo.value.code == schemas.ErrorCode.IDEMPOTENCY_CONFLICT
    persisted = store.get(meta["task_id"])
    assert len(persisted["run_attempts"]) == 1
    assert persisted["active_run_attempt_id"] == _uuid(60)


def test_render_task_config_deep_merges_without_losing_defaults() -> None:
    text = "target_language: 简体中文\nsubtitle:\n  max_length: 80\n  target_multiplier: 1.0\n"
    merged = render_task_config(text, {"subtitle": {"max_length": 60}})
    from vl_server import compat

    data = compat.parse_config_text(merged)
    assert data["target_language"] == "简体中文"
    assert data["subtitle"]["max_length"] == 60
    assert data["subtitle"]["target_multiplier"] == 1.0
    assert render_task_config(text, {}) == text


def test_corrupt_meta_is_quarantined_and_does_not_block_startup(tmp_path: Path) -> None:
    store = _store(tmp_path)
    meta, _ = store.create(_request())
    good_dir = store.task_dir(meta["task_id"])
    bad_dir = store.tasks_root / _uuid(80)
    bad_dir.mkdir()
    (bad_dir / "meta.json").write_text("{not json", encoding="utf-8")
    restarted = _store(tmp_path, boot="boot-2")
    assert restarted.corrupt_tasks == [_uuid(80)]
    assert list(bad_dir.glob("meta.json.corrupt-*"))
    assert restarted.get(meta["task_id"])["task_id"] == meta["task_id"]
    assert good_dir.exists()


def test_config_override_whitelist_rejects_security_keys(tmp_path: Path) -> None:
    store = _store(tmp_path)
    forbidden = (
        {"model_dir": "/tmp/evil"},
        {"youtube": {"cookies_path": "/tmp/cookies.txt"}},
        {"youtube": {"proxy": "http://10.0.0.1:8080"}},
        {"api": {"base_url": "http://evil.example/v1"}},
        {"api": {"key": "sk-evil"}},
        {"whisper": {"audiocpp_url": "http://127.0.0.1:9"}},
        {"whisper": {"qwen_engine": "audiocpp"}},
        {"openai_tts": {"api_key": "sk-evil"}},
        {"allowed_video_formats": ["exe"]},
        {"subtitle": {"style": {"source": {"command": "rm -rf /"}}}},
    )
    for index, override in enumerate(forbidden):
        request = _request(client_task=index + 10, config=override)
        with pytest.raises(VlApiError) as excinfo:
            store.create(request)
        assert excinfo.value.code == schemas.ErrorCode.CAPABILITY_NOT_SUPPORTED
        assert excinfo.value.status_code == 422


def test_config_override_whitelist_allows_business_fields_and_pins_model_dir(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    meta, replay = store.create(
        _request(
            config={
                "target_language": "English",
                "burn_subtitles": False,
                "source_language": "zh",
                "whisper": {"language": "zh", "model": "large-v3", "backend": "qwen"},
                "subtitle": {
                    "max_length": 60,
                    "style": {"source": {"font_size": 18, "margin_v": 12}},
                },
                "speed_factor": {"accept": 1.1},
                "openai_tts": {"voice": "alloy", "model": "tts-1"},
                "azure_tts": {"voice": "zh-CN-XiaoxiaoNeural"},
                "f5tts": {"refer_mode": "auto"},
                "fish_audio": {"character_id_dict": {"Yutong": "74c6aba5"}},
            }
        )
    )
    assert replay is False
    config = (store.task_dir(meta["task_id"]) / "config.yaml").read_text(encoding="utf-8")
    assert str(store.model_dir) in config
    assert "English" in config and "large-v3" in config
    assert "alloy" in config and "zh-CN-XiaoxiaoNeural" in config


def test_recover_interrupted_url_download_kills_leftover_group_and_quarantines_staging(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    meta, _ = store.create(_request())
    task_id = meta["task_id"]
    task_dir = store.task_dir(task_id)
    operation_id = _uuid(70)
    staging = task_dir / "uploads" / "url_staging" / operation_id
    (staging / "output").mkdir(parents=True)
    (staging / "output" / "partial.mp4").write_bytes(b"partial")
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(120)"],
        start_new_session=True,
    )
    try:
        identity = capture_worker_identity(child.pid)
        store.update(
            task_id,
            input_operation={
                "input_operation_id": operation_id,
                "kind": "url",
                "request_hash": "f" * 64,
                "url": "https://example.com/v",
                "state": "downloading",
                "error": None,
                "worker": identity.as_dict(),
                "started_at": 1.0,
                "finished_at": None,
                "staging_dir": f"uploads/url_staging/{operation_id}",
            },
            input_state="downloading",
        )
        restarted = _store(tmp_path, boot="boot-url")
        recovered = restarted.recover_on_startup()
        assert recovered == [task_id]
        _wait(lambda: not _alive(child.pid))
        after = restarted.get(task_id)
        assert after["input_state"] == "error"
        assert after["error"]["code"] == "INPUT_DOWNLOAD_FAILED"
        assert after["input_operation"]["state"] == "error"
        assert after["input_operation"]["worker"] is None
        assert after["input_operations_history"][operation_id]["state"] == "error"
        assert not staging.exists()
        assert list((task_dir / "uploads" / "quarantine").rglob("partial.mp4"))
        # An interrupted download never locks the node execution slot.
        assert restarted.execution_lock_reason() is None
    finally:
        try:
            os.killpg(child.pid, 9)
        except OSError:
            pass
        child.wait(timeout=5)


def test_recover_interrupted_url_download_with_unverifiable_identity_reports_reason(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    meta, _ = store.create(_request())
    task_id = meta["task_id"]
    store.update(
        task_id,
        input_operation={
            "input_operation_id": _uuid(71),
            "kind": "url",
            "request_hash": "e" * 64,
            "url": "https://example.com/v",
            "state": "downloading",
            "worker": {
                "pid": os.getpid(),
                "pgid": os.getpgid(0),
                "start_ticks": (capture_worker_identity(os.getpid()).start_ticks or 0)
                + 999,
                "recorded_at": 0.0,
            },
        },
        input_state="downloading",
    )
    restarted = _store(tmp_path, boot="boot-url-bad")
    recovered = restarted.recover_on_startup()
    assert recovered == [task_id]
    after = restarted.get(task_id)
    assert after["input_state"] == "error"
    assert "启动时间不匹配" in after["error"]["message"]
    assert restarted.execution_lock_reason() is None


def test_start_run_attempt_is_one_atomic_write(tmp_path: Path) -> None:
    store = _store(tmp_path)
    meta, _ = store.create(_request())
    task_id = meta["task_id"]
    attempt_id = _uuid(90)
    attempt = {
        "run_attempt_id": attempt_id,
        "request_hash": "9" * 64,
        "stage": "transcribe",
        "dubbing": False,
        "from_scratch": False,
        "state": "running",
        "created_at": 1.0,
        "finished_at": None,
        "error": None,
    }
    result = store.start_run_attempt(task_id, attempt)
    assert result["remote_revision"] == meta["remote_revision"] + 1
    assert result["state"] == "running"
    assert result["active_run_attempt_id"] == attempt_id
    assert len(result["run_attempts"]) == 1
    with pytest.raises(VlApiError) as excinfo:
        store.start_run_attempt(task_id, attempt)
    assert excinfo.value.code == schemas.ErrorCode.REMOTE_STATE_CONFLICT


def test_recover_marks_active_attempt_even_when_task_state_is_idle(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    meta, _ = store.create(_request())
    task_id = meta["task_id"]
    attempt_id = _uuid(91)
    store.add_run_attempt(
        task_id,
        {
            "run_attempt_id": attempt_id,
            "request_hash": "8" * 64,
            "stage": "transcribe",
            "dubbing": False,
            "from_scratch": False,
            "state": "running",
            "created_at": 1.0,
            "finished_at": None,
        },
    )
    # ``add_run_attempt`` does not flip the task state; simulate a crash
    # between the attempt write and the running-state write.
    assert store.get(task_id)["state"] == "idle"

    restarted = _store(tmp_path, boot="boot-attempt")
    recovered = restarted.recover_on_startup()
    assert recovered == [task_id]
    after = restarted.get(task_id)
    assert after["state"] == "interrupted"
    restored = restarted.find_attempt(after, attempt_id)
    assert restored is not None and restored["state"] == "interrupted"
    frames = LogHub(restarted.task_dir(task_id)).frames_since()
    assert frames and frames[-1]["event"] == "end"
    assert frames[-1]["data"]["final_state"] == "interrupted"
    assert frames[-1]["data"]["run_attempt_id"] == attempt_id
