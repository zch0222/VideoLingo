"""T2-3 artifacts, Range downloads, ZIP, dubbing cleanup and history archive."""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
import uuid
import zipfile
from pathlib import Path
from urllib.parse import quote

import pytest

from ._m2_harness import (
    AUTH,
    create_task,
    make_app,
    make_client,
    schema_validator,
)

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX permission/symlink semantics")


def _task_dir(app, task_id: str) -> Path:
    return app.state.task_store.task_dir(task_id)


def _seed(task_dir: Path, files: dict[str, bytes]) -> None:
    for relative, data in files.items():
        path = task_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def _wait(client, task_id: str, predicate, timeout: float = 20.0) -> dict:
    deadline = time.monotonic() + timeout
    last: dict = {}
    while time.monotonic() < deadline:
        response = client.get(f"/api/v1/tasks/{task_id}", headers=AUTH)
        assert response.status_code == 200, response.text
        last = response.json()
        if predicate(last):
            return last
        time.sleep(0.02)
    raise AssertionError(f"task did not reach the expected state: {last}")


def test_artifacts_listing_kinds_hash_and_placeholder(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    client = make_client(app)
    missing = client.get(f"/api/v1/tasks/{uuid.uuid4()}/artifacts", headers=AUTH)
    assert missing.status_code == 404
    assert missing.json()["detail"]["code"] == "REMOTE_TASK_MISSING"

    task_id = create_task(client, 1)
    assert client.get(f"/api/v1/tasks/{task_id}/artifacts", headers=AUTH).json() == {
        "items": []
    }
    task_dir = _task_dir(app, task_id)
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"outside")
    _seed(
        task_dir,
        {
            "output/src.srt": b"1\n00:00:00,000 --> 00:00:01,000\nHello\n\n",
            "output/trans.srt": b"1\n00:00:00,000 --> 00:00:01,000\nHi\n\n",
            "output/output_sub.mp4": b"v" * 2048,
            "output/dub.mp3": b"a" * 512,
            "output/log/cleaned_chunks.xlsx": b"nested",
            "output/input/demo.srt": b"input",
            "output/.subtitle_done": b"",
            "output/input_manifest.json": b"{}",
        },
    )
    (task_dir / "output/link.mp4").symlink_to(outside)
    listed = client.get(f"/api/v1/tasks/{task_id}/artifacts", headers=AUTH)
    assert listed.status_code == 200, listed.text
    items = {item["name"]: item for item in listed.json()["items"]}
    assert set(items) == {"src.srt", "trans.srt", "output_sub.mp4", "dub.mp3"}
    validator = schema_validator("ArtifactOut")
    for item in items.values():
        validator.validate(item)
        assert item["available"] is True
    assert items["src.srt"]["kind"] == "subtitle"
    assert items["output_sub.mp4"]["kind"] == "video"
    assert items["output_sub.mp4"]["is_placeholder"] is False
    assert items["dub.mp3"]["kind"] == "audio"
    assert items["dub.mp3"]["sha256"] == hashlib.sha256(b"a" * 512).hexdigest()
    assert items["dub.mp3"]["size_bytes"] == 512
    assert isinstance(items["dub.mp3"]["mtime"], float)

    # burn_subtitles=false marks output_sub.mp4 as a placeholder.
    task_burn_off = create_task(client, 2, config_override={"burn_subtitles": False})
    _seed(_task_dir(app, task_burn_off), {"output/output_sub.mp4": b"v" * 2048})
    off_items = client.get(
        f"/api/v1/tasks/{task_burn_off}/artifacts", headers=AUTH
    ).json()["items"]
    assert off_items[0]["is_placeholder"] is True

    # Abnormally tiny video volume is also treated as a placeholder.
    task_tiny = create_task(client, 3)
    _seed(_task_dir(app, task_tiny), {"output/output_sub.mp4": b"tiny"})
    tiny_items = client.get(
        f"/api/v1/tasks/{task_tiny}/artifacts", headers=AUTH
    ).json()["items"]
    assert tiny_items[0]["is_placeholder"] is True


def test_file_download_headers_inline_attachment_and_range(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    client = make_client(app)
    task_id = create_task(client)
    task_dir = _task_dir(app, task_id)
    data = b"0123456789abcdef"
    _seed(
        task_dir,
        {
            "output/video.mp4": data,
            "output/notes.txt": b"abcdef",
            "output/empty.bin": b"",
            "output/课程.srt": b"srt-data",
        },
    )
    base = f"/api/v1/tasks/{task_id}/files"

    full = client.get(f"{base}/video.mp4", headers=AUTH)
    assert full.status_code == 200
    assert full.content == data
    assert full.headers["Content-Length"] == str(len(data))
    assert full.headers["Accept-Ranges"] == "bytes"
    assert full.headers["ETag"]
    assert full.headers["Content-Type"] == "video/mp4"
    assert full.headers["Content-Disposition"].startswith("inline;")

    attachment = client.get(f"{base}/video.mp4?disposition=attachment", headers=AUTH)
    assert attachment.headers["Content-Disposition"].startswith("attachment;")
    text_default = client.get(f"{base}/notes.txt", headers=AUTH)
    assert text_default.headers["Content-Disposition"].startswith("attachment;")
    text_inline = client.get(f"{base}/notes.txt?disposition=inline", headers=AUTH)
    assert text_inline.headers["Content-Disposition"].startswith("inline;")
    bad_disposition = client.get(f"{base}/video.mp4?disposition=evil", headers=AUTH)
    assert bad_disposition.status_code == 422

    partial = client.get(f"{base}/video.mp4", headers={**AUTH, "Range": "bytes=0-3"})
    assert partial.status_code == 206
    assert partial.content == b"0123"
    assert partial.headers["Content-Range"] == "bytes 0-3/16"
    assert partial.headers["Content-Length"] == "4"
    assert partial.headers["Accept-Ranges"] == "bytes"

    open_ended = client.get(f"{base}/video.mp4", headers={**AUTH, "Range": "bytes=10-"})
    assert open_ended.status_code == 206
    assert open_ended.content == b"abcdef"
    assert open_ended.headers["Content-Range"] == "bytes 10-15/16"

    suffix = client.get(f"{base}/video.mp4", headers={**AUTH, "Range": "bytes=-4"})
    assert suffix.status_code == 206
    assert suffix.content == b"cdef"
    assert suffix.headers["Content-Range"] == "bytes 12-15/16"

    clamped = client.get(f"{base}/video.mp4", headers={**AUTH, "Range": "bytes=0-100"})
    assert clamped.status_code == 206
    assert clamped.content == data
    assert clamped.headers["Content-Range"] == "bytes 0-15/16"

    for invalid_range in ("bytes=16-", "bytes=5-2", "bytes=0-1,2-3", "items=0-1", "bytes=abc"):
        failed = client.get(f"{base}/video.mp4", headers={**AUTH, "Range": invalid_range})
        assert failed.status_code == 416, (invalid_range, failed.text)
        schema_validator("ErrorResponse").validate(failed.json())
        assert failed.json()["detail"]["code"] == "ARTIFACT_INVALID"
        assert failed.headers["Content-Range"] == "bytes */16"

    empty_range = client.get(f"{base}/empty.bin", headers={**AUTH, "Range": "bytes=0-"})
    assert empty_range.status_code == 416
    assert empty_range.headers["Content-Range"] == "bytes */0"
    empty_full = client.get(f"{base}/empty.bin", headers=AUTH)
    assert empty_full.status_code == 200
    assert empty_full.content == b""
    assert empty_full.headers["Content-Length"] == "0"

    chinese = client.get(f"{base}/{quote('课程.srt')}", headers=AUTH)
    assert chinese.status_code == 200
    assert chinese.content == b"srt-data"
    assert "filename*=UTF-8''%E8%AF%BE%E7%A8%8B.srt" in chinese.headers["Content-Disposition"]

    missing_file = client.get(f"{base}/missing.srt", headers=AUTH)
    assert missing_file.status_code == 404
    assert missing_file.json()["detail"]["code"] == "ARTIFACT_INVALID"

    # Path traversal, backslash, dot names and symlinks are rejected.
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")
    (task_dir / "output/evil.mp4").symlink_to(outside)
    for bad_name in ("evil.mp4", "a%5Cb", ".hidden"):
        response = client.get(f"{base}/{bad_name}", headers=AUTH)
        assert response.status_code in {404, 422}, (bad_name, response.status_code, response.text)
        if response.headers.get("content-type", "").startswith("application/json"):
            schema_validator("ErrorResponse").validate(response.json())
    assert outside.read_text(encoding="utf-8") == "secret"
    from vl_server.auth import VlApiError

    for bad_name in ("../../config.yaml", "..", ".", "a/b", "a\\b", "", ".hidden"):
        with pytest.raises(VlApiError) as excinfo:
            app.state.artifact_service.download_task_file(task_id, bad_name)
        assert excinfo.value.code == "ARTIFACT_INVALID"


def test_subtitles_zip_and_dubbing_truncated(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    client = make_client(app)
    missing = client.get(f"/api/v1/tasks/{uuid.uuid4()}/subtitles.zip", headers=AUTH)
    assert missing.status_code == 404

    task_id = create_task(client)
    task_dir = _task_dir(app, task_id)
    empty = client.get(f"/api/v1/tasks/{task_id}/subtitles.zip", headers=AUTH)
    assert empty.status_code == 200
    assert empty.headers["Content-Type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(empty.content)) as archive:
        assert archive.namelist() == []

    _seed(
        task_dir,
        {
            "output/trans.srt": b"trans",
            "output/src.srt": b"src",
            "output/log/nested.srt": b"nested",
            "output/input/demo.srt": b"input",
        },
    )
    outside = tmp_path / "outside.srt"
    outside.write_bytes(b"outside")
    (task_dir / "output/link.srt").symlink_to(outside)
    zipped = client.get(f"/api/v1/tasks/{task_id}/subtitles.zip", headers=AUTH)
    assert zipped.status_code == 200
    assert zipped.headers["Content-Type"] == "application/zip"
    assert zipped.headers["Content-Disposition"].startswith("attachment;")
    with zipfile.ZipFile(io.BytesIO(zipped.content)) as archive:
        assert archive.namelist() == ["src.srt", "trans.srt"]
        assert archive.read("src.srt") == b"src"
        assert archive.read("trans.srt") == b"trans"

    truncated_base = f"/api/v1/tasks/{task_id}/dubbing/truncated"
    assert client.get(truncated_base, headers=AUTH).json() == []
    rows = [
        {
            "number": 1,
            "line": "long line",
            "spoken_seconds": 4.0,
            "kept_seconds": 3.0,
            "speed_factor": 1.3,
        }
    ]
    _seed(task_dir, {"output/log/dub_truncated.json": json.dumps(rows).encode()})
    assert client.get(truncated_base, headers=AUTH).json() == rows
    (task_dir / "output/log/dub_truncated.json").write_text("{bad", encoding="utf-8")
    assert client.get(truncated_base, headers=AUTH).json() == []
    assert (
        client.get(f"/api/v1/tasks/{uuid.uuid4()}/dubbing/truncated", headers=AUTH).status_code
        == 404
    )


def test_delete_dubbing_cleans_complete_list_and_respects_activity(
    tmp_path: Path,
) -> None:
    app = make_app(tmp_path)
    client = make_client(app)
    task_id = create_task(client)
    task_dir = _task_dir(app, task_id)
    _seed(
        task_dir,
        {
            "output/dub.wav": b"wav",
            "output/dub.mp3": b"mp3",
            "output/dub.srt": b"srt",
            "output/dub_src.srt": b"src-srt",
            "output/output_dub.mp4": b"video",
            "output/normalized_dub.wav": b"norm",
            "output/log/dub_truncated.json": b"[]",
            "output/audio/tts_tasks.xlsx": b"xlsx",
            "output/audio/tmp/part.wav": b"tmp",
            "output/audio/segs/1.wav": b"seg",
            "output/.dubbing_done": b"",
            "output/trans.srt": b"keep",
            "output/output_sub.mp4": b"keep-video",
            "output/audio/refers/1.wav": b"keep-ref",
        },
    )
    outside = tmp_path / "outside.wav"
    outside.write_bytes(b"outside")
    (task_dir / "output/dub.mp4").symlink_to(outside)

    response = client.delete(f"/api/v1/tasks/{task_id}/dubbing", headers=AUTH)
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body["removed"]) == {
        "output/dub.wav",
        "output/dub.mp3",
        "output/dub.mp4",
        "output/dub.srt",
        "output/dub_src.srt",
        "output/output_dub.mp4",
        "output/normalized_dub.wav",
        "output/log/dub_truncated.json",
        "output/audio/tts_tasks.xlsx",
        "output/audio/tmp",
        "output/audio/segs",
        "output/.dubbing_done",
    }
    for relative in body["removed"]:
        assert not (task_dir / relative).exists() and not (task_dir / relative).is_symlink()
    assert outside.read_bytes() == b"outside"
    assert (task_dir / "output/trans.srt").read_bytes() == b"keep"
    assert (task_dir / "output/output_sub.mp4").read_bytes() == b"keep-video"
    assert (task_dir / "output/audio/refers/1.wav").read_bytes() == b"keep-ref"
    assert {item["name"] for item in body["artifacts"]} == {
        "trans.srt",
        "output_sub.mp4",
    }
    status = client.get(f"/api/v1/tasks/{task_id}", headers=AUTH).json()
    assert {item["name"] for item in status["artifacts"]} == {
        "trans.srt",
        "output_sub.mp4",
    }

    active_id = create_task(client, 2)
    app.state.task_store.update(active_id, state="running")
    blocked = client.delete(f"/api/v1/tasks/{active_id}/dubbing", headers=AUTH)
    assert blocked.status_code == 409
    assert blocked.json()["detail"]["code"] == "REMOTE_STATE_CONFLICT"
    assert (
        client.delete(f"/api/v1/tasks/{uuid.uuid4()}/dubbing", headers=AUTH).status_code
        == 404
    )


def test_archive_operation_history_download_and_delete(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    client = make_client(app)
    task_id = create_task(client, label="归档测试/01")
    task_dir = _task_dir(app, task_id)
    _seed(
        task_dir,
        {
            "output/src.srt": b"src-srt",
            "output/trans.srt": b"trans-srt",
            "output/output_sub.mp4": b"v" * 2048,
            "output/log/cleaned_chunks.xlsx": b"nested",
            "output/.subtitle_done": b"",
        },
    )
    started = client.post(f"/api/v1/tasks/{task_id}/archive", headers=AUTH)
    assert started.status_code == 202, started.text
    operation = started.json()
    assert operation["archive_operation_id"]
    archive_name = operation["archive_name"]
    assert "/" not in archive_name and archive_name
    assert operation["state"] == "archiving"

    archived = _wait(client, task_id, lambda item: item["state"] == "archived")
    assert archived["error"] is None
    meta = app.state.task_store.get(task_id)
    assert meta["archive_operation"]["state"] == "completed"
    assert meta["archive_operation"]["archive_operation_id"] == operation["archive_operation_id"]
    assert (task_dir / "output/trans.srt").exists()

    replay = client.post(f"/api/v1/tasks/{task_id}/archive", headers=AUTH)
    assert replay.status_code == 200
    assert replay.json()["archive_operation_id"] == operation["archive_operation_id"]

    history = client.get("/api/v1/history", headers=AUTH)
    assert history.status_code == 200, history.text
    page = history.json()
    assert page["total"] == 1
    assert page["limit"] == 50 and page["offset"] == 0
    item = page["items"][0]
    assert item["archive_name"] == archive_name
    assert item["task_id"] == task_id
    assert item["label"] == "归档测试/01"
    assert item["artifacts"] == [
        {
            "name": "output_sub.mp4",
            "kind": "video",
            "size_bytes": 2048,
            "sha256": hashlib.sha256(b"v" * 2048).hexdigest(),
            "mtime": pytest.approx(item["artifacts"][0]["mtime"]),
            "is_placeholder": False,
            "available": True,
        },
        {
            "name": "src.srt",
            "kind": "subtitle",
            "size_bytes": 7,
            "sha256": hashlib.sha256(b"src-srt").hexdigest(),
            "mtime": pytest.approx(item["artifacts"][1]["mtime"]),
            "is_placeholder": False,
            "available": True,
        },
        {
            "name": "trans.srt",
            "kind": "subtitle",
            "size_bytes": 9,
            "sha256": hashlib.sha256(b"trans-srt").hexdigest(),
            "mtime": pytest.approx(item["artifacts"][2]["mtime"]),
            "is_placeholder": False,
            "available": True,
        },
    ]
    assert item["size_bytes"] == 2048 + 7 + 9

    base = f"/api/v1/history/{quote(archive_name)}/files"
    downloaded = client.get(f"{base}/trans.srt", headers=AUTH)
    assert downloaded.status_code == 200
    assert downloaded.content == b"trans-srt"
    assert downloaded.headers["Content-Type"] == "application/x-subrip"
    ranged = client.get(f"{base}/output_sub.mp4", headers={**AUTH, "Range": "bytes=0-3"})
    assert ranged.status_code == 206
    assert ranged.content == b"vvvv"
    assert ranged.headers["Content-Range"] == "bytes 0-3/2048"
    missing_file = client.get(f"{base}/missing.srt", headers=AUTH)
    assert missing_file.status_code == 404
    assert missing_file.json()["detail"]["code"] == "ARTIFACT_INVALID"
    hidden = client.get(f"{base}/.archive.json", headers=AUTH)
    assert hidden.status_code == 422
    bad_range = client.get(f"{base}/trans.srt", headers={**AUTH, "Range": "bytes=99-"})
    assert bad_range.status_code == 416
    assert bad_range.headers["Content-Range"] == "bytes */9"

    deleted = client.delete(f"/api/v1/history/{quote(archive_name)}", headers=AUTH)
    assert deleted.status_code == 204
    assert client.get("/api/v1/history", headers=AUTH).json()["total"] == 0
    gone_file = client.get(f"{base}/trans.srt", headers=AUTH)
    assert gone_file.status_code == 404
    assert gone_file.json()["detail"]["code"] == "ARTIFACT_INVALID"
    gone_archive = client.delete(f"/api/v1/history/{quote(archive_name)}", headers=AUTH)
    assert gone_archive.status_code == 404


def test_archive_active_conflict_pagination_and_unique_names(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    client = make_client(app)
    active_id = create_task(client, 1)
    app.state.task_store.update(active_id, state="running")
    blocked = client.post(f"/api/v1/tasks/{active_id}/archive", headers=AUTH)
    assert blocked.status_code == 409
    assert blocked.json()["detail"]["code"] == "REMOTE_STATE_CONFLICT"
    assert (
        client.post(f"/api/v1/tasks/{uuid.uuid4()}/archive", headers=AUTH).status_code
        == 404
    )

    names: list[str] = []
    for n in (2, 3):
        tid = create_task(client, n, label="dup")
        _seed(_task_dir(app, tid), {"output/src.srt": f"s{n}".encode()})
        response = client.post(f"/api/v1/tasks/{tid}/archive", headers=AUTH)
        assert response.status_code == 202, response.text
        names.append(response.json()["archive_name"])
        _wait(client, tid, lambda item: item["state"] == "archived")
    assert len(set(names)) == 2
    page1 = client.get("/api/v1/history?limit=1&offset=0", headers=AUTH).json()
    page2 = client.get("/api/v1/history?limit=1&offset=1", headers=AUTH).json()
    assert page1["total"] == 2 and len(page1["items"]) == 1
    assert page2["total"] == 2 and len(page2["items"]) == 1
    assert {page1["items"][0]["archive_name"], page2["items"][0]["archive_name"]} == set(names)
    assert client.get("/api/v1/history?limit=0", headers=AUTH).status_code == 422
    assert client.get("/api/v1/history?offset=-1", headers=AUTH).status_code == 422


def test_archive_restart_reconciliation(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    client = make_client(app)
    task_id = create_task(client, 1, label="restart-fail")
    operation_id = str(uuid.uuid4())
    app.state.task_store.update(
        task_id,
        state="archiving",
        archive_operation={
            "archive_operation_id": operation_id,
            "archive_name": "restart-fail",
            "state": "running",
            "started_at": 1.0,
            "finished_at": None,
            "error": None,
            "previous_state": "completed",
        },
    )
    app.state.artifact_service.recover_archives()
    meta = app.state.task_store.get(task_id)
    assert meta["state"] == "completed"
    assert meta["archive_operation"]["state"] == "failed"
    assert meta["archive_operation"]["error"]["message"] == "服务重启导致归档中断"

    done_id = create_task(client, 2, label="restart-ok")
    _seed(_task_dir(app, done_id), {"output/src.srt": b"ok"})
    archive_name = "restart-ok"
    app.state.artifact_service._ensure_history_root()
    final = app.state.artifact_service.history_root / archive_name
    final.mkdir()
    (final / ".archive.json").write_text(
        json.dumps({"archive_name": archive_name, "task_id": done_id, "artifacts": []}),
        encoding="utf-8",
    )
    done_op = str(uuid.uuid4())
    app.state.task_store.update(
        done_id,
        state="archiving",
        archive_operation={
            "archive_operation_id": done_op,
            "archive_name": archive_name,
            "state": "running",
            "started_at": 1.0,
            "finished_at": None,
            "error": None,
            "previous_state": "completed",
        },
    )
    app.state.artifact_service.recover_archives()
    settled = app.state.task_store.get(done_id)
    assert settled["state"] == "archived"
    assert settled["archive_operation"]["state"] == "completed"
