"""T2-2 online review: terminology, translation and real review checkpoints."""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from pathlib import Path

import pytest

from vl_server import schemas

from ._m2_harness import (
    AUTH,
    create_task,
    make_app,
    make_client,
    schema_validator,
    upload_bytes,
)

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX worker semantics")

SRT = (
    "1\n00:00:00,000 --> 00:00:01,000\nHello world\n\n"
    "2\n00:00:01,000 --> 00:00:02,000\nSecond line\n\n"
).encode("utf-8")


def _task_dir(app, task_id: str) -> Path:
    return app.state.task_store.task_dir(task_id)


def _seed_terminology(task_dir: Path, payload: dict) -> Path:
    path = task_dir / "output/log/terminology.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=4), encoding="utf-8")
    return path


def _seed_translation(task_dir: Path, rows: list[tuple[str, str, str]]) -> Path:
    from openpyxl import Workbook

    path = task_dir / "output/log/translation_results.xlsx"
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["Source", "Translation", "Extra"])
    for row in rows:
        sheet.append(list(row))
    workbook.save(path)
    workbook.close()
    return path


def test_terminology_review_get_put_conflict_and_validation(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    client = make_client(app)
    task_id = create_task(client)
    task_dir = _task_dir(app, task_id)
    missing = client.get(f"/api/v1/tasks/{task_id}/review/terminology", headers=AUTH)
    assert missing.status_code == 409
    assert missing.json()["detail"]["code"] == "CHECKPOINT_INVALID"
    assert (
        client.get(
            f"/api/v1/tasks/{uuid.uuid4()}/review/terminology", headers=AUTH
        ).status_code
        == 404
    )

    path = _seed_terminology(
        task_dir,
        {
            "theme": "lecture",
            "terms": [{"src": "Hello", "tgt": "你好", "note": "greeting"}],
            "keep_me": {"nested": True},
        },
    )
    got = client.get(f"/api/v1/tasks/{task_id}/review/terminology", headers=AUTH)
    assert got.status_code == 200, got.text
    assert got.json() == {
        "kind": "terminology",
        "base_revision": 0,
        "terms": [{"src": "Hello", "tgt": "你好", "note": "greeting"}],
        "theme": "lecture",
    }

    before = path.read_bytes()
    invalid = client.put(
        f"/api/v1/tasks/{task_id}/review/terminology",
        headers=AUTH,
        json={"base_revision": 0, "terms": [{"src": " ", "tgt": "x", "note": ""}]},
    )
    assert invalid.status_code == 422
    schema_validator("ErrorResponse").validate(invalid.json())
    assert invalid.json()["detail"]["code"] == "REVIEW_INVALID"
    assert path.read_bytes() == before

    stale = client.put(
        f"/api/v1/tasks/{task_id}/review/terminology",
        headers=AUTH,
        json={"base_revision": 9, "terms": []},
    )
    assert stale.status_code == 409
    assert stale.json()["detail"]["code"] == "REMOTE_STATE_CONFLICT"
    assert stale.json()["detail"]["extra"] == {"revision": 0, "kind": "terminology"}
    assert path.read_bytes() == before

    updated_terms = [
        {"src": "Hello", "tgt": "你好世界", "note": "rewritten"},
        {"src": "Second", "tgt": "第二", "note": ""},
    ]
    saved = client.put(
        f"/api/v1/tasks/{task_id}/review/terminology",
        headers=AUTH,
        json={"base_revision": 0, "terms": updated_terms},
    )
    assert saved.status_code == 200, saved.text
    assert saved.json()["base_revision"] == 1
    assert saved.json()["terms"] == updated_terms
    assert saved.json()["theme"] == "lecture"
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk["terms"] == updated_terms
    assert on_disk["keep_me"] == {"nested": True}
    assert on_disk["theme"] == "lecture"
    if os.name != "nt":
        assert os.stat(path).st_mode & 0o777 == 0o600
    assert not list(path.parent.glob(".*.tmp"))

    again = client.get(f"/api/v1/tasks/{task_id}/review/terminology", headers=AUTH)
    assert again.json()["base_revision"] == 1

    # External edit changes the digest, so the old base_revision is rejected.
    on_disk["terms"].append({"src": "External", "tgt": "外部", "note": ""})
    path.write_text(json.dumps(on_disk, ensure_ascii=False), encoding="utf-8")
    observed = client.get(f"/api/v1/tasks/{task_id}/review/terminology", headers=AUTH)
    assert observed.json()["base_revision"] == 2
    stale_external = client.put(
        f"/api/v1/tasks/{task_id}/review/terminology",
        headers=AUTH,
        json={"base_revision": 1, "terms": updated_terms},
    )
    assert stale_external.status_code == 409
    assert stale_external.json()["detail"]["extra"]["revision"] == 2

    path.write_text("{broken", encoding="utf-8")
    corrupt_get = client.get(
        f"/api/v1/tasks/{task_id}/review/terminology", headers=AUTH
    )
    assert corrupt_get.status_code == 409
    assert corrupt_get.json()["detail"]["code"] == "CHECKPOINT_INVALID"
    corrupt_put = client.put(
        f"/api/v1/tasks/{task_id}/review/terminology",
        headers=AUTH,
        json={"base_revision": 0, "terms": []},
    )
    assert corrupt_put.status_code == 409

    outside = tmp_path / "outside.json"
    outside.write_text('{"terms": []}', encoding="utf-8")
    path.unlink()
    path.symlink_to(outside)
    symlink_get = client.get(
        f"/api/v1/tasks/{task_id}/review/terminology", headers=AUTH
    )
    symlink_put = client.put(
        f"/api/v1/tasks/{task_id}/review/terminology",
        headers=AUTH,
        json={"base_revision": 0, "terms": []},
    )
    assert symlink_get.status_code == 409
    assert symlink_put.status_code == 409
    assert outside.read_text(encoding="utf-8") == '{"terms": []}'


def test_translation_review_paging_filter_validation_and_atomic_write(
    tmp_path: Path,
) -> None:
    app = make_app(tmp_path)
    client = make_client(app)
    task_id = create_task(client)
    task_dir = _task_dir(app, task_id)
    missing = client.get(f"/api/v1/tasks/{task_id}/review/translation", headers=AUTH)
    assert missing.status_code == 409
    assert missing.json()["detail"]["code"] == "CHECKPOINT_INVALID"

    path = _seed_translation(
        task_dir,
        [("Hello world", "你好世界", "keep1"), ("Second line", "第二行", "keep2"), ("Third", "", "keep3")],
    )
    got = client.get(f"/api/v1/tasks/{task_id}/review/translation", headers=AUTH)
    assert got.status_code == 200, got.text
    body = got.json()
    assert body["kind"] == "translation"
    assert body["base_revision"] == 0
    assert body["total"] == 3
    assert body["limit"] == 50
    assert body["offset"] == 0
    assert body["items"] == [
        {"Source": "Hello world", "Translation": "你好世界"},
        {"Source": "Second line", "Translation": "第二行"},
        {"Source": "Third", "Translation": ""},
    ]
    page = client.get(
        f"/api/v1/tasks/{task_id}/review/translation?limit=1&offset=1",
        headers=AUTH,
    ).json()
    assert page["items"] == [{"Source": "Second line", "Translation": "第二行"}]
    assert page["total"] == 3 and page["limit"] == 1 and page["offset"] == 1
    empty = client.get(
        f"/api/v1/tasks/{task_id}/review/translation?limit=0", headers=AUTH
    ).json()
    assert empty["items"] == [] and empty["total"] == 3
    filtered = client.get(
        f"/api/v1/tasks/{task_id}/review/translation?q=WORLD", headers=AUTH
    ).json()
    assert filtered["total"] == 1
    assert filtered["items"][0]["Source"] == "Hello world"
    translated_filter = client.get(
        f"/api/v1/tasks/{task_id}/review/translation?q=第二", headers=AUTH
    ).json()
    assert translated_filter["total"] == 1
    assert translated_filter["items"][0]["Source"] == "Second line"

    before = path.read_bytes()
    invalid_cases = [
        (
            {"base_revision": 0, "items": [{"Source": "Hello world", "Translation": "x"}]},
            "REVIEW_INVALID",
        ),
        (
            {
                "base_revision": 0,
                "items": [
                    {"Source": "Hello WORLD", "Translation": "x"},
                    {"Source": "Second line", "Translation": "y"},
                    {"Source": "Third", "Translation": ""},
                ],
            },
            "REVIEW_INVALID",
        ),
        (
            {
                "base_revision": 0,
                "items": [
                    {"Source": "Hello world", "Translation": ""},
                    {"Source": "Second line", "Translation": "y"},
                    {"Source": "Third", "Translation": ""},
                ],
            },
            "REVIEW_INVALID",
        ),
        (
            {
                "base_revision": 0,
                "items": [
                    {"Source": "Hello world", "Translation": "x" * 40000},
                    {"Source": "Second line", "Translation": "y"},
                    {"Source": "Third", "Translation": ""},
                ],
            },
            "REVIEW_INVALID",
        ),
        (
            {
                "base_revision": 0,
                "items": [
                    {"Source": "Hello world", "Translation": "x", "Unknown": 1},
                    {"Source": "Second line", "Translation": "y"},
                    {"Source": "Third", "Translation": ""},
                ],
            },
            "CAPABILITY_NOT_SUPPORTED",
        ),
        (
            {"base_revision": 7, "items": [
                {"Source": "Hello world", "Translation": "x"},
                {"Source": "Second line", "Translation": "y"},
                {"Source": "Third", "Translation": ""},
            ]},
            "REMOTE_STATE_CONFLICT",
        ),
    ]
    for payload, code in invalid_cases:
        response = client.put(
            f"/api/v1/tasks/{task_id}/review/translation", headers=AUTH, json=payload
        )
        assert response.status_code in {409, 422}, (payload, response.text)
        assert response.json()["detail"]["code"] == code, (payload, response.text)
    assert path.read_bytes() == before

    new_items = [
        {"Source": "Hello world", "Translation": "你好，世界"},
        {"Source": "Second line", "Translation": "第二行"},
        {"Source": "Third", "Translation": "第三"},
    ]
    saved = client.put(
        f"/api/v1/tasks/{task_id}/review/translation",
        headers=AUTH,
        json={"base_revision": 0, "items": new_items},
    )
    assert saved.status_code == 200, saved.text
    assert saved.json()["base_revision"] == 1
    assert saved.json()["total"] == 3
    assert saved.json()["items"] == new_items

    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True)
    rows = list(workbook.active.iter_rows(values_only=True))
    workbook.close()
    assert rows[0] == ("Source", "Translation", "Extra")
    assert rows[1] == ("Hello world", "你好，世界", "keep1")
    assert rows[2] == ("Second line", "第二行", "keep2")
    assert rows[3] == ("Third", "第三", "keep3")
    if os.name != "nt":
        assert os.stat(path).st_mode & 0o777 == 0o600
    assert not list(path.parent.glob(".*.tmp"))

    again = client.get(f"/api/v1/tasks/{task_id}/review/translation", headers=AUTH).json()
    assert again["base_revision"] == 1
    assert again["items"] == new_items

    # External workbook edit bumps the revision and invalidates stale saves.
    workbook = load_workbook(path)
    workbook.active["B2"] = "外部修改"
    workbook.save(path)
    workbook.close()
    observed = client.get(
        f"/api/v1/tasks/{task_id}/review/translation", headers=AUTH
    ).json()
    assert observed["base_revision"] == 2
    assert observed["items"][0]["Translation"] == "外部修改"
    stale_external = client.put(
        f"/api/v1/tasks/{task_id}/review/translation",
        headers=AUTH,
        json={"base_revision": 1, "items": new_items},
    )
    assert stale_external.status_code == 409
    assert stale_external.json()["detail"]["extra"]["revision"] == 2

    path.write_bytes(b"not an xlsx")
    assert (
        client.get(f"/api/v1/tasks/{task_id}/review/translation", headers=AUTH).status_code
        == 409
    )
    assert (
        client.put(
            f"/api/v1/tasks/{task_id}/review/translation",
            headers=AUTH,
            json={"base_revision": 0, "items": []},
        ).status_code
        == 409
    )


def _wait(client, task_id: str, predicate, timeout: float = 180.0) -> dict:
    deadline = time.monotonic() + timeout
    last: dict = {}
    while time.monotonic() < deadline:
        response = client.get(f"/api/v1/tasks/{task_id}", headers=AUTH)
        assert response.status_code == 200, response.text
        last = response.json()
        if predicate(last):
            return last
        time.sleep(0.05)
    raise AssertionError(f"task did not reach the expected state: {last}")


def _run_payload() -> dict:
    payload = {
        "run_attempt_id": str(uuid.uuid4()),
        "request_hash": "0" * 64,
        "stage": "subtitles",
        "dubbing": False,
        "from_scratch": False,
        "config_patch": {},
    }
    payload["request_hash"] = schemas.compute_request_hash(
        payload, schemas.RunTaskRequest
    )
    return payload


def test_real_pipeline_review_checkpoints_end_to_end(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    client = make_client(app)
    app.state.task_executor.worker_module = "tests.test_vl_server._real_review_worker"
    task_id = create_task(
        client,
        config_override={
            "pause_before_translate": True,
            "pause_after_translate": True,
        },
    )
    upload_bytes(client, task_id, filename="demo.srt", kind="subtitle", data=SRT)
    started = client.post(
        f"/api/v1/tasks/{task_id}/run", json=_run_payload(), headers=AUTH
    )
    assert started.status_code == 202, started.text

    paused_term = _wait(
        client,
        task_id,
        lambda item: item["state"] == "paused"
        and item["pause_state"] == "review"
        and item["pause_kind"] == "terminology",
    )
    assert paused_term["step"] is not None
    terminology = client.get(
        f"/api/v1/tasks/{task_id}/review/terminology", headers=AUTH
    )
    assert terminology.status_code == 200, terminology.text
    term_body = terminology.json()
    assert any(term["src"] == "Hello" for term in term_body["terms"])
    saved_terms = client.put(
        f"/api/v1/tasks/{task_id}/review/terminology",
        headers=AUTH,
        json={
            "base_revision": term_body["base_revision"],
            "terms": [
                {"src": "Hello", "tgt": "你好世界", "note": "edited"},
                {"src": "Second", "tgt": "第二", "note": "ordinal"},
            ],
        },
    )
    assert saved_terms.status_code == 200, saved_terms.text
    resumed = client.post(f"/api/v1/tasks/{task_id}/resume", headers=AUTH)
    assert resumed.status_code == 200, resumed.text

    paused_trans = _wait(
        client,
        task_id,
        lambda item: item["state"] == "paused"
        and item["pause_state"] == "review"
        and item["pause_kind"] == "translation",
    )
    assert paused_trans["step"] is not None
    translation = client.get(
        f"/api/v1/tasks/{task_id}/review/translation", headers=AUTH
    )
    assert translation.status_code == 200, translation.text
    trans_body = translation.json()
    assert trans_body["total"] == 2
    assert trans_body["items"] == [
        {"Source": "Hello world", "Translation": "译文1"},
        {"Source": "Second line", "Translation": "译文2"},
    ]
    trans_path = _task_dir(app, task_id) / "output/log/translation_results.xlsx"
    before = trans_path.read_bytes()
    invalid = client.put(
        f"/api/v1/tasks/{task_id}/review/translation",
        headers=AUTH,
        json={
            "base_revision": trans_body["base_revision"],
            "items": [{"Source": "Hello world", "Translation": ""}],
        },
    )
    assert invalid.status_code == 422
    assert trans_path.read_bytes() == before

    saved_translation = client.put(
        f"/api/v1/tasks/{task_id}/review/translation",
        headers=AUTH,
        json={
            "base_revision": trans_body["base_revision"],
            "items": [
                {"Source": "Hello world", "Translation": "你好世界"},
                {"Source": "Second line", "Translation": "第二行"},
            ],
        },
    )
    assert saved_translation.status_code == 200, saved_translation.text
    resumed_again = client.post(f"/api/v1/tasks/{task_id}/resume", headers=AUTH)
    assert resumed_again.status_code == 200, resumed_again.text

    completed = _wait(
        client, task_id, lambda item: item["state"] in {"completed", "error"}
    )
    assert completed["state"] == "completed", completed
    task_dir = _task_dir(app, task_id)
    trans_srt = (task_dir / "output/trans.srt").read_text(encoding="utf-8")
    assert "你好世界" in trans_srt
    assert "第二行" in trans_srt
    assert (task_dir / "output/src.srt").is_file()
    review_state = json.loads(
        (task_dir / "checkpoints/review_state.json").read_text(encoding="utf-8")
    )
    assert review_state["terminology_confirmed"] is True
    assert review_state["translation_confirmed"] is True
    assert review_state["active_checkpoint"] is None
    frames = app.state.log_hubs.get(task_dir).frames_since()
    checkpoint_kinds = {
        frame["data"].get("kind")
        for frame in frames
        if frame["event"] == "checkpoint"
    }
    assert {"terminology", "translation"} <= checkpoint_kinds
    assert frames[-1]["event"] == "end"
    assert frames[-1]["data"]["final_state"] == "completed"
