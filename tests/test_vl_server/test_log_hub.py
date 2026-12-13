"""T0-5 event log: UTF-8, redaction, replay, sequence and end barrier."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from vl_server.log_hub import AttemptEnded, LogHub


def test_utf8_ansi_cr_secret_redaction_and_snapshot(tmp_path: Path) -> None:
    hub = LogHub(tmp_path, secrets=("SECRET-XYZ",))
    hub.feed_terminal(b"\x1b[31mHello \xe4\xb8", run_attempt_id="a1")
    hub.feed_terminal(b"\xad\xe6\x96\x87\rSECRET-XYZ\x1b[0m", run_attempt_id="a1")
    hub.flush_decoder(run_attempt_id="a1")
    text = "".join(frame["data"]["chunk"] for frame in hub.frames_since())
    assert "\x1b[31m" in text
    assert "\r" in text
    assert "中文" in text
    assert "SECRET-XYZ" not in text

    snapshot = hub.snapshot(last_event_id=2, task={"status": "active"})
    assert snapshot["event"] == "snapshot"
    assert snapshot["data"]["seq"] == 2
    assert snapshot["data"]["replay_from_seq"] == 3
    assert snapshot["data"]["latest_seq"] == hub.latest_seq
    assert snapshot["event"] not in {frame["event"] for frame in hub.frames_since()}
    assert len(hub.frames_since(last_event_id=2)) == 1


def test_last_event_id_wins_over_since_seq_and_numeric_seq_matches_data(
    tmp_path: Path,
) -> None:
    hub = LogHub(tmp_path)
    hub.append("status", {"state": "running"})
    hub.append("status", {"state": "paused"})
    by_last = hub.frames_since(last_event_id=1, since_seq=0)
    assert [frame["seq"] for frame in by_last] == [2]
    by_since = hub.frames_since(since_seq=1)
    assert [frame["seq"] for frame in by_since] == [2]
    for frame in hub.frames_since():
        assert frame["data"]["seq"] == frame["seq"]


def test_reload_continues_seq_and_discards_truncated_tail(tmp_path: Path) -> None:
    hub = LogHub(tmp_path)
    hub.append("terminal", {"chunk": "one"}, run_attempt_id="a1")
    hub.append("status", {"state": "running"}, run_attempt_id="a1")
    with (tmp_path / "events.ndjson").open("ab") as handle:
        handle.write(b'{"seq": 99, "event": "terminal", "data": {"chunk"')
    reloaded = LogHub(tmp_path)
    assert reloaded.latest_seq == 2
    assert [frame["seq"] for frame in reloaded.frames_since()] == [1, 2]
    appended = reloaded.append("terminal", {"chunk": "three"}, run_attempt_id="a1")
    assert appended.seq == 3
    raw = (tmp_path / "events.ndjson").read_text(encoding="utf-8")
    assert '"seq": 99' not in raw
    assert all(line.startswith("{") and line.endswith("}") for line in raw.splitlines())


def test_ring_eviction_replays_every_frame_from_disk(tmp_path: Path) -> None:
    hub = LogHub(tmp_path, max_frames=1, max_bytes=200)
    for index in range(6):
        hub.append("terminal", {"chunk": str(index)})
    frames = hub.frames_since(since_seq=0)
    assert [frame["seq"] for frame in frames] == list(range(1, 7))
    assert len(hub._frames) <= 1


def test_end_is_last_and_blocks_late_events_for_the_same_attempt(tmp_path: Path) -> None:
    hub = LogHub(tmp_path)
    hub.append("step", {"step_id": "transcribe"}, run_attempt_id="a1")
    hub.append("terminal", {"chunk": "tail"}, run_attempt_id="a1")
    end = hub.end_attempt("a1", "completed")
    assert end.event == "end"
    assert end.data["final_state"] == "completed"
    with pytest.raises(AttemptEnded):
        hub.append("terminal", {"chunk": "late"}, run_attempt_id="a1")
    assert hub.append("terminal", {"chunk": "next"}, run_attempt_id="a2").seq == end.seq + 1
    frames = hub.frames_since()
    a1_frames = [frame for frame in frames if frame["data"].get("run_attempt_id") == "a1"]
    assert a1_frames[-1]["event"] == "end"
    assert [frame["seq"] for frame in frames] == sorted(frame["seq"] for frame in frames)
    reloaded = LogHub(tmp_path)
    assert reloaded.latest_seq == end.seq + 1
    with pytest.raises(AttemptEnded):
        reloaded.append("terminal", {"chunk": "late"}, run_attempt_id="a1")


def test_log_is_fsynced_before_subscribers_run(tmp_path: Path) -> None:
    hub = LogHub(tmp_path)
    seen: list[tuple[int, str]] = []

    def subscriber(frame) -> None:
        disk = (tmp_path / "events.ndjson").read_text(encoding="utf-8").splitlines()
        seen.append((frame.seq, disk[-1]))

    hub.add_subscriber(subscriber)
    frame = hub.append("status", {"state": "running"})
    assert seen
    assert json.loads(seen[0][1])["seq"] == frame.seq


def test_r23_first_partial_line_is_truncated_then_clean_seq_one(tmp_path: Path) -> None:
    path = tmp_path / "events.ndjson"
    path.write_bytes(b'{"seq":1,"event":"terminal","data":{"chunk":"half')
    hub = LogHub(tmp_path)
    assert path.read_bytes() == b""
    frame = hub.append("terminal", {"chunk": "clean"}, run_attempt_id="a1")
    assert frame.seq == 1
    reloaded = LogHub(tmp_path)
    assert reloaded.latest_seq == 1
    assert [item["data"]["chunk"] for item in reloaded.frames_since()] == ["clean"]


def test_r24_concurrent_broadcast_is_strictly_increasing(tmp_path: Path) -> None:
    hub = LogHub(tmp_path, max_frames=2)
    seen: list[int] = []
    lock = threading.Lock()

    def subscriber(frame) -> None:
        time.sleep(0.0005)
        with lock:
            seen.append(frame.seq)

    hub.add_subscriber(subscriber)

    def writer(prefix: str) -> None:
        for index in range(50):
            hub.append("terminal", {"chunk": f"{prefix}-{index}"})

    threads = [threading.Thread(target=writer, args=(name,)) for name in ("a", "b")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(20)
    hub.end_attempt("a1", "completed")
    assert seen == list(range(1, 102))
    assert all(frame["event"] == "terminal" for frame in hub.frames_since()[:100])
    assert hub.frames_since()[-1]["event"] == "end"


def test_r25_replay_has_no_gap_and_memory_is_bounded(tmp_path: Path) -> None:
    hub = LogHub(tmp_path, max_frames=2, max_bytes=500)
    for index in range(10):
        hub.append("terminal", {"chunk": str(index)})
    frames = hub.frames_since(since_seq=0)
    assert [frame["seq"] for frame in frames] == list(range(1, 11))
    assert len(hub._frames) <= 2


def test_s6_s7_longest_prefix_secret_and_snapshot_redaction(tmp_path: Path) -> None:
    hub = LogHub(
        tmp_path,
        secrets=("sk-proj-SUPERSECRET123", "sk-proj"),
    )
    hub.feed_terminal(b"Authorization: sk-proj", run_attempt_id="a1")
    hub.feed_terminal(b"-SUPERSECRET123\n", run_attempt_id="a1")
    hub.flush_decoder(run_attempt_id="a1")
    text = "".join(
        frame["data"]["chunk"] for frame in hub.frames_since() if frame["event"] == "terminal"
    )
    assert "SUPERSECRET123" not in text
    assert "***" in text
    assert (tmp_path / "events.ndjson").stat().st_mode & 0o777 == 0o600
    snapshot = hub.snapshot(task={"token": "sk-proj-SUPERSECRET123"})
    assert "SUPERSECRET123" not in json.dumps(snapshot)


def test_r26_all_persisted_events_match_the_schema(tmp_path: Path) -> None:
    from vl_server import schemas

    hub = LogHub(tmp_path)
    hub.append("terminal", {"chunk": "x"}, run_attempt_id="a1")
    hub.append(
        "step",
        {
            "step_index": 0,
            "total_steps": 1,
            "label": "step",
            "progress": 0.0,
            "stage": "transcribe",
        },
        run_attempt_id="a1",
    )
    hub.append(
        "checkpoint",
        {"kind": "published", "message": "ok"},
        run_attempt_id="a1",
    )
    hub.append(
        "status",
        {
            "state": "running",
            "active": True,
            "remote_revision": 1,
            "pause_state": "none",
            "progress": 0.0,
            "error": None,
            "artifacts": [],
        },
        run_attempt_id="a1",
    )
    hub.end_attempt("a1", "completed")
    lines = (tmp_path / "events.ndjson").read_text(encoding="utf-8").splitlines()
    for line in lines:
        schemas.ContentEventRecord.model_validate(json.loads(line))


def test_r26_all_events_have_positive_ts_and_attempt_across_attempts(
    tmp_path: Path,
) -> None:
    from vl_server import schemas

    hub = LogHub(tmp_path)
    hub.append("terminal", {"chunk": "a1"}, run_attempt_id="a1")
    hub.append(
        "step",
        {
            "step_index": 0,
            "total_steps": 1,
            "label": "s",
            "progress": 0.0,
            "stage": "transcribe",
        },
        run_attempt_id="a1",
    )
    hub.append("checkpoint", {"kind": "published", "message": "ok"}, run_attempt_id="a1")
    hub.append(
        "status",
        {
            "state": "running",
            "active": True,
            "remote_revision": 1,
            "pause_state": "none",
            "progress": 0.0,
            "error": None,
            "artifacts": [],
        },
        run_attempt_id="a1",
    )
    hub.end_attempt("a1", "completed")
    hub.append("terminal", {"chunk": "a2"}, run_attempt_id="a2")
    rows = [
        json.loads(line)
        for line in (tmp_path / "events.ndjson").read_text(encoding="utf-8").splitlines()
    ]
    for row in rows:
        schemas.ContentEventRecord.model_validate(row)
        assert isinstance(row["data"]["ts"], float) and row["data"]["ts"] > 0
        assert isinstance(row["data"]["run_attempt_id"], str)
        assert row["data"]["run_attempt_id"] in {"a1", "a2"}
    assert rows[0]["data"]["run_attempt_id"] == "a1"
    assert rows[-1]["data"]["run_attempt_id"] == "a2"


def test_s9_r27_large_replay_is_streaming_and_supports_limit(tmp_path: Path) -> None:
    hub = LogHub(tmp_path, max_frames=10, max_bytes=4000)
    for index in range(5000):
        hub.append("terminal", {"chunk": str(index)})
    frames = hub.frames_since(since_seq=0)
    assert len(frames) == 5000
    assert [frame["seq"] for frame in frames] == list(range(1, 5001))
    limited = hub.frames_since(since_seq=100, limit=50)
    assert len(limited) == 50
    assert limited[0]["seq"] == 101 and limited[-1]["seq"] == 150
    assert len(hub._frames) <= 10
    # The implementation source no longer holds a history-sized `seen` set.
    source = Path(__file__).resolve().parents[2] / "vl_server/log_hub.py"
    assert "seen: set[int]" not in source.read_text(encoding="utf-8")
