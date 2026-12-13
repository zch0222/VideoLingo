"""T0-5 checkpoint recovery: the real transcribe plan and a corrupted Excel."""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import stat
import subprocess
import sys
import wave
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("openpyxl")

from vl_server import compat  # noqa: E402
from vl_server.checkpoint_service import (  # noqa: E402
    CheckpointError,
    CheckpointInvalidError,
    CheckpointService,
    CorruptOutputError,
)

from ._pipeline_harness import REPO, make_workspace, service_kwargs  # noqa: E402


def _run_real_plan(
    task_dir: Path, result_path: Path, *, recover: bool = True, expect_success: bool = True
) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.test_vl_server._real_pipeline_runner",
            json.dumps(
                {
                    "task_dir": str(task_dir),
                    "result": str(result_path),
                    "recover": recover,
                }
            ),
        ],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if proc.returncode != 0:
        (result_path.with_suffix(".stderr.log")).write_text(
            proc.stdout + "\n---STDERR---\n" + proc.stderr,
            encoding="utf-8",
        )
    if expect_success:
        assert proc.returncode == 0, proc.stdout + proc.stderr
    return json.loads(result_path.read_text(encoding="utf-8"))


def _valid_cleaned_chunks(path: Path) -> None:
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = list(workbook.active.iter_rows(values_only=True))
    finally:
        workbook.close()
    assert rows[0][:3] == ("text", "start", "end")
    assert len([row for row in rows[1:] if any(value is not None for value in row)]) == 4


def test_native_check_file_exists_skips_truncated_excel(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path, corrupt_excel=True)
    cleaned = task_dir / "output/log/cleaned_chunks.xlsx"
    script = f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(REPO)!r})
from core.utils.decorator import check_file_exists
called = []
@check_file_exists({str(cleaned)!r})
def real_step():
    called.append(True)
real_step()
print('called', len(called))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=task_dir,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().endswith("called 0")
    assert cleaned.read_bytes() == b"not a zip archive"


def test_half_written_excel_is_quarantined_and_real_pipeline_recovers(
    tmp_path: Path,
) -> None:
    task_dir = make_workspace(tmp_path, corrupt_excel=True)
    keep = task_dir / "output/log/valid_upstream.txt"
    keep.write_text("keep me", encoding="utf-8")
    service = CheckpointService(**service_kwargs(task_dir))
    prepared = service.prepare()
    assert prepared.start_index == 0
    assert prepared.recovery_id
    assert "output/log/cleaned_chunks.xlsx" in prepared.quarantined
    assert not (task_dir / "output/log/cleaned_chunks.xlsx").exists()
    quarantine = task_dir / "checkpoints/quarantine" / prepared.recovery_id
    assert (quarantine / "output/log/cleaned_chunks.xlsx").read_bytes() == b"not a zip archive"
    assert (quarantine / "manifest.json").exists()
    assert keep.read_text(encoding="utf-8") == "keep me"

    result = _run_real_plan(task_dir, tmp_path / "result.json")
    assert result["state"] == "completed", result
    _valid_cleaned_chunks(task_dir / "output/log/cleaned_chunks.xlsx")
    srt = (task_dir / "output/src.srt").read_text(encoding="utf-8")
    assert "Hello world" in srt and "Second line" in srt
    transcribe_manifest = json.loads(
        (task_dir / "checkpoints/transcribe.json").read_text(encoding="utf-8")
    )
    gen_manifest = json.loads(
        (task_dir / "checkpoints/gen_source_subtitles.json").read_text(
            encoding="utf-8"
        )
    )
    assert transcribe_manifest["run_attempt_id"] == "attempt-real"
    assert any(
        item["path"] == "output/log/cleaned_chunks.xlsx"
        for item in transcribe_manifest["outputs"]
    )
    assert gen_manifest["outputs"][0]["path"] == "output/src.srt"
    assert keep.read_text(encoding="utf-8") == "keep me"


def test_crash_window_adopts_valid_outputs_without_manifest(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path)
    result = _run_real_plan(task_dir, tmp_path / "result.json")
    assert result["state"] == "completed", result
    manifest = task_dir / "checkpoints/gen_source_subtitles.json"
    assert manifest.exists()
    manifest.unlink()
    service = CheckpointService(**service_kwargs(task_dir, run_attempt_id="attempt-adopt"))
    prepared = service.prepare()
    assert prepared.start_index == len(service.steps)
    assert "gen_source_subtitles" in prepared.adopted
    adopted = json.loads(manifest.read_text(encoding="utf-8"))
    assert adopted["run_attempt_id"] == "attempt-adopt"
    assert adopted["outputs"][0]["sha256"]


def test_input_or_config_change_quarantines_step_and_downstream(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path)
    result = _run_real_plan(task_dir, tmp_path / "result.json")
    assert result["state"] == "completed", result
    keep = task_dir / "output/log/valid_upstream.txt"
    keep.write_text("keep", encoding="utf-8")
    subtitle = task_dir / "output/input/demo.srt"
    subtitle.write_text(
        subtitle.read_text(encoding="utf-8") + "\n3\n00:00:02,000 --> 00:00:03,000\nChanged\n\n",
        encoding="utf-8",
    )
    service = CheckpointService(**service_kwargs(task_dir, run_attempt_id="attempt-change"))
    prepared = service.prepare()
    assert prepared.start_index == 0
    assert prepared.recovery_id
    assert not (task_dir / "output/src.srt").exists()
    assert not (task_dir / "output/log/cleaned_chunks.xlsx").exists()
    assert keep.read_text(encoding="utf-8") == "keep"


def test_missing_validator_is_checkpoint_invalid(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path)
    service = CheckpointService(**service_kwargs(task_dir))
    unknown = task_dir / "output/log/unknown.bin"
    unknown.write_bytes(b"data")
    with pytest.raises(CheckpointError) as caught:
        service.validate_path(unknown, service.steps[0])
    assert caught.value.code == "CHECKPOINT_INVALID"

    step = dataclasses.replace(
        service.steps[0],
        required_outputs=("output/log/unknown.bin",),
        validator="",
    )
    with pytest.raises(CheckpointError):
        service.validate_step(step)


def test_json_cache_and_media_validators_reject_unverifiable_content(
    tmp_path: Path,
) -> None:
    task_dir = make_workspace(tmp_path)
    service = CheckpointService(**service_kwargs(task_dir))
    cache = task_dir / "output/gpt_log/default.json"
    cache.parent.mkdir(parents=True)
    cache.write_text(
        json.dumps(
            [
                {
                    "model": "m",
                    "prompt": "p",
                    "resp_content": "{}",
                    "resp_type": "json",
                    "resp": {},
                    "message": None,
                }
            ]
        ),
        encoding="utf-8",
    )
    service.validate_path(cache, service.steps[0])
    cache.write_text('[{"prompt": ""}]', encoding="utf-8")
    with pytest.raises(CheckpointError):
        service.validate_path(cache, service.steps[0])
    media = task_dir / "output/audio/raw.mp3"
    media.parent.mkdir(parents=True, exist_ok=True)
    media.write_bytes(b"not media")
    with pytest.raises(CheckpointError) as caught:
        service.validate_path(media, service.steps[0])
    assert caught.value.code == "CHECKPOINT_INVALID"


def test_manifest_is_not_trusted_when_disk_content_changes(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path)
    result = _run_real_plan(task_dir, tmp_path / "result.json")
    assert result["state"] == "completed", result
    srt = task_dir / "output/src.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nTampered\n\n", encoding="utf-8")
    service = CheckpointService(**service_kwargs(task_dir, run_attempt_id="attempt-recheck"))
    prepared = service.prepare()
    assert prepared.start_index == 2
    assert prepared.recovery_id
    assert not srt.exists()
    assert (task_dir / "checkpoints/gen_source_subtitles.json").exists() is False


def _write_tts(path: Path, *, mutated: bool = False, lines: tuple[str, ...] = ("Hello", "world")) -> None:
    from openpyxl import Workbook

    path.parent.mkdir(parents=True, exist_ok=True)
    workbook = Workbook()
    sheet = workbook.active
    header = ["number", "start_time", "end_time", "duration", "text", "origin", "cut_off", "lines"]
    if mutated:
        header += ["real_dur", "new_sub_times"]
    sheet.append(header)
    sheet.append(
        [
            "1",
            "00:00:00.000",
            "00:00:01.000",
            1.0,
            "Hello world",
            "Hello world",
            1,
            str(list(lines)),
            *([1.0, str([[0.0, 0.5], [0.5, 1.0]])] if mutated else []),
        ]
    )
    workbook.save(path)


def _write_wav(path: Path, *, seconds: float = 0.1, truncate_data: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(8000)
        handle.writeframes(b"\x00\x00" * int(8000 * seconds))
    if truncate_data:
        data = path.read_bytes()
        path.write_bytes(data[:-32])


def _media_service(task_dir: Path, config: dict | None = None) -> CheckpointService:
    kwargs = service_kwargs(task_dir)
    if config is not None:
        kwargs["config"] = {**kwargs["config"], **config}
    return CheckpointService(**kwargs)


def _fake_step(step, **changes):
    return dataclasses.replace(step, **changes)


def test_s1_manifest_permissions_and_hashed_config_dependencies(
    tmp_path: Path,
) -> None:
    task_dir = make_workspace(tmp_path)
    service = _media_service(
        task_dir,
        {
            "tts_method": "openai_tts",
            "api": {"key": "API-SECRET", "model": "m"},
            "openai_tts": {"api_key": "OPENAI-SECRET", "voice": "v"},
            "fish_audio": {"api_key": "FISH-SECRET"},
            "whisper": {"language": "en", "detected_language": "fr", "mai_region": "eastus"},
        },
    )
    manifest = service.publish(service.steps[0])
    assert manifest["dependencies"]["config_digest"]
    assert stat.S_IMODE((task_dir / "checkpoints").stat().st_mode) == 0o700
    path = task_dir / "checkpoints/transcribe.json"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    text = path.read_text(encoding="utf-8")
    assert "API-SECRET" not in text and "OPENAI-SECRET" not in text
    assert "FISH-SECRET" not in text and "detected_language" not in text

    step = service._global_specs()["gen_audio"]
    digest = service.dependency_digest(step)
    encoded = json.dumps(digest)
    assert "OPENAI-SECRET" not in encoded and "FISH-SECRET" not in encoded
    assert "openai_tts.api_key" in digest["config"]
    assert "fish_audio.api_key" not in digest["config"]
    changed = service.config
    changed["fish_audio"] = {"api_key": "OTHER-FISH"}
    service.refresh_config(changed)
    assert service.dependency_digest(step) == digest
    changed["openai_tts"] = {"api_key": "CHANGED", "voice": "v"}
    service.refresh_config(changed)
    assert service.dependency_digest(step) != digest


def test_s2_symlink_escape_is_fatal_and_workspace_is_untouched(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path)
    outside = tmp_path / "outside.srt"
    outside.write_text("outside", encoding="utf-8")
    link = task_dir / "output/src.srt"
    link.symlink_to(outside)
    service = CheckpointService(**service_kwargs(task_dir))
    with pytest.raises(CheckpointInvalidError):
        service.prepare()
    assert link.is_symlink()
    assert outside.read_text(encoding="utf-8") == "outside"
    assert not list((task_dir / "checkpoints").glob("*.json"))


def test_s2_internal_symlink_is_fatal_without_moving_config(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path)
    link = task_dir / "output/src.srt"
    link.symlink_to("../config.yaml")
    service = CheckpointService(**service_kwargs(task_dir))
    with pytest.raises(CheckpointInvalidError):
        service.prepare()
    assert link.is_symlink()
    assert (task_dir / "config.yaml").exists()
    assert not (task_dir / "checkpoints/quarantine").exists()


def test_s2_directory_symlink_is_fatal(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path)
    cache = task_dir / "output/gpt_log"
    cache.mkdir(parents=True)
    outside = tmp_path / "outside.json"
    outside.write_text("[]", encoding="utf-8")
    (cache / "link.json").symlink_to(outside)
    service = CheckpointService(**service_kwargs(task_dir))
    fake = _fake_step(
        service.steps[0],
        required_outputs=("output/gpt_log",),
        optional_outputs=(),
        validator="json:gpt_log",
        validators=(),
        input_deps=(),
        config_deps=(),
        conditional_outputs=(),
        done_marker=None,
        alignment=(),
        cleanup_paths=(),
    )
    service.steps = [fake]
    service._index = {fake.step_id: 0}
    with pytest.raises(CheckpointInvalidError):
        service.prepare()
    assert (cache / "link.json").is_symlink()


def test_s2_missing_ffprobe_is_fatal_and_does_not_quarantine(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path)
    media = task_dir / "output/audio/raw.mp3"
    media.parent.mkdir(parents=True)
    media.write_bytes(b"not media")
    service = CheckpointService(**service_kwargs(task_dir))
    fake = _fake_step(
        service.steps[0],
        required_outputs=("output/audio/raw.mp3",),
        optional_outputs=(),
        validator="media:audio",
        validators=(),
        input_deps=(),
        config_deps=(),
        conditional_outputs=(),
        done_marker=None,
        alignment=(),
        cleanup_paths=(),
    )
    service.steps = [fake]
    service._index = {fake.step_id: 0}
    original = __import__("vl_server.checkpoint_service", fromlist=["shutil"]).shutil.which
    __import__("vl_server.checkpoint_service", fromlist=["shutil"]).shutil.which = lambda name: None
    try:
        with pytest.raises(CheckpointInvalidError):
            service.prepare()
    finally:
        __import__("vl_server.checkpoint_service", fromlist=["shutil"]).shutil.which = original
    assert media.read_bytes() == b"not media"
    assert not (task_dir / "checkpoints/quarantine").exists()


def test_r1_delayed_worksheet_xml_corruption_is_recoverable(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path)
    cleaned = task_dir / "output/log/cleaned_chunks.xlsx"
    with zipfile.ZipFile(cleaned) as source:
        entries = {name: source.read(name) for name in source.namelist()}
    sheet_name = next(name for name in entries if name.startswith("xl/worksheets/sheet"))
    entries[sheet_name] = b"<worksheet><sheetData><row>"
    with zipfile.ZipFile(cleaned, "w") as target:
        for name, data in entries.items():
            target.writestr(name, data)
    service = CheckpointService(**service_kwargs(task_dir))
    prepared = service.prepare()
    assert prepared.start_index == 0
    assert prepared.recovery_id
    assert not cleaned.exists()
    assert (task_dir / "checkpoints/quarantine" / prepared.recovery_id / "output/log/cleaned_chunks.xlsx").exists()


def test_r2_initial_tts_tasks_is_rejected_for_gen_audio(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path)
    _write_tts(task_dir / "output/audio/tts_tasks.xlsx", mutated=False)
    service = CheckpointService(**service_kwargs(task_dir))
    step = service._global_specs()["gen_audio"]
    with pytest.raises(CorruptOutputError):
        service.validate_path(task_dir / "output/audio/tts_tasks.xlsx", step)


def test_r2_mutated_tts_tasks_requires_valid_new_sub_times(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path)
    path = task_dir / "output/audio/tts_tasks.xlsx"
    _write_tts(path, mutated=True)
    from openpyxl import load_workbook

    workbook = load_workbook(path)
    sheet = workbook.active
    sheet.cell(row=2, column=10, value="[]")
    workbook.save(path)
    service = CheckpointService(**service_kwargs(task_dir))
    step = service._global_specs()["gen_audio"]
    with pytest.raises(CorruptOutputError):
        service.validate_path(path, step)


def test_r3_alignment_rejects_equal_row_count_with_swapped_content(
    tmp_path: Path,
) -> None:
    task_dir = make_workspace(tmp_path)
    (task_dir / "output/log/translation_results_for_subtitles.xlsx").parent.mkdir(
        parents=True, exist_ok=True
    )
    from openpyxl import Workbook

    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["Source", "Translation"])
    sheet.append(["Hello", "Bonjour"])
    workbook.save(task_dir / "output/log/translation_results_for_subtitles.xlsx")
    (task_dir / "output/src.srt").write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nBonjour\n\n", encoding="utf-8"
    )
    service = CheckpointService(**service_kwargs(task_dir))
    step = service._global_specs()["split_subtitles"]
    with pytest.raises(CorruptOutputError) as caught:
        service._validate_alignment(step)
    assert "内容不一致" in caught.value.message


def test_r4_truncated_src_srt_is_rejected_and_quarantined(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path)
    (task_dir / "output/src.srt").write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nHello world\n\n", encoding="utf-8"
    )
    service = CheckpointService(**service_kwargs(task_dir))
    prepared = service.prepare()
    assert prepared.start_index == 2
    assert prepared.recovery_id
    assert not (task_dir / "output/src.srt").exists()


def test_r5_wav_set_requires_every_task_number_and_truncated_data(
    tmp_path: Path,
) -> None:
    task_dir = make_workspace(tmp_path)
    tts = task_dir / "output/audio/tts_tasks.xlsx"
    _write_tts(tts, mutated=False)
    from openpyxl import load_workbook

    workbook = load_workbook(tts)
    workbook.active.append(
        ["2", "00:00:01.000", "00:00:02.000", 1.0, "Second", "Second", 1, str(["Second", "line"])]
    )
    workbook.save(tts)
    service = CheckpointService(**service_kwargs(task_dir))
    (task_dir / "output/audio/refers").mkdir(parents=True)
    _write_wav(task_dir / "output/audio/refers/1.wav")
    with pytest.raises(CorruptOutputError):
        service._validate_wav_set(task_dir / "output/audio/refers", "refers")
    _write_wav(task_dir / "output/audio/refers/2.wav", truncate_data=True)
    with pytest.raises(CorruptOutputError):
        service._validate_wav_set(task_dir / "output/audio/refers", "refers")
    _write_wav(task_dir / "output/audio/refers/2.wav")
    service._validate_wav_set(task_dir / "output/audio/refers", "refers")


def _make_audio_only_mp4(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=duration=0.3",
            "-c:a",
            "aac",
            str(path),
        ],
        check=True,
    )


def _make_placeholder_mp4(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x180:d=0.1",
            "-frames:v",
            "1",
            "-an",
            "-c:v",
            "mpeg4",
            str(path),
        ],
        check=True,
    )


def test_r7_media_stream_types_and_placeholder(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path)
    service = _media_service(task_dir, {"burn_subtitles": False})
    dub_video = service._global_specs()["dub_video"]
    merge = service._global_specs()["merge_subtitles"]
    audio_only = task_dir / "output/output_dub.mp4"
    _make_audio_only_mp4(audio_only)
    with pytest.raises(CorruptOutputError):
        service._validate_media(audio_only, dub_video)
    placeholder = task_dir / "output/output_sub.mp4"
    _make_placeholder_mp4(placeholder)
    service._validate_media(placeholder, merge)
    truncated = task_dir / "output/output_sub.mp4"
    truncated.write_bytes(placeholder.read_bytes()[: 256])
    with pytest.raises(CorruptOutputError):
        service._validate_media(truncated, merge)


def test_r8_json_schemas_are_explicit(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path)
    service = CheckpointService(**service_kwargs(task_dir))
    terminology = task_dir / "output/log/terminology.json"
    terminology.parent.mkdir(parents=True, exist_ok=True)
    terminology.write_text("[]", encoding="utf-8")
    with pytest.raises(CorruptOutputError):
        service._validate_json(terminology, "terminology")
    terminology.write_text(json.dumps({"terms": [{"src": "a", "tgt": "", "note": ""}]}), encoding="utf-8")
    with pytest.raises(CorruptOutputError):
        service._validate_json(terminology, "terminology")
    terminology.write_text(
        json.dumps({"terms": [{"src": "a", "tgt": "b", "note": ""}]}), encoding="utf-8"
    )
    service._validate_json(terminology, "terminology")
    truncated = task_dir / "output/log/dub_truncated.json"
    truncated.write_text('[{"number": 1}]', encoding="utf-8")
    with pytest.raises(CorruptOutputError):
        service._validate_json(truncated, "dub_truncated")
    unknown = task_dir / "output/log/unknown.json"
    unknown.write_text("{}", encoding="utf-8")
    with pytest.raises(CheckpointInvalidError):
        service._validate_json(unknown, "json")


def _shared_service(task_dir: Path) -> CheckpointService:
    service = CheckpointService(
        task_dir=str(task_dir),
        run_attempt_id="attempt-shared",
        stage="all",
        dubbing=True,
        scenario="video",
        config=service_kwargs(task_dir)["config"],
        inputs=service_kwargs(task_dir)["inputs"],
    )
    specs = service._global_specs()
    service.steps = [specs["audio_tasks"], specs["gen_audio"]]
    service._index = {step.step_id: index for index, step in enumerate(service.steps)}
    return service


def _prepare_shared_workspace(task_dir: Path) -> tuple[CheckpointService, dict]:
    _write_tts(task_dir / "output/audio/tts_tasks.xlsx", mutated=False)
    service = _shared_service(task_dir)
    service.after_step(service.steps[0])
    snapshot = task_dir / "checkpoints/snapshots/gen_audio/tts_tasks.initial.xlsx"
    assert snapshot.exists()
    service.before_step(service.steps[1])
    _write_tts(task_dir / "output/audio/tts_tasks.xlsx", mutated=True)
    for name in ("1_0.wav", "1_1.wav"):
        _write_wav(task_dir / "output/audio/segs" / name)
    for name in ("1_0_temp.wav", "1_1_temp.wav"):
        _write_wav(task_dir / "output/audio/tmp" / name)
    service.after_step(service.steps[1])
    return service, json.loads(
        (task_dir / "checkpoints/audio_tasks.json").read_text(encoding="utf-8")
    )


def test_r9_r10_shared_snapshot_roundtrip_and_restore(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path)
    service, owner_manifest = _prepare_shared_workspace(task_dir)
    prepared = service.prepare()
    assert prepared.start_index == len(service.steps)
    assert prepared.quarantined == ()

    (task_dir / "output/audio/segs/1_0.wav").unlink()
    service2 = _shared_service(task_dir)
    prepared = service2.prepare()
    assert prepared.start_index == 1
    assert prepared.quarantined
    restored = task_dir / "output/audio/tts_tasks.xlsx"
    assert restored.exists()
    from vl_server.checkpoint_service import CheckpointService as _S

    assert _S._sha256(restored) == next(
        record["sha256"]
        for record in owner_manifest["outputs"]
        if record["path"] == "output/audio/tts_tasks.xlsx"
    )


def test_r10_missing_snapshot_falls_back_to_audio_tasks(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path)
    _service, _manifest = _prepare_shared_workspace(task_dir)
    (task_dir / "checkpoints/snapshots/gen_audio/tts_tasks.initial.xlsx").unlink()
    (task_dir / "output/audio/segs/1_0.wav").unlink()
    service = _shared_service(task_dir)
    prepared = service.prepare()
    assert prepared.start_index == 0
    assert not (task_dir / "output/audio/tts_tasks.xlsx").exists()
    assert not (
        task_dir / "checkpoints/snapshots/gen_audio/tts_tasks.initial.xlsx"
    ).exists()


def test_r11_cross_stage_invalidation_moves_markers_and_outputs(
    tmp_path: Path,
) -> None:
    task_dir = make_workspace(tmp_path)
    files = [
        "output/log/translation_results.xlsx",
        "output/audio/tts_tasks.xlsx",
        "output/.subtitle_done",
        "output/.dubbing_done",
        "output/gpt_log/default.json",
    ]
    for relative in files:
        path = task_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"{}")
    (task_dir / "checkpoints").mkdir(exist_ok=True)
    (task_dir / "checkpoints/translate.json").write_text("{}", encoding="utf-8")
    (task_dir / "checkpoints/audio_tasks.json").write_text("{}", encoding="utf-8")
    service = CheckpointService(**service_kwargs(task_dir))
    recovery_id, moved = service.quarantine(0, "input changed")
    assert recovery_id
    root = task_dir / "checkpoints/quarantine" / recovery_id
    for relative in files:
        assert not (task_dir / relative).exists(), relative
        assert (root / relative).exists(), relative
    assert not (task_dir / "checkpoints/translate.json").exists()
    assert not (task_dir / "checkpoints/audio_tasks.json").exists()
    assert set(moved) >= {relative for relative in files if "gpt_log" not in relative}


def _write_translation(task_dir: Path) -> None:
    from openpyxl import Workbook

    path = task_dir / "output/log/translation_results.xlsx"
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["Source", "Translation"])
    sheet.append(["Hello", "Bonjour"])
    workbook.save(path)
    (task_dir / "output/log/terminology.json").write_text(
        json.dumps({"terms": [{"src": "Hello", "tgt": "Bonjour", "note": ""}]}),
        encoding="utf-8",
    )


def _translate_service(task_dir: Path, **config: object) -> CheckpointService:
    kwargs = service_kwargs(task_dir)
    kwargs["config"] = {**kwargs["config"], **config}
    service = CheckpointService(**kwargs)
    step = service._global_specs()["translate"]
    service.steps = [step]
    service._index = {step.step_id: 0}
    return service


def test_r13_review_state_blocks_translation_adoption_and_preserves_terminology(
    tmp_path: Path,
) -> None:
    task_dir = make_workspace(tmp_path)
    _write_translation(task_dir)
    service = _translate_service(task_dir, pause_after_translate=True)
    service.after_step(service.steps[0])
    terminology = task_dir / "output/log/terminology.json"
    translation = task_dir / "output/log/translation_results.xlsx"
    before_term = terminology.read_bytes()
    before_trans = translation.read_bytes()
    # A valid published manifest wins over a missing/unconfirmed review_state.
    prepared = service.prepare()
    assert prepared.start_index == 1
    assert terminology.read_bytes() == before_term
    assert translation.read_bytes() == before_trans
    (task_dir / "checkpoints/translate.json").unlink()
    prepared = service.prepare()
    assert prepared.start_index == 0
    assert "审核" in prepared.reason
    assert terminology.read_bytes() == before_term
    assert translation.read_bytes() == before_trans
    service.mark_review_waiting("translation")
    service.mark_review_confirmed("translation")
    prepared = service.prepare()
    assert prepared.start_index == 1
    assert (task_dir / "checkpoints/translate.json").exists()
    assert stat.S_IMODE((task_dir / "checkpoints/review_state.json").stat().st_mode) == 0o600

    service = _translate_service(task_dir, pause_before_translate=True)
    service.clear_review_state()
    translation.unlink()
    (task_dir / "checkpoints/translate.json").unlink()
    prepared = service.prepare()
    assert prepared.start_index == 0
    assert "术语" in prepared.reason
    assert terminology.read_bytes() == before_term
    assert not translation.exists()


def test_r12_runtime_mutated_config_fields_do_not_invalidate(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path)
    service = CheckpointService(**service_kwargs(task_dir))
    step = service.steps[0]
    first = service.dependency_digest(step)
    config = json.loads(json.dumps(service.config))
    config["whisper"]["detected_language"] = "de"
    config["whisper"]["mai_region"] = "westus"
    config["sf_fish_tts"]["voice_id"] = "changed"
    config["sf_fish_tts"]["custom_name"] = "changed"
    service.refresh_config(config)
    assert service.dependency_digest(step) == first
    config["whisper"]["language"] = "fr"
    service.refresh_config(config)
    assert service.dependency_digest(step) != first


def test_r6_refer_audio_step_executes_its_wav_set_validator(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path)
    tts = task_dir / "output/audio/tts_tasks.xlsx"
    _write_tts(tts, mutated=False)
    from openpyxl import load_workbook

    workbook = load_workbook(tts)
    workbook.active.append(
        ["2", "00:00:01.000", "00:00:02.000", 1.0, "Second", "Second", 1, str(["Second"])]
    )
    workbook.save(tts)
    (task_dir / "output/audio/refers").mkdir(parents=True)
    _write_wav(task_dir / "output/audio/refers/1.wav")
    service = CheckpointService(**service_kwargs(task_dir))
    step = service._global_specs()["refer_audio"]
    with pytest.raises(CorruptOutputError):
        service.validate_step(step)


def test_real_no_recovery_leaves_corrupt_excel_and_fails(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path, corrupt_excel=True)
    result = _run_real_plan(
        task_dir,
        tmp_path / "result.json",
        recover=False,
        expect_success=False,
    )
    assert result["state"] == "error"
    assert (task_dir / "output/log/cleaned_chunks.xlsx").read_bytes() == b"not a zip archive"
    assert not (task_dir / "output/src.srt").exists()


def test_real_sliced_resume_preserves_valid_upstream(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path)
    cleaned = task_dir / "output/log/cleaned_chunks.xlsx"
    before = (cleaned.stat().st_mtime_ns, cleaned.read_bytes())
    result = _run_real_plan(task_dir, tmp_path / "result.json")
    assert result["state"] == "completed", result
    assert result["start_index"] == 2
    assert (cleaned.stat().st_mtime_ns, cleaned.read_bytes()) == before
    assert (task_dir / "output/src.srt").exists()


def test_r1_iter_rows_failure_is_converted_to_corrupt_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_dir = make_workspace(tmp_path)
    path = task_dir / "output/log/cleaned_chunks.xlsx"
    class FakeSheet:
        def iter_rows(self, **_kwargs):
            raise ValueError("delayed XML parse error")
    class FakeWorkbook:
        active = FakeSheet()
        def close(self):
            pass
    import openpyxl

    monkeypatch.setattr(openpyxl, "load_workbook", lambda *_args, **_kwargs: FakeWorkbook())
    service = CheckpointService(**service_kwargs(task_dir))
    with pytest.raises(CorruptOutputError):
        service._validate_excel(path, "cleaned_chunks")


def test_n1_refer_audio_single_wav_then_set_validation(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path)
    _write_tts(task_dir / "output/audio/tts_tasks.xlsx", mutated=False)
    service = CheckpointService(**service_kwargs(task_dir))
    step = service._global_specs()["refer_audio"]
    (task_dir / "output/audio/refers").mkdir(parents=True)
    _write_wav(task_dir / "output/audio/refers/1.wav")
    service.after_step(step)
    assert (task_dir / "checkpoints/refer_audio.json").exists()

    from openpyxl import load_workbook

    tts = task_dir / "output/audio/tts_tasks.xlsx"
    workbook = load_workbook(tts)
    workbook.active.append(
        ["2", "00:00:01.000", "00:00:02.000", 1.0, "Second", "Second", 1, str(["Second"])]
    )
    workbook.save(tts)
    with pytest.raises(CorruptOutputError):
        service.validate_step(step)


def test_n2_alignment_matches_upstream_cjk_latin_normalization(tmp_path: Path) -> None:
    from openpyxl import Workbook

    task_dir = make_workspace(tmp_path)
    srt = task_dir / "output/src.srt"
    srt.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\n你好 hello\n\n", encoding="utf-8"
    )
    excel = task_dir / "output/log/translation_results_for_subtitles.xlsx"
    excel.parent.mkdir(parents=True, exist_ok=True)
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["Source", "Translation"])
    sheet.append(["你好hello", "你好hello"])
    workbook.save(excel)
    service = CheckpointService(**service_kwargs(task_dir))
    original = service._global_specs()["split_subtitles"]
    rule = compat.AlignmentRule(
        srt_path="output/src.srt",
        source_excel="output/log/translation_results_for_subtitles.xlsx",
        columns=("Source",),
        row_source="translation",
    )
    step = dataclasses.replace(original, alignment=(rule,))
    service._validate_alignment(step)
    sheet = workbook.active
    sheet["A2"] = "hello你好"
    workbook.save(excel)
    srt.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\n你好 hello\n\n", encoding="utf-8"
    )
    with pytest.raises(CorruptOutputError):
        service._validate_alignment(step)


def test_s2_root_and_quarantine_symlinks_are_fatal_before_changes(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path)
    outside = tmp_path / "outside-dir"
    outside.mkdir(mode=0o755)
    (outside / "sentinel").write_text("keep", encoding="utf-8")
    (task_dir / "checkpoints").symlink_to(outside, target_is_directory=True)
    service = CheckpointService(**service_kwargs(task_dir))
    with pytest.raises(CheckpointInvalidError):
        service.prepare()
    assert (outside / "sentinel").read_text(encoding="utf-8") == "keep"
    assert stat.S_IMODE(outside.stat().st_mode) == 0o755

    (task_dir / "checkpoints").unlink()
    (task_dir / "checkpoints").mkdir()
    (task_dir / "checkpoints/quarantine").symlink_to(outside, target_is_directory=True)
    (task_dir / "output/log/cleaned_chunks.xlsx").write_bytes(b"not a zip")
    service = CheckpointService(**service_kwargs(task_dir))
    with pytest.raises(CheckpointInvalidError):
        service.prepare()
    assert (task_dir / "output/log/cleaned_chunks.xlsx").read_bytes() == b"not a zip"
    assert (outside / "sentinel").read_text(encoding="utf-8") == "keep"


def test_s2_earlier_corruption_plus_later_symlink_preserves_workspace(
    tmp_path: Path,
) -> None:
    task_dir = make_workspace(tmp_path, corrupt_excel=True)
    outside = tmp_path / "outside.srt"
    outside.write_text("outside", encoding="utf-8")
    (task_dir / "output/src.srt").symlink_to(outside)
    service = CheckpointService(**service_kwargs(task_dir))
    with pytest.raises(CheckpointInvalidError):
        service.prepare()
    assert (task_dir / "output/log/cleaned_chunks.xlsx").read_bytes() == b"not a zip archive"
    assert (task_dir / "output/src.srt").is_symlink()
    assert outside.read_text(encoding="utf-8") == "outside"
    assert not (task_dir / "checkpoints/quarantine").exists()


def test_r7_non_placeholder_video_duration_against_reference(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path)
    service = _media_service(task_dir)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=duration=2",
            "-c:a",
            "libmp3lame",
            str(task_dir / "output/dub.mp3"),
        ],
        check=True,
    )
    output = task_dir / "output/output_dub.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x180:d=0.2",
            "-f",
            "lavfi",
            "-i",
            "sine=duration=0.2",
            "-shortest",
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            str(output),
        ],
        check=True,
    )
    step = service._global_specs()["dub_video"]
    with pytest.raises(CorruptOutputError) as caught:
        service._validate_media(output, step)
    assert "疑似截断" in caught.value.message


def _three_stage_shared_service(task_dir: Path) -> CheckpointService:
    service = CheckpointService(
        task_dir=str(task_dir),
        run_attempt_id="attempt-chain",
        stage="all",
        dubbing=True,
        scenario="video",
        config=service_kwargs(task_dir)["config"],
        inputs=service_kwargs(task_dir)["inputs"],
    )
    specs = service._global_specs()
    service.steps = [
        specs["audio_tasks"],
        specs["refer_audio"],
        specs["gen_audio"],
    ]
    service._index = {step.step_id: index for index, step in enumerate(service.steps)}
    return service


def _build_shared_chain(task_dir: Path) -> CheckpointService:
    _write_tts(task_dir / "output/audio/tts_tasks.xlsx", mutated=False)
    service = _three_stage_shared_service(task_dir)
    service.after_step(service.steps[0])
    (task_dir / "output/audio/refers").mkdir(parents=True)
    _write_wav(task_dir / "output/audio/refers/1.wav")
    service.after_step(service.steps[1])
    _write_tts(task_dir / "output/audio/tts_tasks.xlsx", mutated=True)
    for name in ("1_0.wav", "1_1.wav"):
        _write_wav(task_dir / "output/audio/segs" / name)
    for name in ("1_0_temp.wav", "1_1_temp.wav"):
        _write_wav(task_dir / "output/audio/tmp" / name)
    service.after_step(service.steps[2])
    return service


def test_r9_refer_audio_dependency_uses_stable_initial_snapshot(tmp_path: Path) -> None:
    task_dir = make_workspace(tmp_path)
    _build_shared_chain(task_dir)
    service = _three_stage_shared_service(task_dir)
    prepared = service.prepare()
    assert prepared.start_index == len(service.steps)
    assert prepared.quarantined == ()


def test_r10_refer_audio_start_preserves_shared_table_and_snapshot(
    tmp_path: Path,
) -> None:
    task_dir = make_workspace(tmp_path)
    _build_shared_chain(task_dir)
    (task_dir / "output/audio/refers/1.wav").unlink()
    service = _three_stage_shared_service(task_dir)
    prepared = service.prepare()
    assert prepared.start_index == 1
    assert (task_dir / "output/audio/tts_tasks.xlsx").exists()
    assert (task_dir / "checkpoints/snapshots/gen_audio/tts_tasks.initial.xlsx").exists()
    from vl_server.checkpoint_service import CheckpointService as _S

    owner_manifest = json.loads(
        (task_dir / "checkpoints/audio_tasks.json").read_text(encoding="utf-8")
    )
    owner_record = next(
        record
        for record in owner_manifest["outputs"]
        if record["path"] == "output/audio/tts_tasks.xlsx"
    )
    assert _S._sha256(task_dir / "output/audio/tts_tasks.xlsx") == owner_record["sha256"]


def test_r10_missing_snapshot_falls_back_from_refer_audio_to_audio_tasks(
    tmp_path: Path,
) -> None:
    task_dir = make_workspace(tmp_path)
    _build_shared_chain(task_dir)
    (task_dir / "output/audio/refers/1.wav").unlink()
    snapshot = task_dir / "checkpoints/snapshots/gen_audio/tts_tasks.initial.xlsx"
    snapshot.unlink()
    service = _three_stage_shared_service(task_dir)
    prepared = service.prepare()
    assert prepared.start_index == 0
    assert not (task_dir / "output/audio/tts_tasks.xlsx").exists()
    assert not snapshot.exists()


def _generate_real_six_srts(task_dir: Path) -> None:
    script = r'''
import sys
from pathlib import Path
import pandas as pd
from core._6_gen_sub import (
    AUDIO_SUBTITLE_OUTPUT_CONFIGS,
    SUBTITLE_OUTPUT_CONFIGS,
    align_timestamp,
    clean_translation,
)
root = Path(sys.argv[1])
(root / "output/log").mkdir(parents=True, exist_ok=True)
(root / "output/audio").mkdir(parents=True, exist_ok=True)
words = pd.DataFrame(
    {"text": ["你好", "hello", "世界"], "start": [0.0, 0.5, 1.0], "end": [0.5, 1.0, 1.5]}
)
source = "你好，hello。世界"
display = pd.DataFrame({"Source": [source], "Translation": [source]})
display["Translation"] = display["Translation"].apply(clean_translation)
display.to_excel(root / "output/log/translation_results_for_subtitles.xlsx", index=False)
audio = display.copy()
audio.to_excel(root / "output/log/translation_results_remerged.xlsx", index=False)
align_timestamp(words, display, SUBTITLE_OUTPUT_CONFIGS, "output")
align_timestamp(words, audio, AUDIO_SUBTITLE_OUTPUT_CONFIGS, "output/audio")
'''
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-c", script, str(task_dir)],
        cwd=task_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_n2_r3_real_six_srt_alignment_and_extra_line_rejection(
    tmp_path: Path,
) -> None:
    task_dir = make_workspace(tmp_path)
    _generate_real_six_srts(task_dir)
    service = CheckpointService(**service_kwargs(task_dir))
    step = service._global_specs()["split_subtitles"]
    service.validate_step(step)
    audio_trans = task_dir / "output/audio/trans_subs_for_audio.srt"
    assert "你好 hello 世界" in audio_trans.read_text(encoding="utf-8")

    src = task_dir / "output/src.srt"
    original = src.read_text(encoding="utf-8")
    src.write_text(
        original.replace(
            "你好，hello。世界", "你好，hello。世界\nWRONG EXTRA LINE", 1
        ),
        encoding="utf-8",
    )
    with pytest.raises(CorruptOutputError) as caught:
        service._validate_alignment(step)
    assert "行数" in caught.value.message
    src.write_text(original, encoding="utf-8")
    service.validate_step(step)


def test_r14_preflight_rejects_missing_ffprobe_before_moving_earlier_corruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_dir = make_workspace(tmp_path, corrupt_excel=True)
    media = task_dir / "output/output_sub.mp4"
    media.write_bytes(b"dummy media")
    service = CheckpointService(**service_kwargs(task_dir))
    monkeypatch.setattr(
        "vl_server.checkpoint_service.shutil.which",
        lambda name: None if name == "ffprobe" else shutil.which(name),
    )
    with pytest.raises(CheckpointInvalidError):
        service.prepare()
    assert (task_dir / "output/log/cleaned_chunks.xlsx").read_bytes() == b"not a zip archive"
    assert media.read_bytes() == b"dummy media"
    assert not (task_dir / "checkpoints/quarantine").exists()
