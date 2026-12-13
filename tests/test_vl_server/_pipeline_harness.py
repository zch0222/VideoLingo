"""Shared deterministic workspace helpers for T0-5 tests."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any


REPO = Path(__file__).resolve().parents[2]
SRT_TEXT = (
    "1\n00:00:00,000 --> 00:00:01,000\nHello world\n\n"
    "2\n00:00:01,000 --> 00:00:02,000\nSecond line\n\n"
)
WORDS = [
    ("Hello", 0.0, 0.5),
    ("world", 0.5, 1.0),
    ("Second", 1.0, 1.5),
    ("line", 1.5, 2.0),
]


def copy_config(task_dir: Path) -> None:
    shutil.copyfile(REPO / "config.yaml", task_dir / "config.yaml")


def make_workspace(tmp_path: Path, *, corrupt_excel: bool = False) -> Path:
    """A subtitle-only task whose real transcribe plan can run offline."""
    task_dir = (tmp_path / "task").resolve()
    (task_dir / "output" / "input").mkdir(parents=True)
    (task_dir / "output" / "log").mkdir(parents=True)
    copy_config(task_dir)
    subtitle = task_dir / "output" / "input" / "demo.srt"
    subtitle.write_text(SRT_TEXT, encoding="utf-8")
    (task_dir / "output" / "input_manifest.json").write_text(
        json.dumps(
            {
                "path": "output/input/demo.srt",
                "type": "subtitle",
                "subtitle": "output/input/demo.srt",
            }
        ),
        encoding="utf-8",
    )
    cleaned = task_dir / "output" / "log" / "cleaned_chunks.xlsx"
    if corrupt_excel:
        cleaned.write_bytes(b"not a zip archive")
    else:
        from openpyxl import Workbook

        workbook = Workbook()
        sheet = workbook.active
        sheet.append(["text", "start", "end"])
        for word, start, end in WORDS:
            sheet.append([word, start, end])
        workbook.save(cleaned)
    (task_dir / "output" / "log" / "split_by_nlp.txt").write_text(
        "Hello world\nSecond line\n", encoding="utf-8"
    )
    (task_dir / "output" / "log" / "split_by_meaning.txt").write_text(
        "Hello world\nSecond line\n", encoding="utf-8"
    )
    return task_dir


def service_kwargs(task_dir: Path, *, run_attempt_id: str = "attempt-1") -> dict[str, Any]:
    from vl_server import compat

    manifest = json.loads(
        (task_dir / "output" / "input_manifest.json").read_text(encoding="utf-8")
    )
    inputs = {
        "input:media": str(manifest["path"]),
        "input:subtitle": str(manifest["subtitle"]),
    }
    return {
        "task_dir": str(task_dir),
        "run_attempt_id": run_attempt_id,
        "stage": "transcribe",
        "scenario": "subtitle",
        "config": compat.parse_config_text(
            (task_dir / "config.yaml").read_text(encoding="utf-8")
        ),
        "inputs": inputs,
    }
