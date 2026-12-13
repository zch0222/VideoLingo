"""Step-level output validation, completion manifests and crash recovery.

The service is deliberately independent of the running pipeline: it only reads
the recovery description from :mod:`vl_server.compat` and real files below one
task workspace.  It never imports ``core.*`` so the HTTP process can validate a
workspace before a worker is started.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import time
import uuid
import wave
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import compat

CHECKPOINT_DIR = "checkpoints"
QUARANTINE_DIR = "checkpoints/quarantine"
EVENT_LOG = "events.ndjson"
MANIFEST_VERSION = 1
_NO_VALIDATOR = {"", "none", "unknown"}
_RUNTIME_MUTATED_CONFIG_PATHS = frozenset(
    {
        "whisper.detected_language",
        "whisper.mai_region",
        "sf_fish_tts.voice_id",
        "sf_fish_tts.custom_name",
    }
)
_TTS_METHOD_CONFIG = {
    "openai_tts": ("openai_tts.api_key", "openai_tts.voice", "openai_tts.model", "openai_tts.base_url"),
    "fish_audio": (
        "fish_audio.api_key",
        "fish_audio.mode",
        "fish_audio.voice_id",
        "fish_audio.voices",
        "fish_audio.model",
    ),
    "sf_fish_tts": (
        "sf_fish_tts.api_key",
        "sf_fish_tts.voice",
        "sf_fish_tts.custom_name",
        "sf_fish_tts.voice_id",
        "sf_fish_tts.mode",
    ),
    "sf_cosyvoice2": ("sf_cosyvoice2.api_key",),
    "edge_tts": ("edge_tts.voice",),
    "gpt_sovits": (
        "gpt_sovits.character",
        "gpt_sovits.refer_mode",
        "target_language",
        "whisper.language",
        "whisper.detected_language",
    ),
    "f5tts": ("f5tts.302_api",),
    "custom_tts": (),
}

#: Validator name -> the exact produced path it describes.  A step may have
#: several outputs but only its named validator path carries the structured
#: schema; every other output still gets an extension/serialisation check.
_VALIDATOR_PATHS: dict[str, tuple[str, ...]] = {
    "excel:cleaned_chunks": ("output/log/cleaned_chunks.xlsx",),
    "excel:translation_results": ("output/log/translation_results.xlsx",),
    "excel:translation_split": (
        "output/log/translation_results_for_subtitles.xlsx",
        "output/log/translation_results_remerged.xlsx",
    ),
    "excel:tts_tasks": ("output/audio/tts_tasks.xlsx",),
    "json:gpt_log": ("output/gpt_log",),
    "srt:source": ("output/src.srt",),
    "text:sentence_lines": (
        "output/log/split_by_nlp.txt",
        "output/log/split_by_meaning.txt",
    ),
    "wav_set:refers": ("output/audio/refers",),
    "wav_set:segs": ("output/audio/segs",),
    "wav_set:audio_tmp": ("output/audio/tmp",),
    "media:audio": ("output/dub.mp3",),
    "media:video_or_audio_only_skip": ("output/dub.mp4", "output/output.mp4"),
}

_REQUIRED_COLUMNS = {
    "cleaned_chunks": ("text", "start", "end"),
    "translation_results": ("Source", "Translation"),
    "translation_split": ("Source", "Translation"),
    "tts_tasks": ("text",),
}

_SRT_TIME = re.compile(
    r"(?P<h1>\d{2}):(?P<m1>\d{2}):(?P<s1>\d{2}),(?P<ms1>\d{3})\s*-->\s*"
    r"(?P<h2>\d{2}):(?P<m2>\d{2}):(?P<s2>\d{2}),(?P<ms2>\d{3})"
)


class CheckpointError(RuntimeError):
    """Base error for a workspace that cannot be safely validated or isolated."""

    code = "CHECKPOINT_INVALID"

    def __init__(self, message: str, *, extra: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.extra = dict(extra or {})

    def as_event(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "error_code": self.code,
            "detail": dict(self.extra),
        }


class CorruptOutputError(CheckpointError):
    """Recoverable corruption: the step and its downstream can be quarantined."""


class CheckpointInvalidError(CheckpointError):
    """Unrecoverable validation failure: never move or rewrite the workspace."""


@dataclass(frozen=True)
class RecoveryResult:
    """Outcome of :meth:`CheckpointService.prepare`."""

    start_index: int
    recovery_id: str | None = None
    quarantined: tuple[str, ...] = ()
    adopted: tuple[str, ...] = ()
    completed: tuple[str, ...] = ()
    reason: str = ""

    @property
    def needs_rerun(self) -> bool:
        return self.start_index < self.total

    total: int = 0

    def as_event(self) -> dict[str, Any]:
        return {
            "start_index": self.start_index,
            "recovery_id": self.recovery_id,
            "quarantined": list(self.quarantined),
            "adopted": list(self.adopted),
            "completed": list(self.completed),
            "reason": self.reason,
        }


class CheckpointService:
    """Validate and publish one task workspace's step outputs."""

    def __init__(
        self,
        task_dir: str | os.PathLike[str],
        *,
        run_attempt_id: str,
        stage: str = "transcribe",
        dubbing: bool = False,
        scenario: str = "subtitle",
        config: Mapping[str, Any] | None = None,
        inputs: Mapping[str, str | os.PathLike[str]] | None = None,
        now: Any = None,
    ) -> None:
        self.task_dir = Path(task_dir).resolve()
        self.run_attempt_id = str(run_attempt_id)
        self.stage = stage
        self.dubbing = bool(dubbing)
        self.scenario = scenario
        self.config = dict(config or {})
        self.inputs = {str(key): str(value) for key, value in dict(inputs or {}).items()}
        self._now = now or (lambda: time.time())
        self.steps: list[compat.ResolvedStep] = list(
            compat.resolve_specs(stage, dubbing, scenario)
        )
        self._index = {step.step_id: index for index, step in enumerate(self.steps)}

    # ---- paths and digests -------------------------------------------------

    @property
    def checkpoint_root(self) -> Path:
        return self.task_dir / CHECKPOINT_DIR

    def checkpoint_path(self, step_id: str) -> Path:
        return self.checkpoint_root / f"{step_id}.json"

    def _ensure_safe_dir(self, path: Path, mode: int = 0o700) -> Path:
        """Create/chmod one directory chain without ever following a symlink."""
        path = Path(path)
        if path.is_absolute():
            try:
                relative = path.relative_to(self.task_dir)
            except ValueError as exc:
                raise CheckpointInvalidError(
                    "目录目标逃逸任务目录", extra={"path": str(path)}
                ) from exc
        else:
            relative = path
            if ".." in relative.parts:
                raise CheckpointInvalidError(
                    "目录目标包含上级穿越", extra={"path": str(path)}
                )
        current = self.task_dir
        for part in relative.parts:
            if part in {"", "."}:
                continue
            current = current / part
            if current.is_symlink():
                raise CheckpointInvalidError(
                    "目录链检测到符号链接", extra={"path": str(current)}
                )
            if current.exists() and not current.resolve().is_relative_to(self.task_dir):
                raise CheckpointInvalidError(
                    "目录链解析后逃逸任务目录", extra={"path": str(current)}
                )
            if not current.exists():
                current.mkdir(mode=mode)
            os.chmod(current, mode)
        return current

    def _assert_no_symlink_components(self, path: Path) -> None:
        try:
            relative = path.relative_to(self.task_dir)
        except ValueError as exc:
            raise CheckpointInvalidError(
                "路径逃逸任务目录", extra={"path": str(path)}
            ) from exc
        current = self.task_dir
        for part in relative.parts:
            if part in {"", "."}:
                continue
            current = current / part
            if current.is_symlink():
                raise CheckpointInvalidError(
                    "检测到符号链接，拒绝越界/解引用操作",
                    extra={"path": str(current)},
                )
            if current.exists() and not current.resolve().is_relative_to(self.task_dir):
                raise CheckpointInvalidError(
                    "路径解析后逃逸任务目录", extra={"path": str(current)}
                )

    def _safe_path(
        self, relative: str | os.PathLike[str], *, allow_missing: bool = True
    ) -> Path:
        raw = Path(relative)
        if raw.is_absolute() or ".." in raw.parts:
            raise CheckpointInvalidError(
                "路径必须是任务目录内的相对路径", extra={"path": str(relative)}
            )
        lexical = self.task_dir / raw
        self._assert_no_symlink_components(lexical)
        if not allow_missing and not lexical.exists():
            raise CorruptOutputError("步骤输出缺失", extra={"path": str(relative)})
        return lexical

    def _inside(self, path: str | os.PathLike[str]) -> Path:
        """Backward-compatible alias for :meth:`_safe_path`."""
        return self._safe_path(path)

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def _file_record(self, path: Path) -> dict[str, Any]:
        path = path if path.is_absolute() else self.task_dir / path
        self._assert_no_symlink_components(path)
        record: dict[str, Any] = {
            "path": path.relative_to(self.task_dir).as_posix(),
            "kind": "dir" if path.is_dir() else "file",
            "size": 0,
            "sha256": None,
        }
        if path.is_dir():
            files = []
            for child in sorted(path.rglob("*")):
                if child.is_symlink() or not child.resolve().is_relative_to(self.task_dir):
                    raise CheckpointInvalidError(
                        "目录扫描检测到符号链接/越界文件",
                        extra={"path": str(child)},
                    )
                if not child.is_file():
                    continue
                files.append(
                    {
                        "path": child.relative_to(self.task_dir).as_posix(),
                        "size": child.stat().st_size,
                        "sha256": self._sha256(child),
                    }
                )
            record["files"] = files
            record["size"] = sum(item["size"] for item in files)
            digest = hashlib.sha256()
            for item in files:
                digest.update(item["path"].encode("utf-8"))
                digest.update(b"\0")
                digest.update((item["sha256"] or "").encode("ascii"))
                digest.update(b"\n")
            record["sha256"] = digest.hexdigest()
        else:
            record["size"] = path.stat().st_size
            record["sha256"] = self._sha256(path)
        return record

    def _media_type(self) -> str:
        try:
            path = self._safe_path("output/input_manifest.json")
        except CheckpointInvalidError:
            raise
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return "video"
        return str(payload.get("type") or "video") if isinstance(payload, dict) else "video"

    def _step_outputs(
        self, step: compat.ResolvedStep, *, include_optional: bool = True
    ) -> tuple[str, ...]:
        outputs = list(compat.expand_required_outputs(step, self.config))
        if include_optional:
            outputs.extend(step.optional_outputs)
        if step.done_marker:
            outputs.append(step.done_marker)
        return tuple(dict.fromkeys(outputs))

    def _input_path(self, raw: str) -> Path | None:
        path = Path(raw)
        if path.is_absolute():
            resolved = path.resolve()
            if not resolved.is_relative_to(self.task_dir):
                raise CheckpointInvalidError(
                    "输入路径逃逸任务目录", extra={"path": raw}
                )
            relative = resolved.relative_to(self.task_dir)
            return self._safe_path(relative)
        try:
            return self._safe_path(path)
        except CheckpointInvalidError:
            raise
        except CorruptOutputError:
            return None

    def _dependency_value(self, dependency: str) -> Any:
        if dependency.startswith("input:"):
            raw = self.inputs.get(dependency)
            if raw is None:
                return None
            path = self._input_path(raw)
            return self._file_record(path) if path is not None and path.exists() else None
        path = self._safe_path(dependency)
        return self._file_record(path) if path.exists() else None

    def _config_value(self, key: str) -> Any:
        current: Any = self.config
        for part in key.split("."):
            if not isinstance(current, Mapping) or part not in current:
                return None
            current = current[part]
        return current

    @staticmethod
    def _prune_runtime_config(value: Any, prefix: str = "") -> Any:
        if isinstance(value, Mapping):
            result: dict[str, Any] = {}
            for key, item in value.items():
                dotted = f"{prefix}.{key}" if prefix else str(key)
                if dotted in _RUNTIME_MUTATED_CONFIG_PATHS:
                    continue
                result[str(key)] = CheckpointService._prune_runtime_config(item, dotted)
            return result
        if isinstance(value, list):
            return [CheckpointService._prune_runtime_config(item, prefix) for item in value]
        return value

    def _effective_config_keys(self, step: compat.ResolvedStep) -> tuple[str, ...]:
        keys = list(step.config_deps)
        method = self.config.get("tts_method")
        if isinstance(method, str):
            keys.extend(step.conditional_config_deps.get(method, ()))
        # A conditional map keyed by method names is not a literal config key.
        for key in step.conditional_config_deps:
            if key not in _TTS_METHOD_CONFIG:
                keys.extend(step.conditional_config_deps[key])
        return tuple(dict.fromkeys(key for key in keys if key not in _RUNTIME_MUTATED_CONFIG_PATHS))

    def refresh_config(self, config: Mapping[str, Any]) -> None:
        """R12: replace the in-memory config after the worker rewrites config.yaml."""
        self.config = dict(config)

    def _shared_dependency_value(
        self, dependency: str, step: compat.ResolvedStep
    ) -> Any:
        for rewrite in self._rewrite_records():
            if rewrite.path != dependency or rewrite.rewriter_step == step.step_id:
                continue
            if self._snapshot_valid_for_rewrite(rewrite):
                return self._file_record(self._safe_path(rewrite.snapshot_path))
        return self._dependency_value(dependency)

    def dependency_digest(self, step: compat.ResolvedStep) -> dict[str, Any]:
        files: dict[str, Any] = {}
        for dep in step.input_deps:
            files[dep] = self._shared_dependency_value(dep, step)
        config_hashes: dict[str, str] = {}
        for key in self._effective_config_keys(step):
            value = self._prune_runtime_config(self._config_value(key), key)
            encoded = json.dumps(
                value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str
            ).encode("utf-8")
            config_hashes[key] = hashlib.sha256(encoded).hexdigest()
        digest = hashlib.sha256(
            json.dumps(
                {"inputs": files, "config": config_hashes},
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ).encode("utf-8")
        ).hexdigest()
        return {
            "inputs": files,
            "config": config_hashes,
            "config_digest": digest,
        }

    # ---- validation --------------------------------------------------------

    @staticmethod
    def _as_sequence(value: Any, *, field: str, path: Path) -> list:
        if isinstance(value, (list, tuple)):
            result = list(value)
        elif isinstance(value, str):
            try:
                parsed = ast.literal_eval(value)
            except (ValueError, SyntaxError) as exc:
                raise CorruptOutputError(
                    f"Excel 列 {field} 不是可解析的列表",
                    extra={"path": str(path)},
                ) from exc
            if not isinstance(parsed, (list, tuple)):
                raise CorruptOutputError(
                    f"Excel 列 {field} 不是列表", extra={"path": str(path)}
                )
            result = list(parsed)
        else:
            raise CorruptOutputError(
                f"Excel 列 {field} 不是列表", extra={"path": str(path)}
            )
        return result

    def _validate_excel(self, path: Path, kind: str, *, step_id: str = "") -> None:
        if not path.is_file():
            raise CorruptOutputError("Excel 输出不存在", extra={"path": str(path)})
        try:
            from openpyxl import load_workbook

            workbook = load_workbook(path, read_only=True, data_only=True)
            try:
                sheet = workbook.active
                if sheet is None:
                    raise ValueError("workbook has no active sheet")
                rows = list(sheet.iter_rows(values_only=True))
            finally:
                workbook.close()
        except Exception as exc:  # truncated zip, delayed XML/CRC error, missing openpyxl
            raise CorruptOutputError(
                f"Excel 无法完整读取：{type(exc).__name__}: {exc}",
                extra={"path": str(path), "validator": f"excel:{kind}"},
            ) from exc
        if not rows:
            raise CorruptOutputError("Excel 没有表头", extra={"path": str(path)})
        header = tuple(str(value).strip() if value is not None else "" for value in rows[0])
        required = list(_REQUIRED_COLUMNS.get(kind, ()))
        if kind == "tts_tasks":
            required = ["number", "start_time", "end_time", "text", "cut_off", "lines"]
            if step_id == "gen_audio":
                required.extend(["real_dur", "new_sub_times"])
        missing = [column for column in required if column not in header]
        if missing:
            raise CorruptOutputError(
                f"Excel 缺少必需列：{missing}",
                extra={"path": str(path), "columns": list(header), "step_id": step_id},
            )
        body = [row for row in rows[1:] if any(value not in (None, "") for value in row)]
        if not body:
            raise CorruptOutputError("Excel 没有有效数据行", extra={"path": str(path)})
        if kind == "cleaned_chunks":
            text_index = header.index("text")
            start_index = header.index("start")
            end_index = header.index("end")
            for row in body:
                text = row[text_index]
                start = row[start_index]
                end = row[end_index]
                if not isinstance(text, str) or not text.strip():
                    raise CorruptOutputError("cleaned_chunks 存在空文本行", extra={"path": str(path)})
                if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
                    raise CorruptOutputError("cleaned_chunks 时间列不是数字", extra={"path": str(path)})
                if not math.isfinite(float(start)) or not math.isfinite(float(end)):
                    raise CorruptOutputError("cleaned_chunks 时间列不是有限数字", extra={"path": str(path)})
                if float(start) < 0 or float(end) < float(start):
                    raise CorruptOutputError("cleaned_chunks 时间轴非法", extra={"path": str(path)})
        if kind in {"translation_results", "translation_split"}:
            source_index = header.index("Source")
            if any(not str(row[source_index] or "").strip() for row in body):
                raise CorruptOutputError("翻译 Excel 存在空 Source 行", extra={"path": str(path)})
        if kind == "tts_tasks":
            number_index = header.index("number")
            text_index = header.index("text")
            lines_index = header.index("lines")
            for row in body:
                try:
                    number = int(row[number_index])
                except (TypeError, ValueError) as exc:
                    raise CorruptOutputError(
                        "tts_tasks.number 不是正整数", extra={"path": str(path)}
                    ) from exc
                if number <= 0:
                    raise CorruptOutputError("tts_tasks.number 不是正整数", extra={"path": str(path)})
                if not str(row[text_index] or "").strip():
                    raise CorruptOutputError("tts_tasks.text 为空", extra={"path": str(path)})
                lines = self._as_sequence(row[lines_index], field="lines", path=path)
                if not lines or any(not isinstance(item, str) or not item.strip() for item in lines):
                    raise CorruptOutputError(
                        "tts_tasks.lines 必须是非空字符串列表", extra={"path": str(path)}
                    )
                if step_id == "gen_audio":
                    real_dur = row[header.index("real_dur")]
                    if (
                        not isinstance(real_dur, (int, float))
                        or not math.isfinite(float(real_dur))
                        or float(real_dur) <= 0
                    ):
                        raise CorruptOutputError(
                            "tts_tasks.real_dur 不是正有限数", extra={"path": str(path)}
                        )
                    times = self._as_sequence(
                        row[header.index("new_sub_times")], field="new_sub_times", path=path
                    )
                    if len(times) != len(lines):
                        raise CorruptOutputError(
                            "tts_tasks.new_sub_times 与 lines 数量不一致",
                            extra={"path": str(path)},
                        )
                    for pair in times:
                        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                            raise CorruptOutputError(
                                "tts_tasks.new_sub_times 条目不是二元组",
                                extra={"path": str(path)},
                            )
                        start, end = pair
                        if (
                            not isinstance(start, (int, float))
                            or not isinstance(end, (int, float))
                            or not math.isfinite(float(start))
                            or not math.isfinite(float(end))
                            or float(start) < 0
                            or float(end) < float(start)
                        ):
                            raise CorruptOutputError(
                                "tts_tasks.new_sub_times 时间轴非法", extra={"path": str(path)}
                            )

    def _validate_json(self, path: Path, kind: str) -> None:
        if not path.exists():
            raise CorruptOutputError("JSON 输出不存在", extra={"path": str(path)})
        if path.is_dir():
            files = []
            for item in sorted(path.rglob("*")):
                if item.is_symlink() or not item.resolve().is_relative_to(self.task_dir):
                    raise CheckpointInvalidError(
                        "JSON 目录扫描检测到符号链接/越界文件",
                        extra={"path": str(item)},
                    )
                if item.is_file() and item.suffix == ".json":
                    files.append(item)
        else:
            files = [path]
        if not files:
            raise CorruptOutputError("JSON 缓存目录为空", extra={"path": str(path)})
        for item in files:
            try:
                payload = json.loads(item.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, ValueError) as exc:
                raise CorruptOutputError(
                    f"JSON 无法严格解析：{item.name}: {type(exc).__name__}: {exc}",
                    extra={"path": str(item), "validator": f"json:{kind}"},
                ) from exc
            if kind == "gpt_log":
                if not isinstance(payload, list):
                    raise CorruptOutputError(
                        "gpt_log 顶层必须是数组", extra={"path": str(item)}
                    )
                for entry in payload:
                    if not isinstance(entry, Mapping):
                        raise CorruptOutputError(
                            "gpt_log 条目必须是对象", extra={"path": str(item)}
                        )
                    if not isinstance(entry.get("prompt"), str) or not entry["prompt"]:
                        raise CorruptOutputError(
                            "gpt_log 条目缺少 prompt 键", extra={"path": str(item)}
                        )
                    if "resp_type" not in entry or "resp_content" not in entry or "resp" not in entry:
                        raise CorruptOutputError(
                            "gpt_log 条目缺少 resp_type/resp_content/resp",
                            extra={"path": str(item)},
                        )
            elif kind == "terminology":
                terms = payload.get("terms") if isinstance(payload, Mapping) else None
                if not isinstance(terms, list):
                    raise CorruptOutputError(
                        "terminology.json 顶层必须含 terms 数组",
                        extra={"path": str(item)},
                    )
                for term in terms:
                    if not isinstance(term, Mapping):
                        raise CorruptOutputError(
                            "terminology.terms 条目必须是对象",
                            extra={"path": str(item)},
                        )
                    if not all(
                        isinstance(term.get(key), str) and (key == "note" or term[key])
                        for key in ("src", "tgt", "note")
                    ):
                        raise CorruptOutputError(
                            "terminology 条目缺少 src/tgt/note",
                            extra={"path": str(item)},
                        )
            elif kind == "dub_truncated":
                if not isinstance(payload, list):
                    raise CorruptOutputError(
                        "dub_truncated.json 顶层必须是数组",
                        extra={"path": str(item)},
                    )
                for entry in payload:
                    if not isinstance(entry, Mapping):
                        raise CorruptOutputError(
                            "dub_truncated 条目必须是对象",
                            extra={"path": str(item)},
                        )
                    required = ("number", "line", "spoken_seconds", "kept_seconds", "speed_factor")
                    if any(key not in entry for key in required):
                        raise CorruptOutputError(
                            "dub_truncated 条目缺少必需键",
                            extra={"path": str(item)},
                        )
                    try:
                        int(entry["number"])
                        float(entry["spoken_seconds"])
                        float(entry["kept_seconds"])
                        float(entry["speed_factor"])
                    except (TypeError, ValueError) as exc:
                        raise CorruptOutputError(
                            "dub_truncated 条目类型非法", extra={"path": str(item)}
                        ) from exc
            elif kind == "json":
                raise CheckpointInvalidError(
                    "未登记 schema 的 JSON 输出，拒绝自动恢复",
                    extra={"path": str(item)},
                )

    def _parse_srt(self, path: Path) -> list[dict[str, Any]]:
        try:
            text = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            raise CorruptOutputError(
                f"SRT 无法以 UTF-8 解码：{type(exc).__name__}: {exc}",
                extra={"path": str(path)},
            ) from exc
        if not text.strip():
            raise CorruptOutputError("SRT 为空", extra={"path": str(path)})
        blocks = [block for block in re.split(r"\n\s*\n", text.strip()) if block.strip()]
        if not blocks:
            raise CorruptOutputError("SRT 没有字幕块", extra={"path": str(path)})
        previous_end = -1.0
        cues: list[dict[str, Any]] = []
        for index, block in enumerate(blocks, 1):
            lines = block.splitlines()
            if len(lines) < 2:
                raise CorruptOutputError(
                    f"SRT 第 {index} 块缺少序号/时间轴/文本",
                    extra={"path": str(path)},
                )
            try:
                number = int(lines[0].strip())
            except ValueError as exc:
                raise CorruptOutputError(
                    f"SRT 第 {index} 块序号非法", extra={"path": str(path)}
                ) from exc
            match = _SRT_TIME.fullmatch(lines[1].strip())
            if match is None:
                raise CorruptOutputError(
                    f"SRT 第 {index} 块时间轴非法", extra={"path": str(path)}
                )
            start = (
                int(match["h1"]) * 3600
                + int(match["m1"]) * 60
                + int(match["s1"])
                + int(match["ms1"]) / 1000
            )
            end = (
                int(match["h2"]) * 3600
                + int(match["m2"]) * 60
                + int(match["s2"])
                + int(match["ms2"]) / 1000
            )
            if end < start or start < previous_end - 1e-6:
                raise CorruptOutputError(
                    f"SRT 第 {index} 块时间轴倒序/重叠", extra={"path": str(path)}
                )
            cue_lines = [line.strip() for line in lines[2:] if line.strip()]
            if not cue_lines:
                raise CorruptOutputError(
                    f"SRT 第 {index} 块没有文本", extra={"path": str(path)}
                )
            if number != index:
                raise CorruptOutputError(
                    f"SRT 第 {index} 块序号为 {number}", extra={"path": str(path)}
                )
            cues.append(
                {
                    "number": number,
                    "start": start,
                    "end": end,
                    "lines": cue_lines,
                    "text": "\n".join(cue_lines),
                }
            )
            previous_end = end
        return cues

    def _validate_srt(self, path: Path) -> None:
        self._parse_srt(path)

    def _validate_text(self, path: Path) -> None:
        try:
            lines = [
                line
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        except (OSError, UnicodeDecodeError) as exc:
            raise CorruptOutputError(
                f"文本输出无法读取：{type(exc).__name__}: {exc}",
                extra={"path": str(path)},
            ) from exc
        if not lines:
            raise CorruptOutputError("文本输出没有有效行", extra={"path": str(path)})

    def _wav_tasks(self) -> list[tuple[int, int]]:
        path = self._safe_path("output/audio/tts_tasks.xlsx")
        header, rows = self._excel_table(path)
        for column in ("number", "lines"):
            if column not in header:
                raise CorruptOutputError(
                    "tts_tasks 缺少音频集合所需列", extra={"column": column}
                )
        tasks: list[tuple[int, int]] = []
        for row in rows:
            try:
                number = int(row[header.index("number")])
            except (TypeError, ValueError) as exc:
                raise CorruptOutputError("tts_tasks.number 非法") from exc
            lines = self._as_sequence(row[header.index("lines")], field="lines", path=path)
            if number <= 0 or not lines:
                raise CorruptOutputError("tts_tasks 行没有有效任务")
            tasks.append((number, len(lines)))
        if not tasks:
            raise CorruptOutputError("tts_tasks 没有任务行")
        return tasks

    @staticmethod
    def _validate_wav_file(wav: Path) -> None:
        try:
            with wave.open(str(wav), "rb") as handle:
                channels = handle.getnchannels()
                width = handle.getsampwidth()
                rate = handle.getframerate()
                frames = handle.getnframes()
                if channels <= 0 or width <= 0 or rate <= 0 or frames <= 0:
                    raise CorruptOutputError("wav 头缺少有效通道/采样/帧", extra={"path": str(wav)})
                read = 0
                while True:
                    chunk = handle.readframes(4096)
                    if not chunk:
                        break
                    read += len(chunk)
                expected = frames * channels * width
                if read != expected:
                    raise CorruptOutputError(
                        "WAV 数据截断或损坏",
                        extra={"path": str(wav), "read": read, "expected": expected},
                    )
                duration = frames / rate
                if not (0 < duration < 24 * 3600):
                    raise CorruptOutputError("wav 时长非法", extra={"path": str(wav)})
        except (OSError, EOFError, wave.Error) as exc:
            raise CorruptOutputError(
                f"wav 无法完整读取：{type(exc).__name__}: {exc}",
                extra={"path": str(wav)},
            ) from exc

    def _validate_wav_set(self, path: Path, kind: str) -> None:
        if not path.is_dir():
            raise CorruptOutputError("音频目录不存在", extra={"path": str(path)})
        expected: set[str] = set()
        for number, line_count in self._wav_tasks():
            if kind == "refers":
                expected.add(f"{number}.wav")
            elif kind == "segs":
                expected.update(f"{number}_{index}.wav" for index in range(line_count))
            elif kind == "audio_tmp":
                expected.update(f"{number}_{index}_temp.wav" for index in range(line_count))
            else:
                raise CheckpointInvalidError("未知 wav_set 类型", extra={"kind": kind})
        actual: set[str] = set()
        for wav in sorted(path.glob("*.wav")):
            if wav.is_symlink() or not wav.resolve().is_relative_to(self.task_dir):
                raise CheckpointInvalidError(
                    "音频目录检测到符号链接/越界文件", extra={"path": str(wav)}
                )
            actual.add(wav.name)
            self._validate_wav_file(wav)
        missing = sorted(expected - actual)
        if missing or actual != expected:
            raise CorruptOutputError(
                "音频文件集合不完整",
                extra={
                    "path": str(path),
                    "missing": missing,
                    "unexpected": sorted(actual - expected),
                },
            )

    def _validate_media(self, path: Path, step: compat.ResolvedStep) -> None:
        if not path.is_file():
            raise CorruptOutputError("媒体输出不存在", extra={"path": str(path)})
        ffprobe = shutil.which("ffprobe")
        if ffprobe is None:
            raise CheckpointInvalidError(
                "缺少 ffprobe，无法验证媒体完整性",
                extra={"path": str(path), "validator": "media"},
            )
        result = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-show_entries",
                "stream=codec_type",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if result.returncode != 0:
            raise CorruptOutputError(
                f"ffprobe 拒绝媒体：{result.stderr.strip()}",
                extra={"path": str(path)},
            )
        try:
            payload = json.loads(result.stdout or "{}")
            duration = float(payload.get("format", {}).get("duration"))
            streams = {str(item.get("codec_type")) for item in payload.get("streams") or []}
        except (TypeError, ValueError) as exc:
            raise CorruptOutputError("ffprobe 输出无法解析", extra={"path": str(path)}) from exc
        if not streams or duration <= 0:
            raise CorruptOutputError("媒体没有有效流或时长为零", extra={"path": str(path)})

        name = path.name
        placeholder = (
            step.step_id == "merge_subtitles"
            and self.config.get("burn_subtitles") is False
            and name in {"output_sub.mp4", "output.mp4"}
        )
        if name in {"raw.mp3", "vocal.mp3", "background.mp3", "dub.mp3"} or path.suffix.lower() in {
            ".mp3",
            ".wav",
            ".m4a",
        }:
            expected = {"audio"}
        elif step.step_id == "dub_video" or name in {"output_dub.mp4", "dub.mp4"}:
            expected = {"video", "audio"}
        else:
            expected = {"video"}
        if step.step_id == "merge_subtitles" and not placeholder and self._media_type() == "video":
            raw_input = self.inputs.get("input:media")
            if raw_input:
                try:
                    input_path = self._input_path(raw_input)
                except CheckpointInvalidError:
                    raise
                if input_path is not None and input_path.exists():
                    input_probe = subprocess.run(
                        [
                            ffprobe,
                            "-v",
                            "error",
                            "-show_entries",
                            "stream=codec_type",
                            "-of",
                            "json",
                            str(input_path),
                        ],
                        capture_output=True,
                        text=True,
                        timeout=30,
                        check=False,
                    )
                    if input_probe.returncode == 0:
                        try:
                            input_streams = {
                                str(item.get("codec_type"))
                                for item in json.loads(input_probe.stdout or "{}").get(
                                    "streams", []
                                )
                            }
                        except (TypeError, ValueError):
                            input_streams = set()
                        if "audio" in input_streams:
                            expected.add("audio")
        missing = expected - streams
        if missing:
            raise CorruptOutputError(
                "媒体流类型不完整",
                extra={"path": str(path), "missing": sorted(missing), "streams": sorted(streams)},
            )
        if placeholder:
            return
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is not None:
            decoded = subprocess.run(
                [ffmpeg, "-v", "error", "-i", str(path), "-f", "null", "-"],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            if decoded.returncode != 0:
                raise CorruptOutputError(
                    f"ffmpeg 解码媒体失败：{decoded.stderr.strip()}",
                    extra={"path": str(path)},
                )
        reference_paths: list[str] = []
        if name == "dub.mp3":
            reference_paths = ["output/audio/raw.mp3"]
        elif name in {"output_dub.mp4", "dub.mp4"}:
            reference_paths = ["output/dub.mp3", "output/audio/raw.mp3"]
        elif name in {"output_sub.mp4", "output.mp4"}:
            reference_paths = ["output/audio/raw.mp3"]
        input_media = self.inputs.get("input:media")
        reference_path: Path | None = None
        for relative in reference_paths:
            candidate = self._safe_path(relative)
            if candidate.exists():
                reference_path = candidate
                break
        if reference_path is None and input_media:
            reference_path = self._input_path(input_media)
        if reference_path is not None and reference_path.exists():
            ref_result = subprocess.run(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(reference_path),
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            try:
                ref_duration = float(ref_result.stdout.strip())
            except (TypeError, ValueError):
                ref_duration = 0.0
            if ref_duration > 0 and duration < ref_duration * 0.5:
                raise CorruptOutputError(
                    "媒体时长明显短于参考源，疑似截断",
                    extra={
                        "path": str(path),
                        "duration": duration,
                        "reference": str(reference_path),
                        "reference_duration": ref_duration,
                    },
                )

    def _validator_for(self, path: Path, step: compat.ResolvedStep) -> str:
        if step.done_marker and path == self._inside(step.done_marker):
            return "marker"
        suffix = path.suffix.lower()
        if suffix == ".xlsx":
            validator = step.validator
            if validator.startswith("excel:"):
                return validator
            if path.name == "cleaned_chunks.xlsx":
                return "excel:cleaned_chunks"
            if path.name == "translation_results.xlsx":
                return "excel:translation_results"
            if path.name == "tts_tasks.xlsx":
                return "excel:tts_tasks"
            if path.name.startswith("translation_results_"):
                return "excel:translation_split"
            raise CheckpointInvalidError(
                "Excel 输出缺少可靠校验器",
                extra={"path": str(path), "step_id": step.step_id, "validator": validator},
            )
        if suffix == ".json":
            if "gpt_log" in path.as_posix():
                return "json:gpt_log"
            if path.name == "terminology.json":
                return "json:terminology"
            if path.name == "dub_truncated.json":
                return "json:dub_truncated"
            return "json"
        if suffix == ".srt":
            return "srt:source"
        if suffix == ".txt":
            return "text:sentence_lines"
        if suffix in {".mp3", ".wav", ".m4a", ".mp4", ".mkv"}:
            for name, paths in _VALIDATOR_PATHS.items():
                if name.startswith("wav_set") and (
                    path.as_posix().startswith(paths[0] + "/")
                    or path.as_posix() == paths[0]
                ):
                    return name
            if step.step_id == "refer_audio" and path.name == "1.wav":
                return "wav_set:refers"
            return "media:audio"
        if path.is_dir():
            if path.as_posix().endswith("output/gpt_log"):
                return "json:gpt_log"
            for name, paths in _VALIDATOR_PATHS.items():
                if path.as_posix().endswith(paths[0]) and name.startswith("wav_set"):
                    return name
            raise CheckpointInvalidError(
                "目录输出缺少可靠校验器",
                extra={"path": str(path), "step_id": step.step_id},
            )
        raise CheckpointInvalidError(
            "输出缺少可靠校验器",
            extra={"path": str(path), "step_id": step.step_id, "validator": step.validator},
        )

    def _validate_named(
        self, validator: str, path: Path, step: compat.ResolvedStep
    ) -> None:
        if validator.startswith("excel:"):
            self._validate_excel(path, validator.split(":", 1)[1], step_id=step.step_id)
        elif validator.startswith("json:"):
            self._validate_json(path, validator.split(":", 1)[1])
        elif validator == "json":
            self._validate_json(path, "json")
        elif validator.startswith("srt:"):
            self._validate_srt(path)
            if step.step_id == "gen_source_subtitles":
                self._validate_source_coverage(path)
        elif validator.startswith("text:"):
            self._validate_text(path)
        elif validator.startswith("wav_set:"):
            kind = validator.split(":", 1)[1]
            if path.is_file():
                self._validate_wav_file(path)
            else:
                self._validate_wav_set(path, kind)
        elif validator.startswith("media:"):
            self._validate_media(path, step)
        elif validator == "marker":
            if not path.exists():
                raise CorruptOutputError("done marker 不存在", extra={"path": str(path)})
        elif validator in _NO_VALIDATOR:
            raise CheckpointInvalidError(
                "缺少可靠校验器，拒绝自动恢复",
                extra={"path": str(path), "step_id": step.step_id},
            )
        else:
            raise CheckpointInvalidError(
                "缺少可靠校验器，拒绝自动恢复",
                extra={"path": str(path), "step_id": step.step_id, "validator": validator},
            )

    @staticmethod
    def _normalize_coverage_text(value: str) -> str:
        text = str(value).lower()
        text = re.sub(r"[\s\u3000]+", "", text)
        return re.sub(r"[，。、；：！？,.!?;:\'\"“”‘’（）()\[\]【】《》<>\-—_~`]+", "", text)

    def _source_sentences(self) -> list[str]:
        meaning = self._safe_path("output/log/split_by_meaning.txt")
        if meaning.exists():
            lines = [line.strip() for line in meaning.read_text(encoding="utf-8").splitlines()]
            lines = [line for line in lines if line]
            if lines:
                return lines
        cleaned = self._safe_path("output/log/cleaned_chunks.xlsx")
        if not cleaned.exists():
            raise CorruptOutputError("源字幕覆盖校验缺少 split_by_meaning.txt/cleaned_chunks.xlsx")
        header, rows = self._excel_table(cleaned)
        if "text" not in header:
            raise CorruptOutputError("cleaned_chunks 缺少 text 列")
        words = [str(row[header.index("text")]).strip() for row in rows]
        words = [word for word in words if word]
        return [" ".join(words)] if words else []

    def _validate_source_coverage(self, path: Path) -> None:
        cues = self._parse_srt(path)
        source_lines = self._source_sentences()
        if not source_lines:
            raise CorruptOutputError("源字幕为空", extra={"path": str(path)})
        if len(cues) < len(source_lines):
            raise CorruptOutputError(
                "src.srt 字幕条数少于来源分句数",
                extra={"path": str(path), "cues": len(cues), "sentences": len(source_lines)},
            )
        actual = self._normalize_coverage_text("".join(cue["text"] for cue in cues))
        expected = self._normalize_coverage_text("".join(source_lines))
        if not actual or actual != expected:
            raise CorruptOutputError(
                "src.srt 文本未完整覆盖来源分句",
                extra={"path": str(path), "actual_length": len(actual), "expected_length": len(expected)},
            )

    def validate_path(self, path: Path, step: compat.ResolvedStep) -> None:
        validator = self._validator_for(path, step)
        self._validate_named(validator, path, step)

    def _srt_cue_count(self, path: Path) -> int:
        return len(self._parse_srt(path))

    def _excel_table(self, path: Path) -> tuple[list[str], list[tuple[Any, ...]]]:
        try:
            from openpyxl import load_workbook

            workbook = load_workbook(path, read_only=True, data_only=True)
            try:
                sheet = workbook.active
                if sheet is None:
                    raise ValueError("workbook has no active sheet")
                rows = list(sheet.iter_rows(values_only=True))
            finally:
                workbook.close()
        except Exception as exc:
            raise CorruptOutputError(
                f"Excel 对齐读取失败：{type(exc).__name__}: {exc}",
                extra={"path": str(path)},
            ) from exc
        if not rows:
            raise CorruptOutputError("对齐 Excel 没有表头", extra={"path": str(path)})
        header = [str(value).strip() if value is not None else "" for value in rows[0]]
        body = [tuple(row) for row in rows[1:] if any(value not in (None, "") for value in row)]
        return header, body

    @staticmethod
    def _autocorrect_text(text: str) -> str:
        """Match ``core/_6_gen_sub.py:clean_translation``'s spacing behaviour."""
        try:
            import autocorrect_py as autocorrect

            return autocorrect.format(text)
        except Exception:
            # Dependency-light fallback for CJK/Latin boundaries (the common
            # case tested by the recovery contract).
            return re.sub(
                r"(?<=[\u3400-\u9fff])(?=[A-Za-z])|(?<=[A-Za-z])(?=[\u3400-\u9fff])",
                " ",
                text,
            )

    @classmethod
    def _normalize_alignment_text(
        cls, value: Any, *, column: str, row_source: str
    ) -> str:
        text = str(value or "").strip().strip('"').strip()
        if column == "Translation":
            text = text.strip("。").strip("，")
            text = cls._autocorrect_text(text)
            # Both display and audio configurations call upstream
            # ``align_timestamp`` with its default ``for_display=True``.
            text = re.sub(r"[，。]", " ", text).strip()
        else:
            text = cls._autocorrect_text(text)
        return re.sub(r"\s+", " ", text).strip()

    def _validate_alignment(self, step: compat.ResolvedStep) -> None:
        for rule in step.alignment:
            srt = self._safe_path(rule.srt_path)
            excel = self._safe_path(rule.source_excel)
            if not srt.exists() or not excel.exists():
                raise CorruptOutputError(
                    "SRT/Excel 对齐文件缺失",
                    extra={
                        "step_id": step.step_id,
                        "srt": rule.srt_path,
                        "excel": rule.source_excel,
                    },
                )
            cues = self._parse_srt(srt)
            header, rows = self._excel_table(excel)
            missing = [column for column in rule.columns if column not in header]
            if missing:
                raise CorruptOutputError(
                    "对齐 Excel 缺少列",
                    extra={"path": str(excel), "columns": missing},
                )
            expected_lines: list[list[str]] = []
            for row in rows:
                line_values = [
                    self._normalize_alignment_text(
                        row[header.index(column)],
                        column=column,
                        row_source=rule.row_source,
                    )
                    for column in rule.columns
                ]
                line_values = [value for value in line_values if value]
                if line_values:
                    expected_lines.append(line_values)
            if len(cues) != len(expected_lines) or not cues:
                raise CorruptOutputError(
                    "SRT 与来源 Excel 行数不一致",
                    extra={
                        "step_id": step.step_id,
                        "srt": rule.srt_path,
                        "excel": rule.source_excel,
                        "cues": len(cues),
                        "rows": len(expected_lines),
                    },
                )
            for index, (cue, expected) in enumerate(zip(cues, expected_lines, strict=True), 1):
                if len(cue["lines"]) != len(expected):
                    raise CorruptOutputError(
                        "SRT 字幕块行数与对齐列数不一致",
                        extra={
                            "step_id": step.step_id,
                            "srt": rule.srt_path,
                            "cue": index,
                            "lines": len(cue["lines"]),
                            "columns": len(expected),
                        },
                    )
                actual = [
                    self._normalize_alignment_text(
                        line,
                        column=column,
                        row_source=rule.row_source,
                    )
                    for line, column in zip(cue["lines"], rule.columns, strict=True)
                ]
                if actual != expected:
                    raise CorruptOutputError(
                        "SRT 文本与来源 Excel 列内容不一致",
                        extra={
                            "step_id": step.step_id,
                            "srt": rule.srt_path,
                            "cue": index,
                            "actual": actual,
                            "expected": expected,
                        },
                    )

    def validate_step(self, step: compat.ResolvedStep) -> list[dict[str, Any]]:
        if step.skipped:
            return []
        records: list[dict[str, Any]] = []
        validators = list(
            dict.fromkeys(
                value
                for value in (step.validator, *step.validators)
                if value and value not in _NO_VALIDATOR
            )
        )
        skip_media = (
            any(value == "media:video_or_audio_only_skip" for value in validators)
            and self._media_type() in {"subtitle", "audio"}
        )
        for relative in self._step_outputs(step, include_optional=False):
            path = self._inside(relative)
            if not path.exists():
                if skip_media:
                    continue
                raise CorruptOutputError(
                    "步骤必需输出缺失",
                    extra={"step_id": step.step_id, "path": relative},
                )
            self.validate_path(path, step)
            records.append(self._file_record(path))
        for relative in step.optional_outputs:
            path = self._inside(relative)
            if path.exists():
                self.validate_path(path, step)
                records.append(self._file_record(path))
        # Execute the main validator and every extra validator, including
        # wav_set:refers for refer_audio (its first output is a single file).
        for validator in validators:
            if validator.startswith("media:"):
                # Media outputs are validated from their actual filenames in
                # the required/optional output loop above.
                continue
            for relative in _VALIDATOR_PATHS.get(validator, ()):
                path = self._safe_path(relative)
                if not path.exists():
                    if skip_media and validator.startswith("media:"):
                        continue
                    raise CorruptOutputError(
                        "步骤声明校验器但输出缺失",
                        extra={
                            "step_id": step.step_id,
                            "path": relative,
                            "validator": validator,
                        },
                    )
                self._validate_named(validator, path, step)
                record = self._file_record(path)
                if record not in records:
                    records.append(record)
        if step.done_marker:
            marker = self._inside(step.done_marker)
            if not marker.exists():
                raise CorruptOutputError(
                    "终结 marker 缺失",
                    extra={"step_id": step.step_id, "path": step.done_marker},
                )
        if step.alignment:
            self._validate_alignment(step)
        for rule in step.cache_rules:
            cache = self._safe_path(rule.path)
            if cache.exists():
                kind = rule.validator.split(":", 1)[1] if ":" in rule.validator else rule.validator
                self._validate_json(cache, kind)
        return records

    # ---- manifests ---------------------------------------------------------

    def _manifest_payload(
        self, step: compat.ResolvedStep, outputs: Sequence[dict[str, Any]]
    ) -> dict[str, Any]:
        return {
            "manifest_version": MANIFEST_VERSION,
            "step_id": step.step_id,
            "run_attempt_id": self.run_attempt_id,
            "scenario": step.scenario,
            "label": step.label,
            "created_at": float(self._now()),
            "dependencies": self.dependency_digest(step),
            "outputs": list(outputs),
        }

    def _ensure_parent(self, path: Path) -> None:
        self._ensure_safe_dir(path.parent)

    def _atomic_json(self, path: Path, payload: Mapping[str, Any]) -> None:
        self._ensure_parent(path)
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        data = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        fd = None
        try:
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                fd = None
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
            os.chmod(path, 0o600)
            try:
                directory = os.open(path.parent, os.O_RDONLY)
            except OSError:
                return
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        except OSError as exc:
            raise CheckpointInvalidError(
                "无法原子发布清单", extra={"path": str(path)}
            ) from exc
        finally:
            if fd is not None:
                os.close(fd)
            temporary.unlink(missing_ok=True)

    def _atomic_copy(self, source: Path, target: Path) -> None:
        self._assert_no_symlink_components(source)
        self._ensure_parent(target)
        temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
        fd = None
        try:
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as out:
                fd = None
                with source.open("rb") as handle:
                    for block in iter(lambda: handle.read(1024 * 1024), b""):
                        out.write(block)
                out.flush()
                os.fsync(out.fileno())
            os.replace(temporary, target)
            os.chmod(target, 0o600)
            try:
                directory = os.open(target.parent, os.O_RDONLY)
            except OSError:
                return
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        except OSError as exc:
            raise CheckpointInvalidError(
                "无法原子保存共享文件快照", extra={"path": str(target)}
            ) from exc
        finally:
            if fd is not None:
                os.close(fd)
            temporary.unlink(missing_ok=True)

    def publish(self, step: compat.ResolvedStep) -> dict[str, Any]:
        outputs = self.validate_step(step)
        payload = self._manifest_payload(step, outputs)
        self._atomic_json(self.checkpoint_path(step.step_id), payload)
        return payload

    def after_step(self, step: compat.ResolvedStep) -> dict[str, Any]:
        payload = self.publish(step)
        self._snapshot_owned_rewrites(step)
        return payload

    def load_manifest(self, step: compat.ResolvedStep) -> dict[str, Any] | None:
        path = self.checkpoint_path(step.step_id)
        self._assert_no_symlink_components(path)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            raise CorruptOutputError(
                "完成清单无法读取",
                extra={"step_id": step.step_id, "path": str(path)},
            ) from exc
        if not isinstance(payload, dict):
            raise CorruptOutputError(
                "完成清单顶层不是对象", extra={"step_id": step.step_id}
            )
        return payload

    # ---- shared rewrites and review state ----------------------------------

    def before_step(self, step: compat.ResolvedStep) -> None:
        """Snapshot a shared file immediately before its rewriter runs (R9)."""
        for rewrite in step.shared_rewrites:
            if rewrite.rewriter_step != step.step_id:
                continue
            source = self._safe_path(rewrite.path)
            snapshot = self._safe_path(rewrite.snapshot_path)
            if not source.exists():
                raise CorruptOutputError(
                    "共享文件改写前源文件缺失",
                    extra={"path": rewrite.path, "step_id": step.step_id},
                )
            if not snapshot.exists():
                self._atomic_copy(source, snapshot)

    def _rewrites_for(self, step: compat.ResolvedStep, role: str) -> list[compat.SharedFileRewrite]:
        result: list[compat.SharedFileRewrite] = []
        seen: set[str] = set()
        for spec in self._global_specs().values():
            for rewrite in spec.shared_rewrites:
                if rewrite.path in seen or getattr(rewrite, role) != step.step_id:
                    continue
                seen.add(rewrite.path)
                result.append(rewrite)
        return result

    def _snapshot_owned_rewrites(self, step: compat.ResolvedStep) -> None:
        """Keep the owner's initial shared file even when the worker only calls after_step."""
        for rewrite in self._rewrites_for(step, "owner_step"):
            source = self._safe_path(rewrite.path)
            snapshot = self._safe_path(rewrite.snapshot_path)
            if source.exists() and not snapshot.exists():
                self._atomic_copy(source, snapshot)

    @property
    def review_state_path(self) -> Path:
        return self.checkpoint_root / "review_state.json"

    def _default_review_state(self) -> dict[str, Any]:
        return {
            "terminology_confirmed": False,
            "translation_confirmed": False,
            "active_checkpoint": None,
            "updated_at": float(self._now()),
        }

    def load_review_state(self) -> dict[str, Any]:
        path = self.review_state_path
        self._assert_no_symlink_components(path)
        if not path.exists():
            return self._default_review_state()
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError):
            return self._default_review_state()
        state = self._default_review_state()
        if isinstance(payload, Mapping):
            state["terminology_confirmed"] = bool(payload.get("terminology_confirmed", False))
            state["translation_confirmed"] = bool(payload.get("translation_confirmed", False))
            active = payload.get("active_checkpoint")
            state["active_checkpoint"] = active if active in {"terminology", "translation"} else None
            try:
                state["updated_at"] = float(payload.get("updated_at") or state["updated_at"])
            except (TypeError, ValueError):
                pass
        return state

    def _save_review_state(self, state: Mapping[str, Any]) -> dict[str, Any]:
        payload = {
            "terminology_confirmed": bool(state.get("terminology_confirmed", False)),
            "translation_confirmed": bool(state.get("translation_confirmed", False)),
            "active_checkpoint": state.get("active_checkpoint")
            if state.get("active_checkpoint") in {"terminology", "translation"}
            else None,
            "updated_at": float(self._now()),
        }
        self._atomic_json(self.review_state_path, payload)
        return payload

    def mark_review_waiting(self, kind: str) -> dict[str, Any]:
        if kind not in {"terminology", "translation"}:
            raise CheckpointInvalidError("未知审核类型", extra={"kind": kind})
        state = self.load_review_state()
        state["active_checkpoint"] = kind
        return self._save_review_state(state)

    def mark_review_confirmed(self, kind: str) -> dict[str, Any]:
        if kind not in {"terminology", "translation"}:
            raise CheckpointInvalidError("未知审核类型", extra={"kind": kind})
        state = self.load_review_state()
        state[f"{kind}_confirmed"] = True
        if state.get("active_checkpoint") == kind:
            state["active_checkpoint"] = None
        return self._save_review_state(state)

    def clear_review_state(self) -> dict[str, Any]:
        return self._save_review_state(self._default_review_state())

    def _shared_snapshot_valid(self, step: compat.ResolvedStep) -> bool:
        for rewrite in step.shared_rewrites:
            if rewrite.owner_step != step.step_id:
                continue
            snapshot = self._safe_path(rewrite.snapshot_path)
            if not snapshot.exists():
                return False
            try:
                self._validate_excel(snapshot, "tts_tasks", step_id="audio_tasks")
            except CorruptOutputError:
                return False
            manifest = self.load_manifest(step)
            if manifest is None:
                return False
            for record in manifest.get("outputs", []):
                if isinstance(record, Mapping) and record.get("path") == rewrite.path:
                    if (
                        record.get("sha256") == self._sha256(snapshot)
                        and int(record.get("size") or -1) == snapshot.stat().st_size
                    ):
                        return True
            return False
        return False

    def verify_manifest(self, step: compat.ResolvedStep, *, deep: bool = True) -> bool:
        manifest = self.load_manifest(step)
        if manifest is None:
            return False
        if manifest.get("manifest_version") != MANIFEST_VERSION:
            return False
        if manifest.get("step_id") != step.step_id:
            return False
        if manifest.get("dependencies") != self.dependency_digest(step):
            return False
        if not deep:
            return True
        try:
            current = self.validate_step(step)
        except CheckpointError:
            return False
        recorded = manifest.get("outputs")
        if not isinstance(recorded, list):
            return False
        rewrites = {
            rewrite.path: rewrite for rewrite in self._rewrites_for(step, "owner_step")
        }
        if not rewrites:
            return current == recorded
        current_by_path = {record["path"]: record for record in current}
        recorded_by_path = {
            record.get("path"): record
            for record in recorded
            if isinstance(record, Mapping)
        }
        if set(current_by_path) != set(recorded_by_path):
            return False
        for path, record in recorded_by_path.items():
            if path not in rewrites:
                if current_by_path.get(path) != record:
                    return False
                continue
            rewrite = rewrites[path]
            if current_by_path.get(path) == record:
                continue
            snapshot = self._safe_path(rewrite.snapshot_path)
            if not snapshot.exists():
                return False
            if (
                record.get("sha256") != self._sha256(snapshot)
                or int(record.get("size") or -1) != snapshot.stat().st_size
            ):
                return False
        return True

    # ---- recovery ----------------------------------------------------------

    def _global_specs(self) -> dict[str, compat.ResolvedStep]:
        if hasattr(self, "_global_specs_cache"):
            return self._global_specs_cache
        specs: dict[str, compat.ResolvedStep] = {}
        for stage, dubbing in (("transcribe", False), ("all", True)):
            for step in compat.resolve_specs(stage, dubbing, self.scenario):
                specs.setdefault(step.step_id, step)
        for step in self.steps:
            specs.setdefault(step.step_id, step)
        self._global_specs_cache = specs
        return specs

    def _quarantine_candidates(self, step: compat.ResolvedStep) -> list[str]:
        candidates: list[str] = list(step.cleanup_paths)
        candidates.extend(self._step_outputs(step, include_optional=True))
        for rule in step.cache_rules:
            if rule.quarantine:
                candidates.append(rule.path)
        for rewrite in step.shared_rewrites:
            candidates.append(rewrite.snapshot_path)
        if step.done_marker:
            candidates.append(step.done_marker)
        result: list[str] = []
        for item in dict.fromkeys(candidates):
            if not item:
                continue
            # S2: a bad candidate is fatal; never swallow a symlink/escape.
            self._safe_path(item)
            result.append(item)
        return result

    def _snapshot_valid_for_rewrite(self, rewrite: compat.SharedFileRewrite) -> bool:
        snapshot = self._safe_path(rewrite.snapshot_path)
        owner = self._global_specs().get(rewrite.owner_step)
        if owner is None or not snapshot.exists():
            return False
        try:
            self._validate_excel(snapshot, "tts_tasks", step_id="audio_tasks")
        except CorruptOutputError:
            return False
        manifest = self.load_manifest(owner)
        if manifest is None:
            return False
        for record in manifest.get("outputs", []):
            if not isinstance(record, Mapping) or record.get("path") != rewrite.path:
                continue
            return (
                record.get("sha256") == self._sha256(snapshot)
                and int(record.get("size") or -1) == snapshot.stat().st_size
            )
        return False

    def _rewrite_records(self) -> list[compat.SharedFileRewrite]:
        if hasattr(self, "_rewrite_records_cache"):
            return self._rewrite_records_cache
        result: list[compat.SharedFileRewrite] = []
        seen: set[str] = set()
        for spec in self._global_specs().values():
            for rewrite in spec.shared_rewrites:
                if rewrite.path in seen:
                    continue
                seen.add(rewrite.path)
                result.append(rewrite)
        self._rewrite_records_cache = result
        return result

    def _owner_path_matches(self, rewrite: compat.SharedFileRewrite) -> bool:
        owner = self._global_specs().get(rewrite.owner_step)
        if owner is None:
            return False
        manifest = self.load_manifest(owner)
        if manifest is None:
            return False
        path = self._safe_path(rewrite.path)
        if not path.exists():
            return False
        current = self._file_record(path)
        for record in manifest.get("outputs", []):
            if isinstance(record, Mapping) and record.get("path") == rewrite.path:
                return (
                    record.get("sha256") == current["sha256"]
                    and int(record.get("size") or -1) == int(current["size"])
                )
        return False

    def _recovery_plan(
        self, start_index: int
    ) -> tuple[int, set[str], list[compat.SharedFileRewrite]]:
        start_step = self.steps[start_index]
        closure_ids = {step.step_id for step in self._closure_specs(start_step)}
        effective = start_index
        preserve: set[str] = set()
        restores: list[compat.SharedFileRewrite] = []
        for rewrite in self._rewrite_records():
            owner_index = self._index.get(rewrite.owner_step)
            if owner_index is None or owner_index >= start_index:
                continue
            if rewrite.rewriter_step not in closure_ids:
                continue
            if self._owner_path_matches(rewrite):
                preserve.update({rewrite.path, rewrite.snapshot_path})
            elif self._snapshot_valid_for_rewrite(rewrite):
                preserve.add(rewrite.snapshot_path)
                restores.append(rewrite)
            else:
                fallback = self._index.get(rewrite.fallback_step)
                if fallback is not None:
                    effective = min(effective, fallback)
        if effective != start_index:
            # Falling back to the owner's step means the normal closure owns
            # the shared file; do not preserve a snapshot that was just judged
            # invalid or unnecessary.
            return effective, set(), []
        return effective, preserve, restores

    def _recovery_start_index(self, start_index: int) -> int:
        return self._recovery_plan(start_index)[0]

    def _closure_specs(self, start_step: compat.ResolvedStep) -> list[compat.ResolvedStep]:
        global_specs = self._global_specs()
        ids = [start_step.step_id, *compat.invalidation_closure(start_step.step_id)]
        ids.extend(step.step_id for step in self.steps[self._index[start_step.step_id] :])
        result: list[compat.ResolvedStep] = []
        seen: set[str] = set()
        for step_id in ids:
            if step_id in seen:
                continue
            seen.add(step_id)
            spec = global_specs.get(step_id)
            if spec is not None:
                result.append(spec)
        return result

    def _preflight_tree(self, path: Path) -> None:
        if not path.exists() or not path.is_dir():
            return
        for child in path.rglob("*"):
            if child.is_symlink() or not child.resolve().is_relative_to(self.task_dir):
                raise CheckpointInvalidError(
                    "隔离预检检测到符号链接/越界文件", extra={"path": str(child)}
                )

    def _preflight_quarantine(
        self, root: Path, closure: list[compat.ResolvedStep], preserve: set[str]
    ) -> None:
        # Validate every source, directory tree, target and manifest path before
        # the first mkdir/chmod/move.  Any failure leaves the workspace intact.
        self._safe_path(QUARANTINE_DIR)
        self._safe_path(Path(QUARANTINE_DIR) / root.name)
        for step in closure:
            candidates = self._quarantine_candidates(step)
            validated_paths = set(self._step_outputs(step, include_optional=True))
            for validator in (step.validator, *step.validators):
                if validator:
                    validated_paths.update(_VALIDATOR_PATHS.get(validator, ()))
            for relative in candidates:
                if relative in preserve:
                    continue
                source = self._safe_path(relative)
                if source.exists():
                    self._preflight_tree(source)
                    if relative in validated_paths:
                        validator = self._validator_for(source, step)
                        if validator.startswith("media:") and shutil.which("ffprobe") is None:
                            raise CheckpointInvalidError(
                                "缺少 ffprobe，无法安全校验现有媒体输出",
                                extra={"path": relative, "step_id": step.step_id},
                            )
                self._safe_path(Path(QUARANTINE_DIR) / root.name / relative)
            manifest = self.checkpoint_path(step.step_id)
            self._safe_path(Path(QUARANTINE_DIR) / root.name / "manifests" / manifest.name)
            if manifest.exists():
                self._assert_no_symlink_components(manifest)
        for marker in compat.downstream_done_markers(closure[0].step_id):
            source = self._safe_path(marker)
            if source.exists():
                self._preflight_tree(source)
            self._safe_path(Path(QUARANTINE_DIR) / root.name / marker)

    def quarantine(self, start_index: int, reason: str) -> tuple[str, tuple[str, ...]]:
        if start_index < 0 or start_index >= len(self.steps):
            return "", ()
        requested = self.steps[start_index]
        effective, preserve, restores = self._recovery_plan(start_index)
        self.last_quarantine_start = effective
        start_step = self.steps[effective]
        recovery_id = f"{time.strftime('%Y%m%dT%H%M%S', time.gmtime(self._now()))}-{uuid.uuid4().hex[:8]}"
        root = self.task_dir / QUARANTINE_DIR / recovery_id
        closure = self._closure_specs(start_step)
        self._preflight_quarantine(root, closure, preserve)
        self._ensure_safe_dir(root)
        moved: list[dict[str, str]] = []
        for step in closure:
            for relative in self._quarantine_candidates(step):
                if relative in preserve:
                    continue
                source = self._safe_path(relative)
                if not source.exists():
                    continue
                target = root / relative
                try:
                    self._ensure_safe_dir(target.parent)
                    shutil.move(str(source), str(target))
                    moved.append(
                        {
                            "source": relative,
                            "target": target.relative_to(self.task_dir).as_posix(),
                            "step_id": step.step_id,
                        }
                    )
                except OSError as exc:
                    raise CheckpointInvalidError(
                        "无法隔离损坏输出",
                        extra={
                            "path": relative,
                            "step_id": step.step_id,
                            "error": f"{type(exc).__name__}: {exc}",
                        },
                    ) from exc
            manifest = self.checkpoint_path(step.step_id)
            if manifest.exists():
                target = root / "manifests" / manifest.name
                try:
                    self._ensure_safe_dir(target.parent)
                    shutil.move(str(manifest), str(target))
                except OSError as exc:
                    raise CheckpointInvalidError(
                        "无法隔离完成清单",
                        extra={"step_id": step.step_id, "error": str(exc)},
                    ) from exc
                moved.append(
                    {
                        "source": manifest.relative_to(self.task_dir).as_posix(),
                        "target": target.relative_to(self.task_dir).as_posix(),
                        "step_id": step.step_id,
                    }
                )
        # R10: a valid snapshot restores the owner's initial task table after
        # the mutated shared file has been moved aside.
        for restore in restores:
            snapshot = self._safe_path(restore.snapshot_path)
            target = self._safe_path(restore.path)
            if snapshot.exists():
                self._atomic_copy(snapshot, target)
        # The global closure includes finalize markers even when the current
        # stage's step list does not contain them.
        for marker in compat.downstream_done_markers(start_step.step_id):
            source = self._safe_path(marker)
            if not source.exists():
                continue
            target = root / marker
            try:
                self._ensure_safe_dir(target.parent)
                shutil.move(str(source), str(target))
                moved.append(
                    {
                        "source": marker,
                        "target": target.relative_to(self.task_dir).as_posix(),
                        "step_id": start_step.step_id,
                    }
                )
            except OSError as exc:
                raise CheckpointInvalidError(
                    "无法隔离下游 done marker", extra={"path": marker}
                ) from exc
        if moved:
            self._atomic_json(
                root / "manifest.json",
                {
                    "recovery_id": recovery_id,
                    "reason": reason,
                    "start_step": start_step.step_id,
                    "run_attempt_id": self.run_attempt_id,
                    "moved": moved,
                },
            )
        return recovery_id, tuple(item["source"] for item in moved)

    def _truthy(self, key: str) -> bool:
        return bool(self.config.get(key))

    def _new_recovery_id(self) -> str:
        return f"{time.strftime('%Y%m%dT%H%M%S', time.gmtime(self._now()))}-{uuid.uuid4().hex[:8]}"

    def _review_recovery(
        self,
        index: int,
        reason: str,
        *,
        move_paths: tuple[str, ...] = (),
    ) -> RecoveryResult:
        """Preserve review files while quarantining only downstream state (R13)."""
        moved: list[str] = []
        recovery_id = ""
        if index + 1 < len(self.steps):
            recovery_id, moved_paths = self.quarantine(index + 1, reason)
            moved.extend(moved_paths)
        if not recovery_id:
            recovery_id = self._new_recovery_id()
        root = self.task_dir / QUARANTINE_DIR / recovery_id
        for relative in move_paths:
            source = self._safe_path(relative)
            if not source.exists():
                continue
            target = root / relative
            try:
                self._ensure_safe_dir(target.parent)
                shutil.move(str(source), str(target))
                moved.append(relative)
            except OSError as exc:
                raise CheckpointInvalidError(
                    "审核恢复时无法隔离文件", extra={"path": relative}
                ) from exc
        manifest = self.checkpoint_path(self.steps[index].step_id)
        if manifest.exists():
            target = root / "manifests" / manifest.name
            self._ensure_safe_dir(target.parent)
            shutil.move(str(manifest), str(target))
            moved.append(manifest.relative_to(self.task_dir).as_posix())
        if moved:
            self._atomic_json(
                root / "manifest.json",
                {
                    "recovery_id": recovery_id,
                    "reason": reason,
                    "start_step": self.steps[index].step_id,
                    "run_attempt_id": self.run_attempt_id,
                    "moved": moved,
                },
            )
        return RecoveryResult(
            start_index=index,
            recovery_id=recovery_id,
            quarantined=tuple(moved),
            reason=reason,
            total=len(self.steps),
        )

    def _review_guard(
        self, index: int, step: compat.ResolvedStep, *, validation_failed: bool
    ) -> RecoveryResult | None:
        if step.step_id != "translate":
            return None
        state = self.load_review_state()
        if (
            self._truthy("pause_after_translate")
            and not state["translation_confirmed"]
            and not validation_failed
        ):
            return self._review_recovery(
                index, "translate: 等待译文审核确认，禁止收养跳过"
            )
        if (
            self._truthy("pause_before_translate")
            and not state["terminology_confirmed"]
            and validation_failed
        ):
            terminology = self._safe_path("output/log/terminology.json")
            if terminology.exists():
                try:
                    self._validate_json(terminology, "terminology")
                except CorruptOutputError:
                    return None
                return self._review_recovery(
                    index,
                    "translate: 保留已编辑术语，等待术语审核确认",
                    move_paths=("output/log/translation_results.xlsx",),
                )
        return None

    def prepare(self) -> RecoveryResult:
        """Adopt or quarantine the workspace, returning the first step to run.

        Only :class:`CorruptOutputError` is recoverable.  A path/symlink/validator
        failure (:class:`CheckpointInvalidError`) is re-raised before any file is
        moved, so the workspace stays untouched for manual diagnosis.
        """
        adopted: list[str] = []
        completed: list[str] = []
        pending_adoption: list[tuple[compat.ResolvedStep, list[dict[str, Any]]]] = []
        corrupt = object()

        def flush_adoptions() -> None:
            for pending_step, pending_outputs in pending_adoption:
                self._atomic_json(
                    self.checkpoint_path(pending_step.step_id),
                    self._manifest_payload(pending_step, pending_outputs),
                )
            pending_adoption.clear()
        for index, step in enumerate(self.steps):
            if step.skipped:
                continue
            try:
                manifest: Any = self.load_manifest(step)
            except CorruptOutputError:
                manifest = corrupt
            try:
                outputs = self.validate_step(step)
            except CheckpointInvalidError:
                raise
            except CorruptOutputError as exc:
                reason = f"{step.step_id}: {exc.message}"
                guarded = self._review_guard(index, step, validation_failed=True)
                if guarded is not None:
                    return replace(
                        guarded, completed=tuple(completed), adopted=tuple(adopted)
                    )
                flush_adoptions()
                recovery_id, moved = self.quarantine(index, reason)
                return RecoveryResult(
                    start_index=getattr(self, "last_quarantine_start", index),
                    recovery_id=recovery_id or None,
                    quarantined=moved,
                    adopted=tuple(adopted),
                    completed=tuple(completed),
                    reason=reason,
                    total=len(self.steps),
                )
            if manifest is not corrupt and manifest is not None and self.verify_manifest(step):
                completed.append(step.step_id)
                continue
            guarded = self._review_guard(index, step, validation_failed=False)
            if guarded is not None and manifest is None:
                return replace(
                    guarded, completed=tuple(completed), adopted=tuple(adopted)
                )
            if manifest is corrupt:
                reason = f"{step.step_id}: 完成清单损坏"
                flush_adoptions()
                recovery_id, moved = self.quarantine(index, reason)
                return RecoveryResult(
                    start_index=getattr(self, "last_quarantine_start", index),
                    recovery_id=recovery_id or None,
                    quarantined=moved,
                    adopted=tuple(adopted),
                    completed=tuple(completed),
                    reason=reason,
                    total=len(self.steps),
                )
            if manifest is None:
                pending_adoption.append((step, outputs))
                adopted.append(step.step_id)
                completed.append(step.step_id)
                continue
            reason = f"{step.step_id}: 完成清单与磁盘/依赖不一致"
            flush_adoptions()
            recovery_id, moved = self.quarantine(index, reason)
            return RecoveryResult(
                start_index=getattr(self, "last_quarantine_start", index),
                recovery_id=recovery_id or None,
                quarantined=moved,
                adopted=tuple(adopted),
                completed=tuple(completed),
                reason=reason,
                total=len(self.steps),
            )
        # No file is written until the entire workspace has passed the
        # validation walk: a later CheckpointInvalidError must leave it intact.
        flush_adoptions()
        return RecoveryResult(
            start_index=len(self.steps),
            adopted=tuple(adopted),
            completed=tuple(completed),
            total=len(self.steps),
        )

    def step_at(self, index: int) -> compat.ResolvedStep | None:
        if 0 <= index < len(self.steps):
            return self.steps[index]
        return None


__all__ = [
    "CHECKPOINT_DIR",
    "CheckpointError",
    "CheckpointInvalidError",
    "CheckpointService",
    "CorruptOutputError",
    "MANIFEST_VERSION",
    "QUARANTINE_DIR",
    "RecoveryResult",
]
