"""Online review of terminology and translation checkpoints (T2-2).

``output/log/terminology.json`` and ``output/log/translation_results.xlsx``
are read and written as structured JSON instead of asking the user to edit
files on the server.  Every update is guarded by a per-checkpoint
``base_revision`` (persisted next to a SHA256 digest of the file, so external
edits also change the revision) and is validated with the same rules as the
upstream ``core/pipeline.py`` review loops before the original file is
replaced atomically.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from . import schemas
from .auth import VlApiError
from .task_store import TaskStore

TERMINOLOGY_REL = "output/log/terminology.json"
TRANSLATION_REL = "output/log/translation_results.xlsx"
REVISIONS_REL = "checkpoints/review_revisions.json"
MAX_EXCEL_CELL_CHARS = 32767


def _checkpoint_invalid(message: str, **extra: Any) -> VlApiError:
    return VlApiError(
        schemas.ErrorCode.CHECKPOINT_INVALID, message, extra=dict(extra)
    )


def _review_invalid(message: str, **extra: Any) -> VlApiError:
    return VlApiError(schemas.ErrorCode.REVIEW_INVALID, message, extra=dict(extra))


def _review_conflict(kind: str, latest: int) -> VlApiError:
    return VlApiError(
        schemas.ErrorCode.REMOTE_STATE_CONFLICT,
        "审核内容版本已变化，请刷新后重试",
        extra={"revision": int(latest), "kind": kind},
    )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _has_illegal_excel_chars(text: str) -> bool:
    return any(
        (ord(ch) < 0x20 and ch not in "\t\n\r") or ord(ch) == 0x7F for ch in text
    )


class ReviewService:
    """Read/write the two review checkpoints of one task workspace."""

    def __init__(
        self,
        store: TaskStore,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.store = store
        self.clock = clock or time.time
        self._locks: dict[str, threading.RLock] = {}
        self._locks_guard = threading.Lock()

    # ---- locking -----------------------------------------------------------

    def _lock_for(self, task_id: str) -> threading.RLock:
        with self._locks_guard:
            lock = self._locks.get(task_id)
            if lock is None:
                lock = threading.RLock()
                self._locks[task_id] = lock
            return lock

    def forget(self, task_id: str) -> None:
        with self._locks_guard:
            self._locks.pop(task_id, None)

    # ---- path safety -------------------------------------------------------

    @staticmethod
    def _safe_path(task_dir: Path, relative: str, task_id: str) -> Path:
        current = task_dir
        for part in Path(relative).parts:
            current = current / part
            if current.is_symlink():
                raise _checkpoint_invalid(
                    "审核文件路径包含符号链接，拒绝访问",
                    task_id=task_id,
                    path=relative,
                )
        try:
            resolved_dir = task_dir.resolve()
            resolved_parent = current.parent.resolve()
        except OSError:
            raise _checkpoint_invalid(
                "审核文件路径无法解析", task_id=task_id, path=relative
            ) from None
        if not resolved_parent.is_relative_to(resolved_dir):
            raise _checkpoint_invalid(
                "审核文件路径逃逸任务目录", task_id=task_id, path=relative
            )
        return current

    @staticmethod
    def _ensure_parent_dirs(path: Path, task_dir: Path) -> None:
        relative = path.parent.relative_to(task_dir)
        current = task_dir
        for part in relative.parts:
            current = current / part
            if current.is_symlink():
                raise _checkpoint_invalid("审核目录包含符号链接")
            if not current.exists():
                current.mkdir(mode=0o700)
            elif not current.is_dir():
                raise _checkpoint_invalid("审核目录不是目录")

    @staticmethod
    def _read_regular(path: Path, task_id: str) -> bytes:
        if path.is_symlink() or not path.is_file():
            raise _checkpoint_invalid(
                "审核文件不存在或不是普通文件",
                task_id=task_id,
                path=path.name,
            )
        try:
            return path.read_bytes()
        except OSError as exc:
            raise _checkpoint_invalid(
                f"审核文件读取失败：{type(exc).__name__}",
                task_id=task_id,
                path=path.name,
            ) from None

    # ---- revision state ----------------------------------------------------

    def _state_path(self, task_dir: Path, task_id: str) -> Path:
        return self._safe_path(task_dir, REVISIONS_REL, task_id)

    def _load_state(self, task_dir: Path, task_id: str) -> dict[str, Any]:
        path = self._state_path(task_dir, task_id)
        empty = {
            "terminology": None,
            "translation": None,
        }
        if not path.exists():
            return empty
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return empty
        if not isinstance(payload, dict):
            return empty
        result: dict[str, Any] = {"terminology": None, "translation": None}
        for kind in ("terminology", "translation"):
            entry = payload.get(kind)
            if not isinstance(entry, dict):
                continue
            revision = entry.get("revision")
            digest = entry.get("digest")
            if not isinstance(revision, int) or revision < 0:
                continue
            if digest is not None and not isinstance(digest, str):
                continue
            result[kind] = {"revision": revision, "digest": digest}
        return result

    def _save_state(self, task_dir: Path, task_id: str, state: Mapping[str, Any]) -> None:
        path = self._state_path(task_dir, task_id)
        self._ensure_parent_dirs(path, task_dir)
        self._atomic_write_text(
            path, json.dumps(dict(state), ensure_ascii=False, indent=2) + "\n"
        )

    def _sync_revision(
        self, task_dir: Path, task_id: str, kind: str, digest: str
    ) -> int:
        state = self._load_state(task_dir, task_id)
        entry = state.get(kind)
        if entry is None:
            state[kind] = {"revision": 0, "digest": digest}
            self._save_state(task_dir, task_id, state)
            return 0
        if entry.get("digest") != digest:
            revision = int(entry["revision"]) + 1
            state[kind] = {"revision": revision, "digest": digest}
            self._save_state(task_dir, task_id, state)
            return revision
        return int(entry["revision"])

    def _bump_revision(
        self, task_dir: Path, task_id: str, kind: str, digest: str, previous: int
    ) -> int:
        state = self._load_state(task_dir, task_id)
        revision = max(int(previous), int((state.get(kind) or {}).get("revision") or 0)) + 1
        state[kind] = {"revision": revision, "digest": digest}
        self._save_state(task_dir, task_id, state)
        return revision

    # ---- atomic writes -----------------------------------------------------

    @staticmethod
    def _atomic_write_text(path: Path, text: str) -> None:
        if path.is_symlink():
            raise _checkpoint_invalid("审核文件不允许为符号链接")
        temporary = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(temporary, flags, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            if hasattr(os, "chmod"):
                os.chmod(temporary, 0o600)
            os.replace(temporary, path)
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    @staticmethod
    def _atomic_write_xlsx(path: Path, workbook: Any) -> bytes:
        if path.is_symlink():
            raise _checkpoint_invalid("审核文件不允许为符号链接")
        temporary = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(temporary, flags, 0o600)
            os.close(descriptor)
            workbook.save(temporary)
            with open(temporary, "r+b") as handle:
                os.fsync(handle.fileno())
            if hasattr(os, "chmod"):
                os.chmod(temporary, 0o600)
            data = Path(temporary).read_bytes()
            os.replace(temporary, path)
            return data
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    # ---- terminology -------------------------------------------------------

    @staticmethod
    def _validate_terminology_payload(raw: Any, *, task_id: str) -> dict[str, Any]:
        if not isinstance(raw, dict):
            raise _checkpoint_invalid(
                "terminology.json 顶层必须是对象", task_id=task_id
            )
        terms = raw.get("terms")
        if not isinstance(terms, list):
            raise _checkpoint_invalid(
                "terminology.json 缺少 terms 数组", task_id=task_id
            )
        for index, term in enumerate(terms):
            if not isinstance(term, Mapping):
                raise _checkpoint_invalid(
                    "terminology.terms 条目必须是对象",
                    task_id=task_id,
                    index=index,
                )
            if not all(isinstance(term.get(key), str) for key in ("src", "tgt", "note")):
                raise _checkpoint_invalid(
                    "terminology 条目缺少字符串 src/tgt/note",
                    task_id=task_id,
                    index=index,
                )
        return raw

    @staticmethod
    def _normalise_terms(raw: Mapping[str, Any]) -> list[dict[str, str]]:
        result: list[dict[str, str]] = []
        for term in raw.get("terms") or []:
            result.append(
                {
                    "src": str(term["src"]),
                    "tgt": str(term["tgt"]),
                    "note": str(term["note"]),
                }
            )
        return result

    @staticmethod
    def _validate_review_terms(terms: list[schemas.TermIn]) -> list[dict[str, str]]:
        normalised: list[dict[str, str]] = []
        for index, term in enumerate(terms):
            if not term.src.strip():
                raise _review_invalid(
                    "术语 src 不能为空", field=f"terms[{index}].src"
                )
            if not term.tgt.strip():
                raise _review_invalid(
                    "术语 tgt 不能为空", field=f"terms[{index}].tgt"
                )
            for field_name in ("src", "tgt", "note"):
                value = getattr(term, field_name)
                if "\x00" in value or _has_illegal_excel_chars(value.replace("\n", "").replace("\r", "").replace("\t", "")):
                    raise _review_invalid(
                        f"术语 {field_name} 含非法控制字符",
                        field=f"terms[{index}].{field_name}",
                    )
            normalised.append(
                {"src": term.src, "tgt": term.tgt, "note": term.note}
            )
        return normalised

    def _terminology_out(
        self, raw: Mapping[str, Any], revision: int
    ) -> dict[str, Any]:
        theme = raw.get("theme")
        return {
            "kind": "terminology",
            "base_revision": int(revision),
            "terms": self._normalise_terms(raw),
            "theme": theme if isinstance(theme, str) else None,
        }

    def get_terminology(self, task_id: str) -> dict[str, Any]:
        self.store.get(task_id)
        task_dir = self.store.task_dir(task_id)
        with self._lock_for(task_id):
            path = self._safe_path(task_dir, TERMINOLOGY_REL, task_id)
            if not path.exists():
                raise _checkpoint_invalid(
                    "术语审核文件尚未生成", task_id=task_id, path=TERMINOLOGY_REL
                )
            data = self._read_regular(path, task_id)
            try:
                raw = json.loads(data.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                raise _checkpoint_invalid(
                    "terminology.json 无法解析", task_id=task_id
                ) from None
            raw = self._validate_terminology_payload(raw, task_id=task_id)
            revision = self._sync_revision(
                task_dir, task_id, "terminology", _sha256_bytes(data)
            )
            return self._terminology_out(raw, revision)

    def put_terminology(
        self, task_id: str, payload: schemas.ReviewTerminologyPutRequest
    ) -> dict[str, Any]:
        self.store.get(task_id)
        task_dir = self.store.task_dir(task_id)
        validated = self._validate_review_terms(payload.terms)
        with self._lock_for(task_id):
            path = self._safe_path(task_dir, TERMINOLOGY_REL, task_id)
            if not path.exists():
                raise _checkpoint_invalid(
                    "术语审核文件尚未生成", task_id=task_id, path=TERMINOLOGY_REL
                )
            data = self._read_regular(path, task_id)
            try:
                raw = json.loads(data.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                raise _checkpoint_invalid(
                    "terminology.json 无法解析", task_id=task_id
                ) from None
            raw = self._validate_terminology_payload(raw, task_id=task_id)
            digest = _sha256_bytes(data)
            revision = self._sync_revision(task_dir, task_id, "terminology", digest)
            if int(payload.base_revision) != revision:
                raise _review_conflict("terminology", revision)
            updated = dict(raw)
            updated["terms"] = validated
            rendered = json.dumps(updated, ensure_ascii=False, indent=4)
            self._atomic_write_text(path, rendered)
            new_revision = self._bump_revision(
                task_dir,
                task_id,
                "terminology",
                _sha256_bytes(rendered.encode("utf-8")),
                revision,
            )
            return self._terminology_out(updated, new_revision)

    # ---- translation -------------------------------------------------------

    def _read_translation(
        self, task_dir: Path, task_id: str, path: Path
    ) -> list[tuple[int, str, str]]:
        if not path.exists():
            raise _checkpoint_invalid(
                "译文审核文件尚未生成", task_id=task_id, path=TRANSLATION_REL
            )
        if path.is_symlink() or not path.is_file():
            raise _checkpoint_invalid(
                "译文审核文件不是普通文件", task_id=task_id, path=TRANSLATION_REL
            )
        try:
            from openpyxl import load_workbook
        except ImportError as exc:  # pragma: no cover - environment guard
            raise _checkpoint_invalid(
                f"缺少 openpyxl：{type(exc).__name__}", task_id=task_id
            ) from None
        try:
            workbook = load_workbook(path, read_only=True, data_only=True)
        except Exception as exc:
            raise _checkpoint_invalid(
                f"translation_results.xlsx 无法解析：{type(exc).__name__}",
                task_id=task_id,
            ) from None
        try:
            sheet = workbook.active
            if sheet is None:
                raise _checkpoint_invalid("译文工作簿缺少工作表", task_id=task_id)
            rows = list(sheet.iter_rows(values_only=True))
        except VlApiError:
            raise
        except Exception as exc:
            raise _checkpoint_invalid(
                f"translation_results.xlsx 读取失败：{type(exc).__name__}",
                task_id=task_id,
            ) from None
        finally:
            try:
                workbook.close()
            except Exception:
                pass
        if not rows:
            raise _checkpoint_invalid("译文工作簿缺少表头", task_id=task_id)
        header = [str(value).strip() if value is not None else "" for value in rows[0]]
        try:
            source_index = header.index("Source")
            translation_index = header.index("Translation")
        except ValueError:
            raise _checkpoint_invalid(
                "译文工作簿缺少 Source/Translation 列", task_id=task_id
            ) from None
        result: list[tuple[int, str, str]] = []
        for offset, row in enumerate(rows[1:], start=2):
            if not any(value not in (None, "") for value in row):
                continue

            def cell(index: int) -> str:
                if index >= len(row) or row[index] is None:
                    return ""
                return str(row[index]).strip()

            result.append((offset, cell(source_index), cell(translation_index)))
        return result

    def get_translation(
        self,
        task_id: str,
        *,
        limit: int = 50,
        offset: int = 0,
        q: str | None = None,
    ) -> dict[str, Any]:
        self.store.get(task_id)
        task_dir = self.store.task_dir(task_id)
        with self._lock_for(task_id):
            path = self._safe_path(task_dir, TRANSLATION_REL, task_id)
            rows = self._read_translation(task_dir, task_id, path)
            data = self._read_regular(path, task_id)
            revision = self._sync_revision(
                task_dir, task_id, "translation", _sha256_bytes(data)
            )
        items = [{"Source": source, "Translation": translation} for _, source, translation in rows]
        if q:
            needle = q.lower()
            items = [
                item
                for item in items
                if needle in item["Source"].lower() or needle in item["Translation"].lower()
            ]
        total = len(items)
        start = max(0, int(offset))
        count = max(0, int(limit))
        page = items[start : start + count] if count else []
        return {
            "kind": "translation",
            "base_revision": int(revision),
            "items": page,
            "total": total,
            "limit": count,
            "offset": start,
        }

    def put_translation(
        self, task_id: str, payload: schemas.ReviewTranslationPutRequest
    ) -> dict[str, Any]:
        self.store.get(task_id)
        task_dir = self.store.task_dir(task_id)
        with self._lock_for(task_id):
            path = self._safe_path(task_dir, TRANSLATION_REL, task_id)
            rows = self._read_translation(task_dir, task_id, path)
            data = self._read_regular(path, task_id)
            revision = self._sync_revision(
                task_dir, task_id, "translation", _sha256_bytes(data)
            )
            if int(payload.base_revision) != revision:
                raise _review_conflict("translation", revision)
            if len(payload.items) != len(rows):
                raise _review_invalid(
                    "提交的译文行数与原文不一致",
                    expected_rows=len(rows),
                    received_rows=len(payload.items),
                )
            for index, ((row_number, source, translation), item) in enumerate(
                zip(rows, payload.items, strict=True)
            ):
                if str(item.Source).strip() != source:
                    raise _review_invalid(
                        "提交的 Source 与原文不一致",
                        row=row_number,
                        index=index,
                        field="Source",
                    )
                if len(item.Translation) > MAX_EXCEL_CELL_CHARS:
                    raise _review_invalid(
                        "译文超过 Excel 单元格长度上限",
                        row=row_number,
                        index=index,
                        field="Translation",
                    )
                if _has_illegal_excel_chars(item.Translation):
                    raise _review_invalid(
                        "译文含非法控制字符",
                        row=row_number,
                        index=index,
                        field="Translation",
                    )
                if translation and not item.Translation.strip():
                    raise _review_invalid(
                        "原文已有译文时不能清空译文",
                        row=row_number,
                        index=index,
                        field="Translation",
                    )
            try:
                from openpyxl import load_workbook
            except ImportError as exc:  # pragma: no cover - environment guard
                raise _checkpoint_invalid(f"缺少 openpyxl：{type(exc).__name__}") from None
            try:
                workbook = load_workbook(path)
                sheet = workbook.active
                header = [
                    str(cell.value).strip() if cell.value is not None else ""
                    for cell in next(sheet.iter_rows(min_row=1, max_row=1))
                ]
                source_col = header.index("Source") + 1
                translation_col = header.index("Translation") + 1
                for (row_number, source, _old), item in zip(
                    rows, payload.items, strict=True
                ):
                    current_source = sheet.cell(row=row_number, column=source_col).value
                    if ("" if current_source is None else str(current_source).strip()) != source:
                        raise _checkpoint_invalid(
                            "译文工作簿在保存前发生变化", task_id=task_id
                        )
                    sheet.cell(
                        row=row_number, column=translation_col, value=item.Translation
                    )
                written = self._atomic_write_xlsx(path, workbook)
            except VlApiError:
                raise
            except Exception as exc:
                raise _review_invalid(
                    f"译文工作簿写入失败：{type(exc).__name__}"
                ) from None
            finally:
                try:
                    workbook.close()  # type: ignore[possibly-undefined]
                except Exception:
                    pass
            new_revision = self._bump_revision(
                task_dir, task_id, "translation", _sha256_bytes(written), revision
            )
            return {
                "kind": "translation",
                "base_revision": new_revision,
                "items": [
                    {"Source": row[1], "Translation": item.Translation}
                    for row, item in zip(rows, payload.items, strict=True)
                ],
                "total": len(payload.items),
            }


__all__ = ["ReviewService", "TERMINOLOGY_REL", "TRANSLATION_REL"]
