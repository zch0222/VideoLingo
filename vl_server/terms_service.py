"""Global ``custom_terms.xlsx`` read/write with JSON conversion (T2-1/T2-2).

The workbook is the single source understood by upstream
``core/_4_1_summarize.py``: three columns ``Source``, ``Trans`` and
``Explain``.  Writes are serialized by the shared global configuration lock
(passed in by the application factory) and published atomically so a task
clone never observes a half-written workbook.
"""

from __future__ import annotations

import os
import threading
import uuid
from pathlib import Path
from typing import Any

from . import schemas
from .auth import VlApiError

MAX_TERMS = 10_000
MAX_TERM_FIELD_CHARS = 4096


def _invalid(message: str, **extra: Any) -> VlApiError:
    return VlApiError(schemas.ErrorCode.REVIEW_INVALID, message, extra=dict(extra))


def _validate_terms(terms: list[schemas.TermIn]) -> list[schemas.TermIn]:
    if len(terms) > MAX_TERMS:
        raise _invalid(f"自定义术语条目过多（最多 {MAX_TERMS} 条）", field="terms")
    cleaned: list[schemas.TermIn] = []
    for index, term in enumerate(terms):
        if not term.src.strip():
            raise _invalid("术语 src 不能为空", field=f"terms[{index}].src")
        if not term.tgt.strip():
            raise _invalid("术语 tgt 不能为空", field=f"terms[{index}].tgt")
        for field_name in ("src", "tgt", "note"):
            value = getattr(term, field_name)
            if len(value) > MAX_TERM_FIELD_CHARS:
                raise _invalid(
                    f"术语 {field_name} 过长（最多 {MAX_TERM_FIELD_CHARS} 字符）",
                    field=f"terms[{index}].{field_name}",
                )
            if any(ord(ch) < 0x20 and ch not in "\t\n\r" for ch in value) or "\x7f" in value:
                raise _invalid(
                    f"术语 {field_name} 含非法控制字符",
                    field=f"terms[{index}].{field_name}",
                )
        cleaned.append(term)
    return cleaned


class TermsService:
    """Reads and replaces the repository-wide ``custom_terms.xlsx``."""

    def __init__(
        self,
        repo_root: str | os.PathLike[str],
        *,
        lock: threading.RLock | None = None,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.terms_path = self.repo_root / "custom_terms.xlsx"
        self.lock = lock or threading.RLock()

    def read_bytes(self) -> bytes | None:
        """Raw workbook bytes for a task snapshot (``None`` when absent/symlink)."""
        with self.lock:
            path = self.terms_path
            if path.is_symlink() or not path.is_file():
                return None
            try:
                return path.read_bytes()
            except OSError:
                return None

    def get_terms(self) -> list[schemas.TermIn]:
        with self.lock:
            path = self.terms_path
            if path.is_symlink():
                raise _invalid("custom_terms.xlsx 不允许为符号链接")
            if not path.exists():
                return []
            if not path.is_file():
                raise _invalid("custom_terms.xlsx 不是普通文件")
            try:
                from openpyxl import load_workbook
            except ImportError as exc:  # pragma: no cover - environment guard
                raise _invalid(f"缺少 openpyxl：{type(exc).__name__}") from None
            try:
                workbook = load_workbook(path, read_only=True, data_only=True)
            except Exception as exc:
                raise _invalid(
                    f"custom_terms.xlsx 无法解析：{type(exc).__name__}"
                ) from None
            try:
                sheet = workbook.active
                if sheet is None:
                    raise _invalid("custom_terms.xlsx 缺少工作表")
                rows = list(sheet.iter_rows(values_only=True))
            except VlApiError:
                raise
            except Exception as exc:
                raise _invalid(
                    f"custom_terms.xlsx 读取失败：{type(exc).__name__}"
                ) from None
            finally:
                try:
                    workbook.close()
                except Exception:
                    pass
            if not rows:
                return []
            header = [
                str(value).strip() if value is not None else "" for value in rows[0]
            ]
            try:
                src_index = header.index("Source")
                tgt_index = header.index("Trans")
            except ValueError:
                raise _invalid("custom_terms.xlsx 缺少 Source/Trans 列") from None
            note_index = next(
                (index for index, name in enumerate(header) if name.startswith("Explain")),
                None,
            )
            if note_index is None:
                raise _invalid("custom_terms.xlsx 缺少 Explain 列")
            terms: list[schemas.TermIn] = []
            for row in rows[1:]:
                if not any(value not in (None, "") for value in row):
                    continue

                def cell(index: int) -> str:
                    if index >= len(row) or row[index] is None:
                        return ""
                    return str(row[index])

                terms.append(
                    schemas.TermIn(
                        src=cell(src_index), tgt=cell(tgt_index), note=cell(note_index)
                    )
                )
            return terms

    def put_terms(self, terms: list[schemas.TermIn]) -> list[schemas.TermIn]:
        validated = _validate_terms(list(terms))
        with self.lock:
            path = self.terms_path
            if path.is_symlink():
                raise _invalid("custom_terms.xlsx 不允许为符号链接")
            try:
                path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            except OSError as exc:
                raise _invalid(f"无法创建术语目录：{type(exc).__name__}") from None
            try:
                from openpyxl import Workbook
            except ImportError as exc:  # pragma: no cover - environment guard
                raise _invalid(f"缺少 openpyxl：{type(exc).__name__}") from None
            temporary = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
            try:
                descriptor = os.open(temporary, flags, 0o600)
                os.close(descriptor)
                workbook = Workbook()
                sheet = workbook.active
                sheet.title = "Sheet1"
                sheet.append(["Source", "Trans", "Explain"])
                for term in validated:
                    sheet.append([term.src, term.tgt, term.note])
                workbook.save(temporary)
                with open(temporary, "r+b") as handle:
                    os.fsync(handle.fileno())
                if hasattr(os, "chmod"):
                    os.chmod(temporary, 0o600)
                os.replace(temporary, path)
            except VlApiError:
                raise
            except Exception as exc:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
                raise _invalid(
                    f"custom_terms.xlsx 写入失败：{type(exc).__name__}"
                ) from None
            finally:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
            return validated


__all__ = ["MAX_TERMS", "MAX_TERM_FIELD_CHARS", "TermsService"]
